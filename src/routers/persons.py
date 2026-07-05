"""
Person management API endpoints.

POST   /api/v1/persons          — Register a face (multipart: name + photo)
GET    /api/v1/persons          — List all registered persons
GET    /api/v1/persons/{name}   — Get a specific person
DELETE /api/v1/persons/{name}   — Delete a person
POST   /api/v1/persons/import   — Batch import from a zip of photos
"""

import io
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile, status

from database import (
    get_session,
    save_person,
    load_all_persons,
    delete_person,
    get_person_by_name,
)
from recognizer import extract_embedding
from schemas import (
    PersonResponse,
    PersonListResponse,
    PersonDeleteResponse,
    ErrorResponse,
)

router = APIRouter(prefix="/api/v1/persons", tags=["Persons"])


def _person_record_to_response(rec) -> PersonResponse:
    return PersonResponse(
        id=rec.id,
        name=rec.name,
        embedding_dim=rec.embedding.shape[0],
    )


@router.post(
    "",
    response_model=PersonResponse,
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}},
    summary="Register a new person",
)
async def register_person(
    name: str = Form(..., description="Person's name"),
    photo: UploadFile = File(..., description="Face photo (JPEG/PNG)"),
):
    """Upload a face photo to register a person in the gallery."""
    contents = await photo.read()
    arr = np.frombuffer(contents, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode uploaded image.")

    emb = extract_embedding(img)
    if emb is None:
        raise HTTPException(status_code=400, detail="No face detected in the photo.")

    session = get_session()
    try:
        person = save_person(session, name, emb)
        rec = get_person_by_name(session, name)
        return _person_record_to_response(rec)
    finally:
        session.close()


@router.get(
    "",
    response_model=PersonListResponse,
    summary="List all registered persons",
)
async def list_persons():
    """Return all registered persons and their embedding dimensions."""
    session = get_session()
    try:
        records = load_all_persons(session)
        return PersonListResponse(
            count=len(records),
            persons=[_person_record_to_response(r) for r in records],
        )
    finally:
        session.close()


@router.get(
    "/{name}",
    response_model=PersonResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Get a specific person",
)
async def get_person(name: str):
    """Look up a registered person by name."""
    session = get_session()
    try:
        rec = get_person_by_name(session, name)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Person '{name}' not found.")
        return _person_record_to_response(rec)
    finally:
        session.close()


@router.delete(
    "/{name}",
    response_model=PersonDeleteResponse,
    responses={404: {"model": ErrorResponse}},
    summary="Delete a person",
)
async def remove_person(name: str):
    """Remove a registered person from the gallery."""
    session = get_session()
    try:
        ok = delete_person(session, name)
        if not ok:
            raise HTTPException(status_code=404, detail=f"Person '{name}' not found.")
        return PersonDeleteResponse(deleted=True, name=name, message=f"'{name}' deleted.")
    finally:
        session.close()


@router.post(
    "/import",
    response_model=PersonListResponse,
    status_code=status.HTTP_201_CREATED,
    responses={400: {"model": ErrorResponse}},
    summary="Batch import faces from a zip file",
)
async def import_persons(
    archive: UploadFile = File(..., description="Zip archive of face photos (filenames become names)"),
):
    """
    Upload a zip file containing face photos.
    Each photo's filename (without extension) becomes the person's name.
    """
    contents = await archive.read()
    try:
        zf = zipfile.ZipFile(io.BytesIO(contents))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="Uploaded file is not a valid zip archive.")

    VALID_EXTS = {".jpg", ".jpeg", ".png"}
    imported = []

    session = get_session()
    try:
        with TemporaryDirectory() as tmpdir:
            zf.extractall(tmpdir)
            for fpath in Path(tmpdir).rglob("*"):
                if fpath.suffix.lower() not in VALID_EXTS:
                    continue
                if fpath.name.startswith("._") or fpath.name.startswith("__"):
                    continue  # skip macOS resource forks

                img = cv2.imread(str(fpath))
                if img is None:
                    continue
                emb = extract_embedding(img)
                if emb is None:
                    continue

                name = fpath.stem
                save_person(session, name, emb)
                rec = get_person_by_name(session, name)
                imported.append(_person_record_to_response(rec))

        if not imported:
            raise HTTPException(
                status_code=400,
                detail="No valid faces found in the archive.",
            )

        return PersonListResponse(count=len(imported), persons=imported)
    finally:
        session.close()
