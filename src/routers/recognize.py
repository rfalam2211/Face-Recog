"""
Single-shot face recognition endpoint.

POST /api/v1/recognize — Upload a photo, get recognition results.
"""

import time

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, status

from database import get_session, load_all_persons
from recognizer import (
    recognize_embedding,
    detect_faces,
    extract_embedding_from_face,
)
from schemas import FaceResult, RecognitionResponse, ErrorResponse

router = APIRouter(prefix="/api/v1/recognize", tags=["Recognition"])


@router.post(
    "",
    response_model=RecognitionResponse,
    responses={400: {"model": ErrorResponse}},
    summary="Recognize faces in a photo",
)
async def recognize_photo(
    photo: UploadFile = File(..., description="Photo to analyze (JPEG/PNG)"),
):
    """
    Upload a photo and get recognition results for all detected faces.
    Each face is matched against the gallery of registered persons.
    """
    contents = await photo.read()
    arr = np.frombuffer(contents, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode uploaded image.")

    t0 = time.perf_counter()

    # Load gallery
    session = get_session()
    try:
        records = load_all_persons(session)
    finally:
        session.close()
    gallery = {r.name: r.embedding for r in records}

    # Detect all faces
    faces = detect_faces(img)

    results: list[FaceResult] = []
    for face in faces:
        bbox = face.bbox
        emb = extract_embedding_from_face(img, face)
        if emb is None:
            continue
        match = recognize_embedding(emb, gallery)

        if match.matched:
            face_status = "MATCHED"
        else:
            face_status = "NO_MATCH"

        results.append(
            FaceResult(
                bbox=bbox,
                name=match.name if match.matched else "UNKNOWN",
                distance=round(match.distance, 4) if match.distance is not None else None,
                status=face_status,
            )
        )

    processing_ms = (time.perf_counter() - t0) * 1000

    return RecognitionResponse(faces=results, processing_ms=round(processing_ms, 1))
