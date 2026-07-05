"""
Lightweight recognition-only WebSocket.

WS /api/v1/recognize/ws

Protocol:
  → Client sends:   Binary message (JPEG-encoded frame bytes)
  ← Server replies: JSON { faces: [...], processing_ms: float }

Unlike the gate scanner WebSocket, this endpoint does NOT perform
entry logging, cooldowns, or duplicate detection — pure recognition only.
"""

import logging
import time

import cv2
import numpy as np
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from database import get_session, load_all_persons
from recognizer import (
    recognize_embedding,
    detect_faces,
    extract_embedding_from_face,
)
from schemas import FaceResult

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Recognition"])


@router.websocket("/api/v1/recognize/ws")
async def recognize_ws(websocket: WebSocket):
    """
    Lightweight recognition over WebSocket.

    The client sends JPEG-encoded camera frames as binary messages.
    For each frame, the server runs face detection + recognition and
    returns a JSON result with face bounding boxes, names, and distances.
    No entry logging or gate logic is performed.
    """
    await websocket.accept()
    logger.info("Recognition WebSocket connected")

    session = get_session()

    try:
        records = load_all_persons(session)
        gallery = {r.name: r.embedding for r in records}
        logger.info("Gallery loaded: %d person(s)", len(gallery))

        while True:
            data = await websocket.receive_bytes()

            t0 = time.perf_counter()

            # Decode JPEG → OpenCV image
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                await websocket.send_json({"faces": [], "processing_ms": 0})
                continue

            # Detect and recognize
            faces = detect_faces(img)
            face_results: list[dict] = []

            for face in faces:
                emb = extract_embedding_from_face(img, face)
                if emb is None:
                    continue
                match = recognize_embedding(emb, gallery)

                face_results.append(
                    FaceResult(
                        bbox=face.bbox,
                        name=match.name if match.matched else "UNKNOWN",
                        distance=round(match.distance, 4) if match.distance else None,
                        status="MATCHED" if match.matched else "NO_MATCH",
                    ).model_dump()
                )

            processing_ms = (time.perf_counter() - t0) * 1000

            await websocket.send_json({
                "faces": face_results,
                "processing_ms": round(processing_ms, 1),
            })

    except WebSocketDisconnect:
        logger.info("Recognition WebSocket disconnected")
    except Exception as exc:
        logger.exception("Recognition WebSocket error: %s", exc)
    finally:
        session.close()
