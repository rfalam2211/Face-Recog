"""
WebSocket-based real-time gate scanner.

WS /api/v1/gate/ws?gate_name=Gate+A

Protocol:
  → Client sends:   Binary message (JPEG-encoded frame bytes)
  ← Server replies: JSON GateWSMessage

Mirrors the logic of the CLI `cmd_gate` scanner (cooldowns, entry logging,
duplicate detection) but over a network connection instead of a local OpenCV window.
"""

import logging
import time

import cv2
import numpy as np
from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect

from database import (
    get_session,
    load_all_persons,
    has_entered_today,
    log_entry,
    get_entries_today,
)
from recognizer import (
    recognize_embedding,
    detect_faces,
    extract_embedding_from_face,
)
from schemas import FaceResult, GateWSMessage

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Gate Scanner"])

COOLDOWN_SECONDS = 3.0


@router.websocket("/api/v1/gate/ws")
async def gate_scanner_ws(
    websocket: WebSocket,
    gate_name: str = Query("Gate A", description="Name of the gate"),
):
    """
    Real-time gate scanner over WebSocket.

    The client sends JPEG-encoded camera frames as binary WebSocket messages.
    For each frame, the server runs face detection + recognition, handles
    entry logging / duplicate detection, and returns a JSON result.
    """
    await websocket.accept()
    logger.info("Gate scanner WebSocket connected — %s", gate_name)

    # Per-connection state (mirrors cmd_gate's local variables)
    cooldowns: dict[str, float] = {}
    session_entries = 0

    session = get_session()

    try:
        records = load_all_persons(session)
        gallery = {r.name: r.embedding for r in records}
        entries_today = len(get_entries_today(session))
        logger.info(
            "Gallery loaded: %d person(s), %d entries today", len(gallery), entries_today
        )

        while True:
            # Receive a JPEG frame as binary data
            data = await websocket.receive_bytes()

            t0 = time.perf_counter()
            now = time.time()

            # Decode JPEG → OpenCV image
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                # Send back an empty result for bad frames
                await websocket.send_json(
                    GateWSMessage(
                        faces=[],
                        entries_today=entries_today,
                        session_entries=session_entries,
                        processing_ms=0,
                    ).model_dump()
                )
                continue

            # Detect faces
            faces = detect_faces(img)
            face_results: list[FaceResult] = []

            for face in faces:
                bbox = face.bbox
                emb = extract_embedding_from_face(img, face)
                if emb is None:
                    continue
                match = recognize_embedding(emb, gallery)

                if match.matched:
                    person_name = match.name

                    # Check cooldown
                    last_scan = cooldowns.get(person_name, 0)
                    if now - last_scan < COOLDOWN_SECONDS:
                        # Still in cooldown — report current status without re-logging
                        already = has_entered_today(session, person_name)
                        face_results.append(
                            FaceResult(
                                bbox=bbox,
                                name=person_name,
                                distance=round(match.distance, 4) if match.distance else None,
                                status="ALREADY_ENTERED" if already else "ENTRY_LOGGED",
                            )
                        )
                        continue

                    cooldowns[person_name] = now

                    # Check duplicate entry for today
                    already = has_entered_today(session, person_name)
                    if already:
                        face_results.append(
                            FaceResult(
                                bbox=bbox,
                                name=person_name,
                                distance=round(match.distance, 4) if match.distance else None,
                                status="ALREADY_ENTERED",
                            )
                        )
                        logger.info(
                            "[WARN] %s already entered today at %s", person_name, gate_name
                        )
                    else:
                        # New entry — log it!
                        log_entry(session, person_name, gate_name)
                        entries_today += 1
                        session_entries += 1
                        face_results.append(
                            FaceResult(
                                bbox=bbox,
                                name=person_name,
                                distance=round(match.distance, 4) if match.distance else None,
                                status="ENTRY_LOGGED",
                            )
                        )
                        logger.info(
                            "[ENTRY] %s entered via %s (total today: %d)",
                            person_name,
                            gate_name,
                            entries_today,
                        )
                else:
                    # Unknown person
                    face_results.append(
                        FaceResult(
                            bbox=bbox,
                            name="UNKNOWN",
                            distance=round(match.distance, 4) if match.distance else None,
                            status="UNKNOWN",
                        )
                    )

            processing_ms = (time.perf_counter() - t0) * 1000

            # Send result back to client
            msg = GateWSMessage(
                faces=face_results,
                entries_today=entries_today,
                session_entries=session_entries,
                processing_ms=round(processing_ms, 1),
            )
            await websocket.send_json(msg.model_dump())

    except WebSocketDisconnect:
        logger.info("Gate scanner WebSocket disconnected — %s", gate_name)
    except Exception as exc:
        logger.exception("Gate scanner WebSocket error: %s", exc)
    finally:
        session.close()
