"""
FastAPI application for the Face Recognition API.

Run directly:
    uvicorn src.server:app --host 0.0.0.0 --port 8000 --reload

Or via the CLI:
    uv run python src/main.py serve --host 0.0.0.0 --port 8000
"""

import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

# Ensure src/ is importable
_src_dir = Path(__file__).resolve().parent
if str(_src_dir) not in sys.path:
    sys.path.insert(0, str(_src_dir))

from database import get_session, load_all_persons, get_entries_today, init_db
from recognizer import get_face_detector, get_face_recognizer
from schemas import HealthResponse
from routers import persons, entries, recognize, gate_ws, recognize_ws

logger = logging.getLogger("face_recognition.server")


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Pre-load YuNet and SFace models on startup so the first request is fast."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    )
    # Try to initialize DB tables (non-fatal if DB is temporarily unavailable)
    try:
        logger.info("Initializing database...")
        init_db()
        logger.info("Database initialized.")
    except Exception as exc:
        logger.warning("Database not available at startup (will retry on first request): %s", exc)

    logger.info("Loading YuNet and SFace models (preloading)...")
    get_face_detector()
    get_face_recognizer()
    logger.info("Models loaded. Server ready.")
    yield
    logger.info("Server shutting down.")


app = FastAPI(
    title="Face Recognition API",
    description=(
        "High-performance face recognition API for stadium turnstile & gate entry. "
        "Register faces, recognize persons, and stream real-time gate scanning "
        "via WebSocket."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for MVP (Flutter app on any device/emulator)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Mount routers
app.include_router(persons.router)
app.include_router(entries.router)
app.include_router(recognize.router)
app.include_router(gate_ws.router)
app.include_router(recognize_ws.router)


@app.get(
    "/api/v1/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Health check",
)
async def health_check():
    """Check server status, model availability, and database connectivity."""
    session = get_session()
    try:
        registered = len(load_all_persons(session))
        today = len(get_entries_today(session))
    finally:
        session.close()

    return HealthResponse(
        status="ok",
        registered_persons=registered,
        entries_today=today,
        model_loaded=True,
    )
