"""
Pydantic models for API request/response validation.
"""

from datetime import datetime
from pydantic import BaseModel, Field


# --------------- Person ---------------

class PersonResponse(BaseModel):
    """Single person record returned by the API."""
    id: int
    name: str
    embedding_dim: int = Field(description="Dimensionality of the face embedding vector")

    model_config = {"from_attributes": True}


class PersonListResponse(BaseModel):
    """List of all registered persons."""
    count: int
    persons: list[PersonResponse]


class PersonDeleteResponse(BaseModel):
    """Response after deleting a person."""
    deleted: bool
    name: str
    message: str


# --------------- Recognition ---------------

class FaceResult(BaseModel):
    """A single detected face and its recognition result."""
    bbox: list[int] = Field(description="Bounding box [x1, y1, x2, y2]")
    name: str = Field(description="Matched person name or 'UNKNOWN'")
    distance: float | None = Field(description="Cosine distance to closest match")
    status: str = Field(description="ENTRY_LOGGED | ALREADY_ENTERED | UNKNOWN | MATCHED | NO_MATCH")


class RecognitionResponse(BaseModel):
    """Response from single-shot recognition."""
    faces: list[FaceResult]
    processing_ms: float = Field(description="Server-side processing time in milliseconds")


# --------------- Gate WebSocket ---------------

class GateWSMessage(BaseModel):
    """WebSocket message sent from server to client for each processed frame."""
    faces: list[FaceResult]
    entries_today: int
    session_entries: int
    processing_ms: float = Field(description="Server-side processing time in milliseconds")


# --------------- Entry Logs ---------------

class EntryResponse(BaseModel):
    """Single gate entry record."""
    id: int
    person_name: str
    entered_at: datetime
    gate: str

    model_config = {"from_attributes": True}


class EntryListResponse(BaseModel):
    """List of gate entries."""
    count: int
    entries: list[EntryResponse]


class EntryStatsResponse(BaseModel):
    """Aggregated entry statistics."""
    total_today: int
    by_gate: dict[str, int] = Field(default_factory=dict, description="Entry count per gate")


class EntryClearResponse(BaseModel):
    """Response after clearing entry logs."""
    deleted_count: int
    message: str


# --------------- Generic ---------------

class ErrorResponse(BaseModel):
    """Standard error response."""
    detail: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = "ok"
    registered_persons: int
    entries_today: int
    model_loaded: bool
