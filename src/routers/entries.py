"""
Gate entry log API endpoints.

GET    /api/v1/entries       — Get today's entries (with optional date filter)
GET    /api/v1/entries/stats — Entry statistics (count by gate)
DELETE /api/v1/entries       — Clear all entry logs
"""

from datetime import date, datetime

from fastapi import APIRouter, Query, status

from database import (
    get_session,
    get_entries_today,
    get_entries_by_date_range,
    get_entry_stats_today,
    clear_all_entries,
)
from schemas import (
    EntryResponse,
    EntryListResponse,
    EntryStatsResponse,
    EntryClearResponse,
)

router = APIRouter(prefix="/api/v1/entries", tags=["Entries"])


@router.get(
    "",
    response_model=EntryListResponse,
    summary="Get gate entries",
)
async def list_entries(
    date_filter: date | None = Query(
        None,
        alias="date",
        description="Filter entries by date (YYYY-MM-DD). Defaults to today.",
    ),
):
    """Return all gate entries for a specific date (defaults to today)."""
    target = date_filter or date.today()
    start = datetime.combine(target, datetime.min.time())
    end = datetime.combine(target, datetime.max.time())

    session = get_session()
    try:
        records = get_entries_by_date_range(session, start, end)
        entries = [
            EntryResponse(
                id=r.id,
                person_name=r.person_name,
                entered_at=r.entered_at,
                gate=r.gate,
            )
            for r in records
        ]
        return EntryListResponse(count=len(entries), entries=entries)
    finally:
        session.close()


@router.get(
    "/stats",
    response_model=EntryStatsResponse,
    summary="Entry statistics",
)
async def entry_stats():
    """Return aggregated entry statistics for today (total and per-gate breakdown)."""
    session = get_session()
    try:
        by_gate = get_entry_stats_today(session)
        total = sum(by_gate.values())
        return EntryStatsResponse(total_today=total, by_gate=by_gate)
    finally:
        session.close()


@router.delete(
    "",
    response_model=EntryClearResponse,
    summary="Clear all entry logs",
)
async def clear_entries():
    """Delete all records from the entry log table."""
    session = get_session()
    try:
        count = clear_all_entries(session)
        return EntryClearResponse(
            deleted_count=count,
            message=f"Cleared {count} entry log(s).",
        )
    finally:
        session.close()
