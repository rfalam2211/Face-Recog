"""
PostgreSQL database layer for face recognition.
Stores person records, their face embeddings, and stadium entry logs.
"""

import os
from dataclasses import dataclass
from datetime import datetime, date
from typing import Optional

import numpy as np
from sqlalchemy import create_engine, Column, String, LargeBinary, Integer, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker, Session

DATABASE_URL = os.getenv(
    "FACE_RECOGNITION_DB",
    "postgresql://mavy:mavy@localhost:5433/face_recognition",
)

Base = declarative_base()


class Person(Base):
    __tablename__ = "persons"

    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(255), unique=True, nullable=False)
    embedding = Column(LargeBinary, nullable=False)

    def __repr__(self) -> str:
        return f"<Person(id={self.id}, name='{self.name}')>"


class Entry(Base):
    """Logs each person's entry at a stadium gate."""
    __tablename__ = "entries"

    id = Column(Integer, primary_key=True, autoincrement=True)
    person_name = Column(String(255), nullable=False)
    entered_at = Column(DateTime, nullable=False, default=datetime.now)
    gate = Column(String(100), nullable=False, default="Gate A")

    def __repr__(self) -> str:
        return f"<Entry(id={self.id}, person='{self.person_name}', gate='{self.gate}', at={self.entered_at})>"


@dataclass
class PersonRecord:
    id: int
    name: str
    embedding: np.ndarray


@dataclass
class EntryRecord:
    id: int
    person_name: str
    entered_at: datetime
    gate: str


def _get_engine(url: str = DATABASE_URL):
    return create_engine(url)


def init_db(url: str = DATABASE_URL) -> None:
    """Create tables if they do not exist."""
    engine = _get_engine(url)
    Base.metadata.create_all(engine)


def get_session(url: str = DATABASE_URL) -> Session:
    engine = _get_engine(url)
    return sessionmaker(bind=engine)()


def save_person(session: Session, name: str, embedding: np.ndarray) -> Person:
    """Insert or update a person by name."""
    existing = session.query(Person).filter_by(name=name).first()
    blob = embedding.astype(np.float32).tobytes()
    if existing:
        existing.embedding = blob
        person = existing
    else:
        person = Person(name=name, embedding=blob)
        session.add(person)
    session.commit()
    return person


def load_all_persons(session: Session) -> list[PersonRecord]:
    """Load all registered persons with their embeddings."""
    rows = session.query(Person).all()
    records: list[PersonRecord] = []
    for r in rows:
        arr = np.frombuffer(r.embedding, dtype=np.float32).copy()
        records.append(PersonRecord(id=r.id, name=r.name, embedding=arr))
    return records


def delete_person(session: Session, name: str) -> bool:
    """Remove a person by name. Returns True if deleted."""
    person = session.query(Person).filter_by(name=name).first()
    if person is None:
        return False
    session.delete(person)
    session.commit()
    return True


# --------------- Stadium Entry Logging ---------------

def log_entry(session: Session, person_name: str, gate: str = "Gate A") -> Entry:
    """Log a person's entry at a gate."""
    entry = Entry(person_name=person_name, entered_at=datetime.now(), gate=gate)
    session.add(entry)
    session.commit()
    return entry


def has_entered_today(session: Session, person_name: str) -> bool:
    """Check if a person has already entered today."""
    today_start = datetime.combine(date.today(), datetime.min.time())
    today_end = datetime.combine(date.today(), datetime.max.time())
    count = (
        session.query(Entry)
        .filter(
            Entry.person_name == person_name,
            Entry.entered_at >= today_start,
            Entry.entered_at <= today_end,
        )
        .count()
    )
    return count > 0


def get_entries_today(session: Session) -> list[EntryRecord]:
    """Get all entries logged today."""
    today_start = datetime.combine(date.today(), datetime.min.time())
    today_end = datetime.combine(date.today(), datetime.max.time())
    rows = (
        session.query(Entry)
        .filter(Entry.entered_at >= today_start, Entry.entered_at <= today_end)
        .order_by(Entry.entered_at)
        .all()
    )
    return [
        EntryRecord(id=r.id, person_name=r.person_name, entered_at=r.entered_at, gate=r.gate)
        for r in rows
    ]


def clear_all_entries(session: Session) -> int:
    """Delete all records from the entries table. Returns count of deleted rows."""
    count = session.query(Entry).delete()
    session.commit()
    return count


# --------------- API Query Helpers ---------------

def get_person_by_name(session: Session, name: str) -> Optional[PersonRecord]:
    """Look up a single person by name. Returns None if not found."""
    row = session.query(Person).filter_by(name=name).first()
    if row is None:
        return None
    arr = np.frombuffer(row.embedding, dtype=np.float32).copy()
    return PersonRecord(id=row.id, name=row.name, embedding=arr)


def get_entries_by_date_range(
    session: Session,
    start: datetime,
    end: datetime,
) -> list[EntryRecord]:
    """Get all entries within a datetime range."""
    rows = (
        session.query(Entry)
        .filter(Entry.entered_at >= start, Entry.entered_at <= end)
        .order_by(Entry.entered_at)
        .all()
    )
    return [
        EntryRecord(id=r.id, person_name=r.person_name, entered_at=r.entered_at, gate=r.gate)
        for r in rows
    ]


def get_entry_stats_today(session: Session) -> dict[str, int]:
    """Get entry count per gate for today."""
    today_start = datetime.combine(date.today(), datetime.min.time())
    today_end = datetime.combine(date.today(), datetime.max.time())
    rows = (
        session.query(Entry.gate, Entry.id)
        .filter(Entry.entered_at >= today_start, Entry.entered_at <= today_end)
        .all()
    )
    stats: dict[str, int] = {}
    for gate, _ in rows:
        stats[gate] = stats.get(gate, 0) + 1
    return stats