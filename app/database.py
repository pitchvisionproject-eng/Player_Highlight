"""SQLite persistence layer via SQLAlchemy for highlight jobs."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Optional

from sqlalchemy import Column, String, Text, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import DB_PATH, ensure_directories
from app.models import HighlightJob, utc_now_iso

Base = declarative_base()


class JobRow(Base):
    __tablename__ = "highlight_jobs"

    job_id = Column(String(64), primary_key=True)
    created_at = Column(String(64), nullable=False)
    updated_at = Column(String(64), nullable=False)
    stage = Column(String(64), nullable=False)
    payload_json = Column(Text, nullable=False)


class JobRepository:
    """Thread-safe SQLite store for HighlightJob records."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        ensure_directories()
        target = db_path or DB_PATH
        target.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._engine = create_engine(
            f"sqlite:///{target}",
            connect_args={"check_same_thread": False},
            future=True,
        )
        Base.metadata.create_all(self._engine)
        self._session_factory = sessionmaker(bind=self._engine, expire_on_commit=False)

    def save(self, job: HighlightJob) -> HighlightJob:
        job.updated_at = utc_now_iso()
        serialized = job.model_dump_json()
        with self._lock:
            with self._session_factory() as session:
                row = session.get(JobRow, job.job_id)
                if row is None:
                    row = JobRow(
                        job_id=job.job_id,
                        created_at=job.created_at,
                        updated_at=job.updated_at,
                        stage=job.stage.value,
                        payload_json=serialized,
                    )
                    session.add(row)
                else:
                    row.updated_at = job.updated_at
                    row.stage = job.stage.value
                    row.payload_json = serialized
                session.commit()
        return job

    def get(self, job_id: str) -> Optional[HighlightJob]:
        with self._lock:
            with self._session_factory() as session:
                row = session.get(JobRow, job_id)
                if row is None:
                    return None
                return HighlightJob.model_validate(json.loads(row.payload_json))

    def list_all(self, limit: int = 50) -> list[HighlightJob]:
        with self._lock:
            with self._session_factory() as session:
                rows = (
                    session.query(JobRow)
                    .order_by(JobRow.created_at.desc())
                    .limit(limit)
                    .all()
                )
                return [HighlightJob.model_validate(json.loads(r.payload_json)) for r in rows]

    def delete(self, job_id: str) -> bool:
        with self._lock:
            with self._session_factory() as session:
                row = session.get(JobRow, job_id)
                if row is None:
                    return False
                session.delete(row)
                session.commit()
                return True
