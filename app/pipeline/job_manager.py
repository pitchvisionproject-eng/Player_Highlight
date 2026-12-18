"""Background job queue manager with cancellation and SQLite state persistence."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from app.config import AppConfig, JOBS_DIR
from app.database import JobRepository
from app.models import HighlightCategory, HighlightEventMode, HighlightJob, JobStage
from app.pipeline.orchestrator import HighlightPipelineOrchestrator
from app.scoreboard.ocr_engine import OCREngine
from app.video.downloader import download_youtube_video


class JobManager:
    """Manages asynchronous highlight generation jobs."""

    def __init__(
        self,
        repo: Optional[JobRepository] = None,
        config: Optional[AppConfig] = None,
        ocr_engine: Optional[OCREngine] = None,
    ) -> None:
        self.repo = repo or JobRepository()
        self.config = config or AppConfig()
        self.ocr_engine = ocr_engine
        self._executor = ThreadPoolExecutor(max_workers=2)
        self._cancel_flags: dict[str, threading.Event] = {}
        self._lock = threading.Lock()

    def create_job(
        self,
        highlight_category: HighlightCategory = HighlightCategory.BOTH,
        highlight_event_mode: HighlightEventMode = HighlightEventMode.KEY_HIGHLIGHTS,
        selected_player_ids: Optional[list[str]] = None,
        source_type: str = "upload",
        source_url: Optional[str] = None,
    ) -> HighlightJob:
        job = HighlightJob(
            job_id=f"job_{uuid.uuid4().hex[:10]}",
            highlight_category=highlight_category,
            highlight_event_mode=highlight_event_mode,
            selected_player_ids=list(selected_player_ids or []),
            source_type=source_type,
            source_url=source_url,
        )
        self.repo.save(job)
        return job

    def start_local_video_job(
        self,
        video_path: str | Path,
        highlight_category: HighlightCategory = HighlightCategory.BOTH,
        highlight_event_mode: HighlightEventMode = HighlightEventMode.KEY_HIGHLIGHTS,
        selected_player_ids: Optional[list[str]] = None,
        config_override: Optional[AppConfig] = None,
        analyze_only: bool = False,
        existing_job: Optional[HighlightJob] = None,
        source_type: str = "local",
    ) -> HighlightJob:
        job = existing_job or self.create_job(
            highlight_category=highlight_category,
            highlight_event_mode=highlight_event_mode,
            selected_player_ids=selected_player_ids,
            source_type=source_type,
        )
        job.highlight_category = highlight_category
        job.highlight_event_mode = highlight_event_mode
        job.selected_player_ids = list(selected_player_ids or [])
        job.progress.upload_progress = 100.0
        self.repo.save(job)

        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job.job_id] = cancel_ev

        def _worker() -> None:
            orch = HighlightPipelineOrchestrator(
                config=config_override or self.config,
                ocr_engine=self.ocr_engine,
            )
            try:
                orch.run_full_pipeline(
                    job=job,
                    video_path=video_path,
                    save_cb=self.repo.save,
                    cancel_event=cancel_ev,
                    analyze_only=analyze_only,
                )
            except Exception:
                # Error already persisted on job inside orchestrator
                pass

        self._executor.submit(_worker)
        return job

    def start_youtube_job(
        self,
        youtube_url: str,
        highlight_category: HighlightCategory = HighlightCategory.BOTH,
        highlight_event_mode: HighlightEventMode = HighlightEventMode.KEY_HIGHLIGHTS,
        selected_player_ids: Optional[list[str]] = None,
        config_override: Optional[AppConfig] = None,
        analyze_only: bool = False,
    ) -> HighlightJob:
        job = self.create_job(
            highlight_category=highlight_category,
            highlight_event_mode=highlight_event_mode,
            selected_player_ids=selected_player_ids,
            source_type="youtube",
            source_url=youtube_url,
        )
        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job.job_id] = cancel_ev

        def _worker() -> None:
            try:
                job.stage = JobStage.DOWNLOADING
                job.progress.current_message = "Downloading YouTube video..."
                self.repo.save(job)

                dl_dir = JOBS_DIR / job.job_id / "source"
                video_path = download_youtube_video(
                    youtube_url,
                    dl_dir,
                    progress_cb=lambda p, m: self._update_download_progress(job, p, m),
                    cancel_event=cancel_ev,
                )
                job.progress.upload_progress = 100.0
                self.repo.save(job)

                orch = HighlightPipelineOrchestrator(
                    config=config_override or self.config,
                    ocr_engine=self.ocr_engine,
                )
                orch.run_full_pipeline(
                    job=job,
                    video_path=video_path,
                    save_cb=self.repo.save,
                    cancel_event=cancel_ev,
                    analyze_only=analyze_only,
                )
            except Exception as exc:
                job.stage = JobStage.FAILED
                job.error = str(exc)
                job.progress.current_message = f"Failed: {exc}"
                self.repo.save(job)

        self._executor.submit(_worker)
        return job

    def regenerate_highlights(
        self,
        job_id: str,
        category: HighlightCategory,
        selected_player_ids: Optional[list[str]] = None,
        highlight_event_mode: Optional[HighlightEventMode] = None,
    ) -> HighlightJob:
        job = self.repo.get(job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        if job.video is None:
            raise RuntimeError("Job has no analyzed video metadata yet.")

        cancel_ev = threading.Event()
        with self._lock:
            self._cancel_flags[job_id] = cancel_ev

        def _worker() -> None:
            orch = HighlightPipelineOrchestrator(config=self.config, ocr_engine=self.ocr_engine)
            try:
                orch.generate_highlights_from_events(
                    job=job,
                    category=category,
                    selected_player_ids=selected_player_ids,
                    highlight_event_mode=highlight_event_mode,
                    save_cb=self.repo.save,
                    cancel_event=cancel_ev,
                )
            except Exception as exc:
                job.stage = JobStage.FAILED
                job.error = str(exc)
                job.progress.current_message = f"Failed: {exc}"
                self.repo.save(job)

        self._executor.submit(_worker)
        return job

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
        if ev is not None:
            ev.set()
            return True
        return False

    def _update_download_progress(self, job: HighlightJob, frac: float, msg: str) -> None:
        job.progress.upload_progress = round(frac * 100.0, 1)
        job.progress.current_message = msg
        self.repo.save(job)
