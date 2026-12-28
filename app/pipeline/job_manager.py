"""Background job queue manager with cancellation and SQLite state persistence."""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from app.config import AppConfig, JOBS_DIR
from app.database import JobRepository
from app.models import EventType, HighlightCategory, HighlightEventMode, HighlightJob, JobStage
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
        self._active_procs: dict[str, object] = {}
        self._lock = threading.Lock()

    def create_job(
        self,
        highlight_category: HighlightCategory = HighlightCategory.BATTER,
        highlight_event_mode: HighlightEventMode = HighlightEventMode.ALL_SCORING,
        selected_player_ids: Optional[list[str]] = None,
        requested_player_name: Optional[str] = None,
        target_role: Optional[HighlightCategory] = None,
        stop_when_out: bool = True,
        burn_labels: bool = True,
        source_type: str = "upload",
        source_url: Optional[str] = None,
    ) -> HighlightJob:
        job = HighlightJob(
            job_id=f"job_{uuid.uuid4().hex[:10]}",
            highlight_category=highlight_category,
            highlight_event_mode=highlight_event_mode,
            selected_player_ids=list(selected_player_ids or []),
            requested_player_name=requested_player_name,
            target_role=target_role,
            stop_when_out=stop_when_out,
            burn_labels=burn_labels,
            source_type=source_type,
            source_url=source_url,
        )
        self.repo.save(job)
        return job

    def start_local_video_job(
        self,
        video_path: str | Path,
        highlight_category: HighlightCategory = HighlightCategory.BATTER,
        highlight_event_mode: HighlightEventMode = HighlightEventMode.ALL_SCORING,
        selected_player_ids: Optional[list[str]] = None,
        requested_player_name: Optional[str] = None,
        target_role: Optional[HighlightCategory] = None,
        stop_when_out: bool = True,
        burn_labels: bool = True,
        config_override: Optional[AppConfig] = None,
        analyze_only: bool = True,
        existing_job: Optional[HighlightJob] = None,
        source_type: str = "local",
    ) -> HighlightJob:
        job = existing_job or self.create_job(
            highlight_category=highlight_category,
            highlight_event_mode=highlight_event_mode,
            selected_player_ids=selected_player_ids,
            requested_player_name=requested_player_name,
            target_role=target_role,
            stop_when_out=stop_when_out,
            burn_labels=burn_labels,
            source_type=source_type,
        )
        job.highlight_category = highlight_category
        job.highlight_event_mode = highlight_event_mode
        job.selected_player_ids = list(selected_player_ids or [])
        job.stop_when_out = stop_when_out
        job.burn_labels = burn_labels
        if requested_player_name is not None:
            job.requested_player_name = requested_player_name
        if target_role is not None:
            job.target_role = target_role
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
        highlight_category: HighlightCategory = HighlightCategory.BATTER,
        highlight_event_mode: HighlightEventMode = HighlightEventMode.ALL_SCORING,
        selected_player_ids: Optional[list[str]] = None,
        requested_player_name: Optional[str] = None,
        target_role: Optional[HighlightCategory] = None,
        stop_when_out: bool = True,
        burn_labels: bool = True,
        config_override: Optional[AppConfig] = None,
        analyze_only: bool = True,
    ) -> HighlightJob:
        job = self.create_job(
            highlight_category=highlight_category,
            highlight_event_mode=highlight_event_mode,
            selected_player_ids=selected_player_ids,
            requested_player_name=requested_player_name,
            target_role=target_role,
            stop_when_out=stop_when_out,
            burn_labels=burn_labels,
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
                    progress_cb=lambda p, m: self._update_download_progress(job, p, m, cancel_ev),
                    cancel_event=cancel_ev,
                    proc_cb=lambda proc: self._register_proc(job.job_id, proc),
                )
                self._clear_proc(job.job_id)
                if cancel_ev.is_set():
                    job.stage = JobStage.CANCELLED
                    job.progress.current_message = "Cancelled by admin"
                    self.repo.save(job)
                    return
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
                self._clear_proc(job.job_id)
                if cancel_ev.is_set():
                    job.stage = JobStage.CANCELLED
                    job.progress.current_message = "Cancelled by admin"
                else:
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
        selected_event_types: Optional[list[EventType]] = None,
        selected_event_ids: Optional[list[str]] = None,
        event_overrides: Optional[list[dict]] = None,
        include_player_journey: Optional[bool] = None,
        burn_labels: Optional[bool] = None,
        generate_both_reels: Optional[bool] = None,
    ) -> HighlightJob:
        job = self.repo.get(job_id)
        if job is None:
            raise KeyError(f"Job not found: {job_id}")
        if job.video is None:
            raise RuntimeError("Job has no analyzed video metadata yet.")

        if burn_labels is not None or generate_both_reels is not None:
            if burn_labels is not None:
                job.burn_labels = burn_labels
            if generate_both_reels is not None:
                job.generate_both_reels = generate_both_reels
            self.repo.save(job)

        if event_overrides:
            override_map = {item["event_id"]: item for item in event_overrides if item.get("event_id")}
            dur = max(0.5, float(job.video.duration_sec or 0.0))
            updated_events = []
            for ev in job.events:
                ov = override_map.get(ev.event_id)
                if ov is None:
                    updated_events.append(ev)
                    continue
                anchor = (
                    ev.action_anchor_ts
                    if ev.action_anchor_ts is not None
                    else max(0.0, ev.scoreboard_change_ts - 4.0)
                )
                pre = ov.get("pre_event_sec")
                post = ov.get("post_event_sec")
                s_ts = ov.get("start_ts")
                e_ts = ov.get("end_ts")
                if s_ts is not None and e_ts is not None:
                    start_ts = max(0.0, float(s_ts))
                    end_ts = min(dur, max(start_ts + 0.5, float(e_ts)))
                else:
                    eff_pre = float(pre) if pre is not None else float(ev.pre_event_sec if ev.pre_event_sec is not None else 6.0)
                    eff_post = float(post) if post is not None else float(ev.post_event_sec if ev.post_event_sec is not None else 5.0)
                    start_ts = max(0.0, anchor - eff_pre)
                    end_ts = min(dur, max(start_ts + 0.5, anchor + eff_post))
                    pre = eff_pre
                    post = eff_post
                updated_events.append(
                    ev.model_copy(
                        update={
                            "delivery_start_ts": round(start_ts, 3),
                            "delivery_end_ts": round(end_ts, 3),
                            "pre_event_sec": float(pre) if pre is not None else ev.pre_event_sec,
                            "post_event_sec": float(post) if post is not None else ev.post_event_sec,
                        }
                    )
                )
            job.events = updated_events
            self.repo.save(job)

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
                    selected_event_types=selected_event_types,
                    selected_event_ids=selected_event_ids,
                    include_player_journey=include_player_journey,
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

    def _register_proc(self, job_id: str, proc: object) -> None:
        with self._lock:
            self._active_procs[job_id] = proc

    def _clear_proc(self, job_id: str) -> None:
        with self._lock:
            self._active_procs.pop(job_id, None)

    def cancel_job(self, job_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(job_id)
            proc = self._active_procs.pop(job_id, None)
        if ev is not None:
            ev.set()
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass

        job = self.repo.get(job_id)
        if job is not None and job.stage not in (JobStage.COMPLETED, JobStage.FAILED, JobStage.CANCELLED):
            job.stage = JobStage.CANCELLED
            job.progress.current_message = "Cancelled by admin"
            self.repo.save(job)
            return True
        return ev is not None

    def shutdown(self) -> None:
        """Signal all running jobs to stop and exit executor immediately (clean Ctrl+C on Windows)."""
        with self._lock:
            events = list(self._cancel_flags.values())
            procs = list(self._active_procs.values())
            self._active_procs.clear()
        for ev in events:
            ev.set()
        for proc in procs:
            try:
                proc.terminate()
            except Exception:
                pass
        try:
            self._executor.shutdown(wait=False, cancel_futures=True)
        except Exception:
            pass

    def _update_download_progress(
        self,
        job: HighlightJob,
        frac: float,
        msg: str,
        cancel_ev: Optional[threading.Event] = None,
    ) -> None:
        if cancel_ev and cancel_ev.is_set():
            return
        job.progress.upload_progress = round(frac * 100.0, 1)
        job.progress.current_message = msg
        self.repo.save(job)
