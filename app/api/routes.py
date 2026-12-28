"""REST API endpoints for video ingestion, analysis, highlight generation, and streaming."""

from __future__ import annotations

import os
import shutil
import uuid
from pathlib import Path
from typing import Optional

import psutil
from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.config import AppConfig, JOBS_DIR, UPLOAD_DIR
from app.models import EventType, HighlightCategory, HighlightEventMode, HighlightJob, JobStage
from app.pipeline.job_manager import JobManager
from app.video.downloader import is_supported_youtube_url
from app.video.probe import detect_hardware_encoder

router = APIRouter(prefix="/api", tags=["cricket-highlights"])


class LocalVideoRequest(BaseModel):
    file_path: str
    highlight_category: HighlightCategory = HighlightCategory.BATTER
    highlight_event_mode: HighlightEventMode = HighlightEventMode.ALL_SCORING
    selected_player_ids: list[str] = Field(default_factory=list)
    requested_player_name: Optional[str] = None
    target_role: Optional[HighlightCategory] = None
    stop_when_out: bool = True
    burn_labels: bool = True
    analyze_only: bool = True
    pre_event_sec: float = Field(default=6.0, ge=0.5, le=60.0)
    post_event_sec: float = Field(default=5.0, ge=0.5, le=60.0)
    sample_interval_sec: float = Field(default=3.5, ge=0.2, le=10.0)
    segment_duration_sec: float = Field(default=180.0, ge=15.0, le=1800.0)
    max_analysis_workers: int = Field(default=0, ge=0, le=16)
    max_clip_workers: int = Field(default=0, ge=0, le=16)


class YouTubeVideoRequest(BaseModel):
    url: str
    highlight_category: HighlightCategory = HighlightCategory.BATTER
    highlight_event_mode: HighlightEventMode = HighlightEventMode.ALL_SCORING
    selected_player_ids: list[str] = Field(default_factory=list)
    requested_player_name: Optional[str] = None
    target_role: Optional[HighlightCategory] = None
    stop_when_out: bool = True
    burn_labels: bool = True
    analyze_only: bool = True
    pre_event_sec: float = Field(default=6.0, ge=0.5, le=60.0)
    post_event_sec: float = Field(default=5.0, ge=0.5, le=60.0)
    sample_interval_sec: float = Field(default=3.5, ge=0.2, le=10.0)
    segment_duration_sec: float = Field(default=180.0, ge=15.0, le=1800.0)
    max_analysis_workers: int = Field(default=0, ge=0, le=16)
    max_clip_workers: int = Field(default=0, ge=0, le=16)


class EventClipOverride(BaseModel):
    event_id: str
    pre_event_sec: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    post_event_sec: Optional[float] = Field(default=None, ge=0.0, le=60.0)
    start_ts: Optional[float] = Field(default=None, ge=0.0)
    end_ts: Optional[float] = Field(default=None, ge=0.0)


class GenerateHighlightsRequest(BaseModel):
    highlight_category: HighlightCategory = HighlightCategory.BATTER
    highlight_event_mode: Optional[HighlightEventMode] = None
    selected_player_ids: list[str] = Field(default_factory=list)
    selected_event_types: Optional[list[EventType]] = None
    selected_event_ids: Optional[list[str]] = None
    event_overrides: list[EventClipOverride] = Field(default_factory=list)
    include_player_journey: bool = True
    burn_labels: Optional[bool] = None
    generate_both_reels: bool = True


def _get_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def _build_config(
    pre_event_sec: float,
    post_event_sec: float,
    sample_interval_sec: float,
    segment_duration_sec: float,
    max_analysis_workers: int = 0,
    max_clip_workers: int = 0,
) -> AppConfig:
    cfg = AppConfig()
    cfg.events.pre_event_sec = pre_event_sec
    cfg.events.post_event_sec = post_event_sec
    cfg.sampling.base_sample_interval_sec = sample_interval_sec
    cfg.sampling.segment_duration_sec = segment_duration_sec
    cfg.workers.max_analysis_workers = max_analysis_workers
    cfg.workers.max_clip_workers = max_clip_workers
    return cfg


@router.get("/health")
def health_check() -> dict:
    vm = psutil.virtual_memory()
    gpu_avail = False
    try:
        import torch
        gpu_avail = bool(torch.cuda.is_available())
    except Exception:
        pass
    from app.scoreboard.ocr_engine import RapidOCREngine

    return {
        "status": "ok",
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gb": round(vm.total / (1024 ** 3), 2),
        "ram_available_gb": round(vm.available / (1024 ** 3), 2),
        "ram_percent": vm.percent,
        "gpu_available": gpu_avail,
        "ocr_backend": "rapidocr (fast)" if RapidOCREngine.is_available() else "easyocr (slow CPU)",
        "ffmpeg_encoder": detect_hardware_encoder(),
        "yt_dlp_available": shutil.which("yt-dlp") is not None,
    }


@router.post("/jobs/upload", response_model=HighlightJob)
async def upload_and_process(
    request: Request,
    filename: str = Query(default="match_video.mp4"),
    highlight_category: HighlightCategory = Query(default=HighlightCategory.BATTER),
    highlight_event_mode: HighlightEventMode = Query(default=HighlightEventMode.ALL_SCORING),
    requested_player_name: Optional[str] = Query(default=None),
    target_role: Optional[HighlightCategory] = Query(default=None),
    stop_when_out: bool = Query(default=True),
    burn_labels: bool = Query(default=True),
    analyze_only: bool = Query(default=True),
    pre_event_sec: float = Query(default=6.0, ge=0.5, le=60.0),
    post_event_sec: float = Query(default=5.0, ge=0.5, le=60.0),
    sample_interval_sec: float = Query(default=3.5, ge=0.2, le=10.0),
    segment_duration_sec: float = Query(default=180.0, ge=15.0, le=1800.0),
    max_analysis_workers: int = Query(default=0, ge=0, le=16),
    max_clip_workers: int = Query(default=0, ge=0, le=16),
) -> HighlightJob:
    """Stream raw request body directly to disk so multi-GB uploads do not exhaust RAM."""
    manager = _get_manager(request)
    safe_name = Path(filename).name or f"upload_{uuid.uuid4().hex[:8]}.mp4"
    eff_role = target_role or (
        highlight_category if highlight_category in (HighlightCategory.BATTER, HighlightCategory.BOWLER) else None
    )
    job = manager.create_job(
        highlight_category=highlight_category,
        highlight_event_mode=highlight_event_mode,
        requested_player_name=requested_player_name,
        target_role=eff_role,
        stop_when_out=stop_when_out,
        burn_labels=burn_labels,
        source_type="upload",
    )
    job.stage = JobStage.UPLOADING
    job.progress.current_message = f"Uploading {safe_name}..."
    manager.repo.save(job)

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest_path = UPLOAD_DIR / f"{job.job_id}_{safe_name}"
    total_bytes = int(request.headers.get("content-length") or 0)
    written = 0

    try:
        with open(dest_path, "wb") as f:
            async for chunk in request.stream():
                if not chunk:
                    continue
                f.write(chunk)
                written += len(chunk)
                if total_bytes > 0:
                    job.progress.upload_progress = round(min(99.0, (written / total_bytes) * 100.0), 1)
                    manager.repo.save(job)
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        job.stage = JobStage.FAILED
        job.error = f"Upload failed: {exc}"
        manager.repo.save(job)
        raise HTTPException(status_code=500, detail=str(exc))

    if written == 0:
        dest_path.unlink(missing_ok=True)
        job.stage = JobStage.FAILED
        job.error = "Uploaded file was empty."
        manager.repo.save(job)
        raise HTTPException(status_code=400, detail="Uploaded file was empty.")

    cfg = _build_config(
        pre_event_sec,
        post_event_sec,
        sample_interval_sec,
        segment_duration_sec,
        max_analysis_workers,
        max_clip_workers,
    )
    return manager.start_local_video_job(
        video_path=dest_path,
        highlight_category=highlight_category,
        highlight_event_mode=highlight_event_mode,
        requested_player_name=requested_player_name,
        target_role=eff_role,
        stop_when_out=stop_when_out,
        burn_labels=burn_labels,
        config_override=cfg,
        analyze_only=analyze_only,
        existing_job=job,
        source_type="upload",
    )


@router.post("/jobs/local", response_model=HighlightJob)
def process_local_video(request: Request, payload: LocalVideoRequest) -> HighlightJob:
    path = Path(payload.file_path)
    if not path.exists() or not path.is_file():
        raise HTTPException(status_code=404, detail=f"Local video file not found: {payload.file_path}")
    cfg = _build_config(
        payload.pre_event_sec,
        payload.post_event_sec,
        payload.sample_interval_sec,
        payload.segment_duration_sec,
        payload.max_analysis_workers,
        payload.max_clip_workers,
    )
    eff_role = payload.target_role or (
        payload.highlight_category
        if payload.highlight_category in (HighlightCategory.BATTER, HighlightCategory.BOWLER)
        else None
    )
    manager = _get_manager(request)
    return manager.start_local_video_job(
        video_path=path,
        highlight_category=payload.highlight_category,
        highlight_event_mode=payload.highlight_event_mode,
        selected_player_ids=payload.selected_player_ids,
        requested_player_name=payload.requested_player_name,
        target_role=eff_role,
        stop_when_out=payload.stop_when_out,
        burn_labels=payload.burn_labels,
        config_override=cfg,
        analyze_only=payload.analyze_only,
        source_type="local",
    )


@router.post("/jobs/youtube", response_model=HighlightJob)
def process_youtube_video(request: Request, payload: YouTubeVideoRequest) -> HighlightJob:
    if not is_supported_youtube_url(payload.url):
        raise HTTPException(status_code=400, detail="Invalid or unsupported YouTube URL.")
    cfg = _build_config(
        payload.pre_event_sec,
        payload.post_event_sec,
        payload.sample_interval_sec,
        payload.segment_duration_sec,
        payload.max_analysis_workers,
        payload.max_clip_workers,
    )
    eff_role = payload.target_role or (
        payload.highlight_category
        if payload.highlight_category in (HighlightCategory.BATTER, HighlightCategory.BOWLER)
        else None
    )
    manager = _get_manager(request)
    return manager.start_youtube_job(
        youtube_url=payload.url,
        highlight_category=payload.highlight_category,
        highlight_event_mode=payload.highlight_event_mode,
        selected_player_ids=payload.selected_player_ids,
        requested_player_name=payload.requested_player_name,
        target_role=eff_role,
        stop_when_out=payload.stop_when_out,
        burn_labels=payload.burn_labels,
        config_override=cfg,
        analyze_only=payload.analyze_only,
    )


@router.get("/jobs", response_model=list[HighlightJob])
def list_jobs(request: Request, limit: int = Query(default=25, ge=1, le=100)) -> list[HighlightJob]:
    return _get_manager(request).repo.list_all(limit=limit)


@router.get("/jobs/{job_id}", response_model=HighlightJob)
def get_job(request: Request, job_id: str) -> HighlightJob:
    job = _get_manager(request).repo.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return job


@router.post("/jobs/{job_id}/generate", response_model=HighlightJob)
def generate_selected_highlights(
    request: Request,
    job_id: str,
    payload: GenerateHighlightsRequest,
) -> HighlightJob:
    manager = _get_manager(request)
    try:
        return manager.regenerate_highlights(
            job_id=job_id,
            category=payload.highlight_category,
            selected_player_ids=payload.selected_player_ids,
            highlight_event_mode=payload.highlight_event_mode,
            selected_event_types=payload.selected_event_types,
            selected_event_ids=payload.selected_event_ids,
            event_overrides=[ov.model_dump() for ov in payload.event_overrides],
            include_player_journey=payload.include_player_journey,
            burn_labels=payload.burn_labels,
            generate_both_reels=payload.generate_both_reels,
        )
    except KeyError:
        raise HTTPException(status_code=404, detail="Job not found")
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@router.get("/jobs/{job_id}/source-video")
def stream_source_video(request: Request, job_id: str) -> FileResponse:
    """Serve analyzed source video with byte-range support for pre-generate piece preview."""
    job = _get_manager(request).repo.get(job_id)
    if job is None or job.video is None:
        raise HTTPException(status_code=404, detail="Source video not found")
    path = Path(job.video.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Source video file missing")
    return FileResponse(path, media_type="video/mp4")


@router.post("/jobs/{job_id}/cancel")
def cancel_job(request: Request, job_id: str) -> dict:
    ok = _get_manager(request).cancel_job(job_id)
    return {"job_id": job_id, "cancellation_requested": ok}


@router.delete("/jobs/{job_id}")
def delete_job(request: Request, job_id: str) -> dict:
    manager = _get_manager(request)
    manager.cancel_job(job_id)
    deleted = manager.repo.delete(job_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Job not found")
    job_dir = JOBS_DIR / job_id
    if job_dir.exists():
        shutil.rmtree(job_dir, ignore_errors=True)
    return {"deleted": True, "job_id": job_id}


@router.get("/jobs/{job_id}/roi-preview")
def get_roi_preview(request: Request, job_id: str) -> FileResponse:
    job = _get_manager(request).repo.get(job_id)
    if job is None or not job.roi_preview_path:
        raise HTTPException(status_code=404, detail="ROI preview not available")
    path = Path(job.roi_preview_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="ROI preview file missing")
    return FileResponse(path, media_type="image/jpeg")


@router.get("/jobs/{job_id}/highlights/{reel_id}/download")
def download_highlight_reel(
    request: Request,
    job_id: str,
    reel_id: str,
    download: bool = Query(default=False),
) -> FileResponse:
    job = _get_manager(request).repo.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    reel = next((r for r in job.highlights if r.reel_id == reel_id), None)
    if reel is None:
        raise HTTPException(status_code=404, detail="Highlight reel not found")
    path = Path(reel.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Highlight video file missing")
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{path.name}"'
    return FileResponse(path, media_type="video/mp4", headers=headers)


@router.get("/jobs/{job_id}/clips/{clip_id}/download")
def download_event_clip(
    request: Request,
    job_id: str,
    clip_id: str,
    download: bool = Query(default=False),
) -> FileResponse:
    job = _get_manager(request).repo.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    clip = next((c for c in job.clips if c.clip_id == clip_id), None)
    if clip is None:
        raise HTTPException(status_code=404, detail="Clip not found")
    path = Path(clip.file_path)
    if not path.exists():
        raise HTTPException(status_code=404, detail="Clip file missing")
    headers = {}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{path.name}"'
    return FileResponse(path, media_type="video/mp4", headers=headers)
