"""Central configuration for scoreboard detection, OCR, event tracking, clipping, and parallelism."""

from __future__ import annotations

import os
from pathlib import Path
from pydantic import BaseModel, Field


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.environ.get("CRICKET_DATA_DIR", BASE_DIR / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
JOBS_DIR = DATA_DIR / "jobs"
DB_PATH = DATA_DIR / "cricket_highlights.db"


class SamplingConfig(BaseModel):
    """Adaptive frame sampling & segment partitioning configuration."""

    base_sample_interval_sec: float = Field(default=3.5, ge=0.2, le=10.0)
    burst_sample_interval_sec: float = Field(default=1.0, ge=0.1, le=2.0)
    burst_duration_sec: float = Field(default=1.8, ge=0.5, le=15.0)
    coarse_stride_sec: float = Field(
        default=45.0,
        ge=5.0,
        le=120.0,
        description="Fast coarse jump stride to locate where the target player is active on long videos.",
    )
    use_coarse_to_fine: bool = Field(
        default=True,
        description="Coarse-scan long videos to skip hours where the target player isn't on the scoreboard.",
    )
    roi_diff_threshold: float = Field(
        default=0.024,
        ge=0.005,
        le=0.5,
        description="Max local-block MAD threshold on interior ROI grayscale to trigger burst + OCR.",
    )
    segment_duration_sec: float = Field(
        default=180.0,
        ge=15.0,
        le=1800.0,
        description="Duration of each parallel video analysis segment.",
    )
    segment_overlap_sec: float = Field(
        default=12.0,
        ge=0.0,
        le=60.0,
        description="Overlap across segment boundaries to prevent missed events.",
    )


class ScoreboardDetectionConfig(BaseModel):
    """Dynamic scoreboard localization parameters."""

    initial_probe_frames: int = Field(default=8, ge=3, le=30)
    redetect_interval_sec: float = Field(default=45.0, ge=5.0, le=300.0)
    missing_frames_before_redetect: int = Field(default=4, ge=2, le=30)
    min_confidence: float = Field(default=0.35, ge=0.05, le=0.95)
    candidate_padding_px: int = Field(default=8, ge=0, le=40)


class EventDetectionConfig(BaseModel):
    """Scoreboard state transition & timestamp localization configuration."""

    stability_readings_required: int = Field(default=1, ge=1, le=5)
    reconciliation_window_sec: float = Field(
        default=4.0,
        ge=0.5,
        le=15.0,
        description="Wait window to reconcile team wicket vs bowler wicket.",
    )
    lookback_window_sec: float = Field(default=16.0, ge=4.0, le=45.0)
    lookahead_window_sec: float = Field(default=4.0, ge=0.0, le=15.0)
    pre_event_sec: float = Field(default=6.0, ge=1.0, le=30.0)
    post_event_sec: float = Field(default=5.0, ge=1.0, le=30.0)
    min_event_confidence: float = Field(default=0.55, ge=0.1, le=0.95)
    include_dot_balls: bool = Field(default=True)
    include_singles_twos_threes: bool = Field(default=True)
    stop_when_out: bool = Field(default=True)
    dismissal_confirm_window_sec: float = Field(
        default=60.0,
        ge=10.0,
        le=1200.0,
        description="Keep scanning this many seconds (default 1 min) after a wicket to confirm the player did not reappear.",
    )
    burn_labels: bool = Field(default=True)
    highlight_event_mode: str = Field(default="all_scoring")  # key_highlights | all_scoring
    duplicate_event_merge_sec: float = Field(default=5.0, ge=1.0, le=20.0)


class WorkerConfig(BaseModel):
    """Parallelism, retry, and resource guardrails."""

    max_analysis_workers: int = Field(default=0, ge=0, le=32, description="0 = auto-scale RAM-safe")
    max_clip_workers: int = Field(default=0, ge=0, le=32, description="0 = auto-scale")
    max_ram_percent: float = Field(default=92.0, ge=50.0, le=98.0)
    max_retries: int = Field(default=2, ge=0, le=5)
    prefer_gpu: bool = Field(default=True)
    use_process_pool: bool = Field(
        default=True,
        description="Use separate OS processes for EasyOCR so workers bypass GIL & single-model lock.",
    )
    ocr_canvas_size: int = Field(default=960, ge=480, le=1920)
    ocr_backend: str = Field(default="auto", description="auto | rapidocr | easyocr")


class AppConfig(BaseModel):
    """Root application configuration."""

    sampling: SamplingConfig = Field(default_factory=SamplingConfig)
    scoreboard: ScoreboardDetectionConfig = Field(default_factory=ScoreboardDetectionConfig)
    events: EventDetectionConfig = Field(default_factory=EventDetectionConfig)
    workers: WorkerConfig = Field(default_factory=WorkerConfig)


def ensure_directories() -> None:
    """Create application runtime directories if absent."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    JOBS_DIR.mkdir(parents=True, exist_ok=True)
