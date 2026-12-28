"""Domain models and API schemas for the cricket highlight pipeline."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional
from pydantic import BaseModel, Field


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HighlightCategory(str, Enum):
    BATTER = "batter"
    BOWLER = "bowler"
    BOTH = "both"


class HighlightEventMode(str, Enum):
    KEY_HIGHLIGHTS = "key_highlights"  # 4s, 6s, wickets, maidens, milestones
    ALL_SCORING = "all_scoring"        # Also includes +1, +2, +3 batter runs


class JobStage(str, Enum):
    QUEUED = "queued"
    UPLOADING = "uploading"
    DOWNLOADING = "downloading"
    PROBING = "probing"
    DETECTING_SCOREBOARD = "detecting_scoreboard"
    ANALYZING_SEGMENTS = "analyzing_segments"
    DETECTING_EVENTS = "detecting_events"
    AWAITING_REVIEW = "awaiting_review"
    CLIPPING = "clipping"
    STITCHING = "stitching"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class EventType(str, Enum):
    PLAYER_ENTRY = "player_entry"
    FOUR = "four"
    SIX = "six"
    HALF_CENTURY = "half_century"
    CENTURY = "century"
    RUNS = "runs"
    BALL_FACED = "ball_faced"
    WICKET = "wicket"
    RUN_OUT = "run_out"
    OVER_COMPLETED = "over_completed"
    MAIDEN_OVER = "maiden_over"
    MILESTONE = "milestone"
    EXTRAS = "extras"


class PlayerRole(str, Enum):
    BATTER = "batter"
    BOWLER = "bowler"
    ALLROUNDER = "allrounder"


class BoundingBox(BaseModel):
    """Normalized and pixel bounding box for detected scoreboard ROI."""

    x: int
    y: int
    width: int
    height: int
    frame_width: int = 0
    frame_height: int = 0
    position_label: str = "unknown"  # top, bottom, left, right, corner, center
    layout_orientation: str = "horizontal"  # horizontal | vertical | compact
    confidence: float = 0.0

    @property
    def area(self) -> int:
        return max(0, self.width) * max(0, self.height)

    def as_tuple(self) -> tuple[int, int, int, int]:
        return (self.x, self.y, self.width, self.height)

    def clamp(self, frame_w: int, frame_h: int) -> "BoundingBox":
        x = max(0, min(self.x, max(0, frame_w - 1)))
        y = max(0, min(self.y, max(0, frame_h - 1)))
        w = max(1, min(self.width, frame_w - x))
        h = max(1, min(self.height, frame_h - y))
        return self.model_copy(
            update={"x": x, "y": y, "width": w, "height": h, "frame_width": frame_w, "frame_height": frame_h}
        )


class BatterStats(BaseModel):
    name: str
    runs: Optional[int] = None
    balls: Optional[int] = None
    fours: Optional[int] = None
    sixes: Optional[int] = None
    on_strike: bool = False
    confidence: float = 0.0


class BowlerStats(BaseModel):
    name: str
    overs: Optional[float] = None  # e.g. 3.4 means 3 overs 4 balls
    overs_balls: Optional[int] = None  # total legal balls bowled e.g. 22
    maidens: Optional[int] = None
    runs_conceded: Optional[int] = None
    wickets: Optional[int] = None
    confidence: float = 0.0


class ScoreboardReading(BaseModel):
    """Structured OCR reading extracted from a single sampled frame."""

    timestamp_sec: float
    frame_index: int = 0
    scoreboard_visible: bool = True
    roi: Optional[BoundingBox] = None
    team_name: Optional[str] = None
    team_runs: Optional[int] = None
    team_wickets: Optional[int] = None
    overs: Optional[float] = None
    overs_balls: Optional[int] = None
    batters: list[BatterStats] = Field(default_factory=list)
    bowler: Optional[BowlerStats] = None
    dismissal_text: Optional[str] = None
    raw_text: str = ""
    confidence: float = 0.0


class PlayerRecord(BaseModel):
    """Tracked match participant across the video."""

    player_id: str
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    roles: list[PlayerRole] = Field(default_factory=list)
    latest_runs: int = 0
    latest_balls: int = 0
    latest_fours: int = 0
    latest_sixes: int = 0
    latest_overs: float = 0.0
    latest_runs_conceded: int = 0
    latest_wickets: int = 0
    latest_maidens: int = 0
    first_seen_sec: float = 0.0
    first_batter_seen_sec: Optional[float] = None
    first_bowler_seen_sec: Optional[float] = None
    last_seen_sec: float = 0.0
    is_dismissed: bool = False
    dismissed_at_sec: Optional[float] = None
    dismissal_type: Optional[str] = None
    confidence: float = 0.0


class CricketEvent(BaseModel):
    """Detected cricket event anchored to scoreboard delta and delivery window."""

    event_id: str
    event_type: EventType
    category: HighlightCategory  # batter or bowler (or both for multi-player events)
    primary_player_id: str
    primary_player_name: str
    secondary_player_id: Optional[str] = None
    secondary_player_name: Optional[str] = None
    involved_players: list[str] = Field(default_factory=list)
    scoreboard_change_ts: float
    delivery_start_ts: float
    delivery_end_ts: float
    action_anchor_ts: Optional[float] = None
    pre_event_sec: Optional[float] = None
    post_event_sec: Optional[float] = None
    over_number: Optional[int] = None
    over_ball: Optional[str] = None
    event_subtype: Optional[str] = None
    dismissal_type: Optional[str] = None
    label: str = ""
    milestone_tags: list[str] = Field(default_factory=list)
    runs_delta: int = 0
    balls_delta: int = 0
    wickets_delta: int = 0
    is_boundary_confirmed: Optional[bool] = None
    description: str = ""
    confidence: float = 0.0
    needs_review: bool = False
    review_reason: Optional[str] = None
    before_summary: dict[str, Any] = Field(default_factory=dict)
    after_summary: dict[str, Any] = Field(default_factory=dict)


class ExtractedClip(BaseModel):
    clip_id: str
    event_id: str
    player_id: str
    player_name: str
    role: HighlightCategory
    event_type: EventType
    label: str = ""
    over_number: Optional[int] = None
    over_ball: Optional[str] = None
    start_ts: float
    end_ts: float
    duration_sec: float
    file_path: str
    journey_order: int = 1  # 0 = player entry (start), 1 = chronological event/milestone, 2 = wicket/dismissal (end)
    confidence: float = 0.0
    needs_review: bool = False


class HighlightReel(BaseModel):
    reel_id: str
    player_id: str
    player_name: str
    role: HighlightCategory
    reel_kind: str = "highlights_only"  # all_events | highlights_only
    title: str = ""
    clip_count: int
    total_duration_sec: float
    file_path: str
    clip_ids: list[str] = Field(default_factory=list)


class VideoMetadata(BaseModel):
    file_path: str
    filename: str
    duration_sec: float
    fps: float
    width: int
    height: int
    has_audio: bool = False
    codec: str = "unknown"
    file_size_bytes: int = 0


class StageProgress(BaseModel):
    upload_progress: float = 0.0
    analysis_progress: float = 0.0
    scoreboard_status: str = "pending"
    player_identification_status: str = "pending"
    event_detection_progress: float = 0.0
    clipping_progress: float = 0.0
    stitching_progress: float = 0.0
    current_message: str = "Queued"


class BenchmarkStats(BaseModel):
    video_duration_sec: float = 0.0
    total_elapsed_sec: float = 0.0
    frames_sampled: int = 0
    ocr_calls_executed: int = 0
    ocr_calls_skipped_by_cache: int = 0
    segments_processed: int = 0
    workers_used: int = 1
    realtime_speedup: float = 0.0
    projected_1h_minutes: float = 0.0
    projected_6h_hours: float = 0.0


class HighlightJob(BaseModel):
    job_id: str
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    stage: JobStage = JobStage.QUEUED
    highlight_category: HighlightCategory = HighlightCategory.BATTER
    highlight_event_mode: HighlightEventMode = HighlightEventMode.ALL_SCORING
    selected_player_ids: list[str] = Field(default_factory=list)
    requested_player_name: Optional[str] = None
    target_role: Optional[HighlightCategory] = None
    target_player_id: Optional[str] = None
    target_player_found: bool = False
    stop_when_out: bool = True
    burn_labels: bool = True
    generate_both_reels: bool = True
    tracking_started_ts: Optional[float] = None
    tracking_stopped_ts: Optional[float] = None
    stop_reason: Optional[str] = None
    dismissal_type: Optional[str] = None
    skipped_video_sec: float = 0.0
    active_spell_count: int = 0
    selected_event_types: list[EventType] = Field(default_factory=list)
    selected_event_ids: list[str] = Field(default_factory=list)
    include_player_journey: bool = True
    source_type: str = "upload"  # upload | youtube | local
    source_url: Optional[str] = None
    video: Optional[VideoMetadata] = None
    detected_roi: Optional[BoundingBox] = None
    roi_preview_path: Optional[str] = None
    progress: StageProgress = Field(default_factory=StageProgress)
    players: list[PlayerRecord] = Field(default_factory=list)
    events: list[CricketEvent] = Field(default_factory=list)
    clips: list[ExtractedClip] = Field(default_factory=list)
    highlights: list[HighlightReel] = Field(default_factory=list)
    benchmark: Optional[BenchmarkStats] = None
    error: Optional[str] = None
