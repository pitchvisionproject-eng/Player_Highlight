"""End-to-end integration test on real synthetic cricket broadcast videos with real EasyOCR."""

from __future__ import annotations

from pathlib import Path

from app.config import AppConfig
from app.models import EventType, HighlightCategory, HighlightJob, JobStage
from app.pipeline.orchestrator import HighlightPipelineOrchestrator
from app.scoreboard.ocr_engine import EasyOCREngine
from app.video.probe import probe_video
from tests.conftest import make_synthetic_broadcast_video


def test_end_to_end_real_video_dynamic_scoreboard_and_highlights(tmp_path: Path) -> None:
    """
    Creates a real 26s MP4 match video with:
    - Scoreboard placed in TOP-RIGHT corner (not hardcoded bottom)
    - Competing sponsor banner
    - Temporarily hidden scoreboard (14s..16s) simulating replay/transition
    - Batter A (+4), Batter B (+6), Bowler A (+1 wicket)
    Runs the full pipeline with real EasyOCR, parallel segments, clipping, and stitching.
    """
    def scoreboard_timeline(t: float) -> list[str] | None:
        if 14.0 <= t < 16.0:
            return None  # Temporarily hidden scoreboard!
        if t < 6.0:
            return [
                "IND 120/1 (14.1)",
                "KOHLI* 40 (30) | GILL 22 (18)",
                "STARC 2.1-0-14-0",
            ]
        if t < 13.0:
            return [
                "IND 124/1 (14.2)",
                "KOHLI* 44 (31) | GILL 22 (18)",
                "STARC 2.2-0-18-0",
            ]
        if t < 20.0:
            return [
                "IND 130/1 (14.3)",
                "KOHLI 44 (31) | GILL* 28 (19)",
                "STARC 2.3-0-24-0",
            ]
        return [
            "IND 130/2 (14.4)",
            "KOHLI 44 (31) | PANT* 0 (0)",
            "STARC 2.4-0-24-1",
        ]

    video_path = make_synthetic_broadcast_video(
        out_path=tmp_path / "broadcast_match.mp4",
        duration_sec=26.0,
        fps=8,
        position_fn=lambda t: "top-right",
        scoreboard_fn=scoreboard_timeline,
        with_ad_banner=True,
        with_audio=True,
    )

    cfg = AppConfig()
    cfg.sampling.base_sample_interval_sec = 2.0
    cfg.sampling.burst_sample_interval_sec = 1.0
    cfg.sampling.segment_duration_sec = 14.0  # Forces 2 parallel overlapping segments!
    cfg.sampling.segment_overlap_sec = 3.0
    cfg.events.pre_event_sec = 3.0
    cfg.events.post_event_sec = 2.0

    orch = HighlightPipelineOrchestrator(config=cfg, ocr_engine=EasyOCREngine(prefer_gpu=False))
    job = HighlightJob(job_id="job_e2e_test", highlight_category=HighlightCategory.BOTH)
    result = orch.run_full_pipeline(job=job, video_path=video_path)

    assert result.stage == JobStage.COMPLETED
    assert result.detected_roi is not None
    assert "right" in result.detected_roi.position_label
    assert result.benchmark is not None
    assert result.benchmark.segments_processed == 2

    player_names = {p.canonical_name for p in result.players}
    assert any("KOHLI" in n for n in player_names)
    assert any("STARC" in n for n in player_names)

    ev_types = {e.event_type for e in result.events}
    assert EventType.FOUR in ev_types
    assert EventType.SIX in ev_types
    assert EventType.WICKET in ev_types

    # Verify highlight reels exist, are non-empty, and are playable via ffprobe
    assert len(result.highlights) >= 2
    for reel in result.highlights:
        out_file = Path(reel.file_path)
        assert out_file.exists()
        meta = probe_video(out_file)
        assert meta.duration_sec > 1.5
        assert meta.has_audio is True
