"""Tests for delivery timestamp localization and video clipping/stitching."""

from pathlib import Path

from app.config import EventDetectionConfig
from app.events.timestamp_locator import DeliveryTimestampLocator
from app.models import CricketEvent, EventType, HighlightCategory
from app.video.clipper import ParallelVideoClipper
from app.video.probe import probe_video
from app.video.stitcher import HighlightStitcher
from tests.conftest import make_synthetic_broadcast_video


def test_timestamp_locator_anchors_before_scoreboard_update(tmp_path: Path) -> None:
    video_path = make_synthetic_broadcast_video(tmp_path / "match.mp4", duration_sec=20.0, fps=10, with_audio=False)
    ev = CricketEvent(
        event_id="ev_1",
        event_type=EventType.SIX,
        category=HighlightCategory.BATTER,
        primary_player_id="pl_1",
        primary_player_name="KOHLI",
        scoreboard_change_ts=14.0,
        delivery_start_ts=8.0,
        delivery_end_ts=19.0,
        confidence=0.9,
    )
    locator = DeliveryTimestampLocator(EventDetectionConfig(pre_event_sec=5.0, post_event_sec=4.0))
    refined = locator.refine_events(str(video_path), [ev], video_duration_sec=20.0)
    assert len(refined) == 1
    # Delivery start must precede scoreboard update timestamp!
    assert 0.0 <= refined[0].delivery_start_ts < ev.scoreboard_change_ts
    assert refined[0].delivery_end_ts <= 20.0


def test_clipper_and_stitcher_preserve_chronology_and_audio(tmp_path: Path) -> None:
    video_path = make_synthetic_broadcast_video(tmp_path / "match_av.mp4", duration_sec=18.0, fps=10, with_audio=True)
    meta = probe_video(video_path)
    assert meta.has_audio is True

    events = [
        CricketEvent(
            event_id="ev_b",
            event_type=EventType.SIX,
            category=HighlightCategory.BATTER,
            primary_player_id="pl_k",
            primary_player_name="KOHLI",
            scoreboard_change_ts=14.0,
            delivery_start_ts=11.0,
            delivery_end_ts=15.0,
            confidence=0.95,
        ),
        CricketEvent(
            event_id="ev_a",
            event_type=EventType.FOUR,
            category=HighlightCategory.BATTER,
            primary_player_id="pl_k",
            primary_player_name="KOHLI",
            scoreboard_change_ts=6.0,
            delivery_start_ts=2.5,
            delivery_end_ts=6.5,
            confidence=0.95,
        ),
    ]

    clipper = ParallelVideoClipper()
    clips = clipper.extract_clips(
        video=meta,
        events=events,
        output_dir=tmp_path / "clips",
        target_category=HighlightCategory.BATTER,
    )
    assert len(clips) == 2
    assert clips[0].start_ts < clips[1].start_ts  # chronological order

    stitcher = HighlightStitcher()
    reels = stitcher.stitch_all(clips=clips, output_dir=tmp_path / "highlights", has_audio=meta.has_audio)
    assert len(reels) == 1
    reel = reels[0]
    assert reel.clip_count == 2
    out_meta = probe_video(reel.file_path)
    assert out_meta.has_audio is True
    assert out_meta.duration_sec >= 7.0


def test_clipper_key_highlights_vs_all_scoring_filter(tmp_path: Path) -> None:
    from app.models import HighlightEventMode

    video_path = make_synthetic_broadcast_video(tmp_path / "filter_test.mp4", duration_sec=12.0, fps=8, with_audio=False)
    meta = probe_video(video_path)
    events = [
        CricketEvent(
            event_id="ev_single",
            event_type=EventType.RUNS,
            category=HighlightCategory.BATTER,
            primary_player_id="pl_k",
            primary_player_name="KOHLI",
            scoreboard_change_ts=4.0,
            delivery_start_ts=1.0,
            delivery_end_ts=4.5,
            runs_delta=1,
            confidence=0.95,
        ),
        CricketEvent(
            event_id="ev_four",
            event_type=EventType.FOUR,
            category=HighlightCategory.BATTER,
            primary_player_id="pl_k",
            primary_player_name="KOHLI",
            scoreboard_change_ts=8.0,
            delivery_start_ts=5.0,
            delivery_end_ts=8.5,
            runs_delta=4,
            confidence=0.95,
        ),
        CricketEvent(
            event_id="ev_over",
            event_type=EventType.OVER_COMPLETED,
            category=HighlightCategory.BOWLER,
            primary_player_id="pl_b",
            primary_player_name="BUMRAH",
            scoreboard_change_ts=10.0,
            delivery_start_ts=7.0,
            delivery_end_ts=10.5,
            confidence=0.90,
        ),
    ]
    clipper = ParallelVideoClipper()
    key_clips = clipper.extract_clips(
        video=meta,
        events=events,
        output_dir=tmp_path / "key",
        target_category=HighlightCategory.BOTH,
        highlight_event_mode=HighlightEventMode.KEY_HIGHLIGHTS,
    )
    assert [c.event_type for c in key_clips] == [EventType.FOUR]

    all_clips = clipper.extract_clips(
        video=meta,
        events=events,
        output_dir=tmp_path / "all",
        target_category=HighlightCategory.BOTH,
        highlight_event_mode=HighlightEventMode.ALL_SCORING,
    )
    assert [c.event_type for c in all_clips] == [EventType.RUNS, EventType.FOUR]


def test_player_journey_orders_entry_first_and_batter_wicket_last(tmp_path: Path) -> None:
    video_path = make_synthetic_broadcast_video(tmp_path / "journey.mp4", duration_sec=16.0, fps=8, with_audio=False)
    meta = probe_video(video_path)
    events = [
        CricketEvent(
            event_id="ev_50",
            event_type=EventType.HALF_CENTURY,
            category=HighlightCategory.BATTER,
            primary_player_id="pl_k",
            primary_player_name="KOHLI",
            scoreboard_change_ts=8.0,
            delivery_start_ts=6.0,
            delivery_end_ts=8.0,
            confidence=0.95,
        ),
        CricketEvent(
            event_id="ev_entry",
            event_type=EventType.PLAYER_ENTRY,
            category=HighlightCategory.BATTER,
            primary_player_id="pl_k",
            primary_player_name="KOHLI",
            scoreboard_change_ts=2.0,
            delivery_start_ts=1.0,
            delivery_end_ts=3.0,
            confidence=0.95,
        ),
        # Bowler wicket where Kohli is secondary_player_id (the batter dismissed)
        CricketEvent(
            event_id="ev_out",
            event_type=EventType.WICKET,
            category=HighlightCategory.BOWLER,
            primary_player_id="pl_b",
            primary_player_name="STARC",
            secondary_player_id="pl_k",
            secondary_player_name="KOHLI",
            scoreboard_change_ts=13.0,
            delivery_start_ts=11.0,
            delivery_end_ts=13.5,
            confidence=0.95,
        ),
    ]
    clipper = ParallelVideoClipper()
    clips = clipper.extract_clips(
        video=meta,
        events=events,
        output_dir=tmp_path / "journey_clips",
        target_category=HighlightCategory.BATTER,
        selected_player_ids=["pl_k"],
        selected_event_types=[EventType.PLAYER_ENTRY, EventType.HALF_CENTURY, EventType.WICKET],
        include_player_journey=True,
    )
    assert [c.event_type for c in clips] == [
        EventType.PLAYER_ENTRY,
        EventType.HALF_CENTURY,
        EventType.WICKET,
    ]
    assert [c.journey_order for c in clips] == [0, 1, 2]

    reels = HighlightStitcher().stitch_all(clips, output_dir=tmp_path / "journey_reels", has_audio=False)
    assert len(reels) == 1
    assert reels[0].clip_ids == [c.clip_id for c in clips]
