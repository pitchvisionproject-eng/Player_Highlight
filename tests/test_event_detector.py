"""Tests for batter/bowler event detection, run-outs vs wickets, extras, and overlap sync."""

from app.config import EventDetectionConfig
from app.events.detector import ScoreboardEventDetector
from app.events.state_tracker import MatchStateSynchronizer
from app.models import EventType, HighlightCategory
from tests.conftest import make_reading


def test_batter_four_six_runs_and_bowler_wicket_and_runout() -> None:
    readings = [
        make_reading(0.0, 100, 1, 12.0, [("KOHLI", 45, 32, 4, 1), ("GILL", 28, 19, 3, 0)], ("STARC", 3.0, 18, 0, 0)),
        # +4 boundary to Kohli
        make_reading(5.0, 104, 1, 12.1, [("KOHLI", 49, 33, 5, 1), ("GILL", 28, 19, 3, 0)], ("STARC", 3.1, 22, 0, 0)),
        # +6 boundary to Gill
        make_reading(12.0, 110, 1, 12.2, [("KOHLI", 49, 33, 5, 1), ("GILL", 34, 20, 3, 1)], ("STARC", 3.2, 28, 0, 0)),
        # Temporarily hidden scoreboard (replay/transition) - must NOT reset state!
        make_reading(15.0, visible=False),
        # Bowler wicket: Starc gets Gill out
        make_reading(20.0, 110, 2, 12.3, [("KOHLI", 49, 33, 5, 1), ("PANT", 0, 0, 0, 0)], ("STARC", 3.3, 28, 1, 0)),
        # Extras (+4 byes): team runs +4 while batter runs stay 0
        make_reading(26.0, 114, 2, 12.4, [("KOHLI", 49, 34, 5, 1), ("PANT", 0, 0, 0, 0)], ("STARC", 3.4, 28, 1, 0)),
        # Run-out: team wickets +1 (2->3), Pant replaced by Jadeja, Starc wickets stays 1!
        make_reading(32.0, 115, 3, 12.5, [("KOHLI", 50, 34, 5, 1), ("JADEJA", 0, 0, 0, 0)], ("STARC", 3.5, 29, 1, 0)),
        # Later reading past reconciliation window
        make_reading(38.0, 115, 3, 13.0, [("KOHLI", 50, 34, 5, 1), ("JADEJA", 0, 1, 0, 0)], ("STARC", 4.0, 29, 1, 0)),
    ]

    detector = ScoreboardEventDetector(config=EventDetectionConfig(reconciliation_window_sec=3.5))
    events = detector.detect_events(readings)

    types = [(e.event_type, e.primary_player_name, e.category) for e in events]
    assert (EventType.FOUR, "KOHLI", HighlightCategory.BATTER) in types
    assert (EventType.SIX, "GILL", HighlightCategory.BATTER) in types
    assert (EventType.WICKET, "STARC", HighlightCategory.BOWLER) in types
    assert (EventType.EXTRAS, "STARC", HighlightCategory.BOWLER) in types
    assert (EventType.RUN_OUT, "PANT", HighlightCategory.BATTER) in types
    # Confirm run-out did NOT create a second bowler wicket for STARC
    bowler_wickets = [e for e in events if e.event_type == EventType.WICKET and e.primary_player_name == "STARC"]
    assert len(bowler_wickets) == 1


def test_overthrows_not_misclassified_as_boundary_when_4s_unchanged() -> None:
    readings = [
        make_reading(0.0, 50, 0, 5.0, [("KOHLI", 20, 15, 2, 0)], ("CUMMINS", 1.0, 8, 0, 0)),
        # +4 runs scored via running/overthrows, 4s column stays 2!
        make_reading(6.0, 54, 0, 5.1, [("KOHLI", 24, 16, 2, 0)], ("CUMMINS", 1.1, 12, 0, 0)),
    ]
    events = ScoreboardEventDetector().detect_events(readings)
    assert len(events) == 1
    assert events[0].event_type == EventType.RUNS
    assert events[0].is_boundary_confirmed is False
    assert events[0].needs_review is True


def test_maiden_over_detection() -> None:
    readings = [
        make_reading(0.0, 80, 2, 10.0, [("KOHLI", 30, 25)], ("BUMRAH", 2.0, 10, 1, 0)),
        make_reading(20.0, 80, 2, 11.0, [("KOHLI", 30, 31)], ("BUMRAH", 3.0, 10, 1, 1)),
    ]
    events = ScoreboardEventDetector().detect_events(readings)
    assert any(e.event_type == EventType.MAIDEN_OVER and e.primary_player_name == "BUMRAH" for e in events)


def test_parallel_segment_synchronizer_deduplicates_and_filters_glitches() -> None:
    r1 = make_reading(10.0, 100, 1, 12.0)
    r2_dup = make_reading(10.1, 100, 1, 12.0, conf=0.98)
    r_glitch = make_reading(12.0, 999, 1, 12.0)  # single-frame OCR spike
    r3 = make_reading(14.0, 104, 1, 12.1)

    merged = MatchStateSynchronizer.merge_and_deduplicate([r3, r1, r_glitch, r2_dup])
    cleaned = MatchStateSynchronizer.filter_glitches(merged)
    assert [r.team_runs for r in cleaned] == [100, 104]


def test_detected_fours_and_sixes_sync_to_player_record_without_boundary_columns() -> None:
    readings = [
        make_reading(0.0, 100, 1, 10.0, [("A RANDHAWA", 20, 40)], ("MEHTA", 3.0, 15, 0)),
        make_reading(5.0, 104, 1, 10.1, [("A RANDHAWA", 24, 41)], ("MEHTA", 3.1, 19, 0)),
        make_reading(12.0, 110, 1, 10.2, [("A RANDHAWA", 30, 42)], ("MEHTA", 3.2, 25, 0)),
    ]
    detector = ScoreboardEventDetector()
    events = detector.detect_events(readings)
    assert [e.event_type for e in events] == [EventType.FOUR, EventType.SIX]
    players = {p.canonical_name: p for p in detector.registry.get_all()}
    assert players["A RANDHAWA"].latest_fours == 1
    assert players["A RANDHAWA"].latest_sixes == 1
