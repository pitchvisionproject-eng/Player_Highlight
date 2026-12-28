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


def test_all_events_per_over_dots_wides_milestones_and_entry() -> None:
    readings = [
        # Start of over 15 (14.0): Kohli on 46, Gill on 20
        make_reading(0.0, 140, 1, 14.0, [("KOHLI", 46, 30, 5, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 3.0, 20, 0, 0)),
        # Dot ball (14.1 -> over 15)
        make_reading(4.0, 140, 1, 14.1, [("KOHLI", 46, 31, 5, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 3.1, 20, 0, 0)),
        # Wide: team +1, bowler runs +1, legal balls unchanged (still 14.1 / 3.1)
        make_reading(8.0, 141, 1, 14.1, [("KOHLI", 46, 31, 5, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 3.1, 21, 0, 0)),
        # +4 by Kohli -> reaches 50 (Half-Century) at 14.2
        make_reading(12.0, 145, 1, 14.2, [("KOHLI", 50, 32, 6, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 3.2, 25, 0, 0)),
        # Gill gets out & Pant enters 0(0) at 14.3
        make_reading(16.0, 145, 2, 14.3, [("KOHLI", 50, 32, 6, 1), ("PANT", 0, 0, 0, 0)], ("STARC", 3.3, 25, 1, 0)),
        # Kohli scores 99 -> jumps to 105 (Century!) in over 20
        make_reading(20.0, 194, 2, 19.4, [("KOHLI", 99, 60, 10, 3), ("PANT", 0, 1, 0, 0)], ("STARC", 3.4, 30, 1, 0)),
        make_reading(24.0, 200, 2, 19.5, [("KOHLI", 105, 61, 10, 4), ("PANT", 0, 1, 0, 0)], ("STARC", 3.5, 36, 1, 0)),
    ]

    events = ScoreboardEventDetector().detect_events(readings)
    dots = [e for e in events if e.event_type == EventType.BALL_FACED]
    assert len(dots) == 2
    assert dots[0].primary_player_name == "KOHLI" and dots[0].over_number == 15
    assert dots[1].primary_player_name == "PANT" and dots[1].over_number == 20

    by_type = {e.event_type: e for e in events}
    assert EventType.EXTRAS in by_type
    assert by_type[EventType.EXTRAS].event_subtype == "wide"
    assert by_type[EventType.HALF_CENTURY].primary_player_name == "KOHLI"
    assert by_type[EventType.HALF_CENTURY].over_number == 15
    assert by_type[EventType.PLAYER_ENTRY].primary_player_name == "PANT"
    assert EventType.CENTURY in by_type
    assert by_type[EventType.CENTURY].over_number == 20


def test_lagged_team_score_and_wicket_dip_do_not_emit_false_extras_or_runout() -> None:
    readings = [
        make_reading(0.0, 89, 4, 17.2, [("MAHESHRAM", 51, 42), ("COX", 0, 4)], ("POWLES", 5.2, 36, 1, 0)),
        # Team score jumps +6 before batter card updates on milestone banner; NO bowler runs yet
        make_reading(5.0, 95, 4, 17.3, [("MAHESHRAM", 51, 42)], None),
        # Batter catches up +6 (team score stays 95) -> must cancel pending extras and emit SIX cleanly!
        make_reading(10.0, 95, 4, 17.3, [("MAHESHRAM", 57, 43), ("COX", 0, 4)], ("POWLES", 5.3, 42, 1, 0)),
        # Transient OCR dip in team wickets (4 -> 2 -> 4)
        make_reading(15.0, 95, 2, 17.4, [("MAHESHRAM", 57, 44), ("COX", 0, 4)], ("POWLES", 5.4, 42, 1, 0)),
        make_reading(20.0, 96, 4, 17.5, [("MAHESHRAM", 58, 45), ("COX", 0, 4)], ("POWLES", 5.5, 43, 1, 0)),
    ]
    cleaned = MatchStateSynchronizer.filter_glitches(readings)
    events = ScoreboardEventDetector().detect_events(cleaned)
    ev_types = [e.event_type for e in events]
    assert EventType.SIX in ev_types
    assert EventType.EXTRAS not in ev_types
    assert EventType.RUN_OUT not in ev_types
