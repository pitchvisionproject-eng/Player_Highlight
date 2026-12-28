"""Tests for targeted player matching, every-ball tracking, labeling, dismissal early-stop, and combine."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from app.config import AppConfig, EventDetectionConfig
from app.events.detector import ScoreboardEventDetector, build_event_label, filter_events_for_target_player
from app.main import create_app
from app.models import EventType, HighlightCategory, ScoreboardReading
from app.scoreboard.parser import match_player_name, parse_dismissal_subtype
from app.video.probe import probe_video
from app.video.reader import TargetPlayerLiveTracker
from tests.conftest import FakeScriptedOCR, draw_scoreboard_card, make_reading, make_tokens_from_lines


def test_player_name_matching_and_disambiguation() -> None:
    assert match_player_name("Virat Kohli", "V KOHLI") >= 0.90
    assert match_player_name("Kohli", "V KOHLI") >= 0.85
    assert match_player_name("Jasprit Bumrah", "J BUMRAH") >= 0.90
    assert match_player_name("Rohit Sharma", "R SHARMA") >= 0.90
    # Must NOT cross-match conflicting explicit initials!
    assert match_player_name("Rohit Sharma", "I SHARMA") == 0.0
    assert match_player_name("R Sharma", "I Sharma") == 0.0


def test_dismissal_subtype_parsing() -> None:
    assert parse_dismissal_subtype("c Gill b Starc") == "caught"
    assert parse_dismissal_subtype("c & b Bumrah") == "caught"
    assert parse_dismissal_subtype("b Cummins") == "bowled"
    assert parse_dismissal_subtype("lbw b Ashwin") == "lbw"
    assert parse_dismissal_subtype("st Pant b Jadeja") == "stumped"
    assert parse_dismissal_subtype("run out (Maxwell)") == "run_out"
    assert parse_dismissal_subtype("hit wicket b Wood") == "hit_wicket"


def test_batter_journey_labels_retroactive_dismissal_and_stops_at_out() -> None:
    r_prev = make_reading(0.0, 20, 0, 2.0, [("ROHIT", 12, 8, 2, 0), ("GILL", 8, 4, 1, 0)], ("STARC", 1.0, 10, 0, 0))
    # Wicket 1: Rohit out, Kohli enters at 0(0)
    r_entry = make_reading(4.0, 20, 1, 2.1, [("KOHLI", 0, 0, 0, 0), ("GILL", 8, 4, 1, 0)], ("STARC", 1.1, 10, 1, 0))
    # Kohli hits 1 (single)
    r_1 = make_reading(8.0, 21, 1, 2.2, [("KOHLI", 1, 1, 0, 0), ("GILL", 8, 4, 1, 0)], ("STARC", 1.2, 11, 1, 0))
    # Wide ball while Kohli is on strike
    r_wd = make_reading(12.0, 22, 1, 2.2, [("KOHLI", 1, 1, 0, 0), ("GILL", 8, 4, 1, 0)], ("STARC", 1.2, 12, 1, 0))
    r_wd.batters[0].on_strike = True
    r_wd.raw_text = "IND 22/1 (2.2) WD KOHLI* 1(1)"
    # Kohli dot ball
    r_dot = make_reading(16.0, 22, 1, 2.3, [("KOHLI", 1, 2, 0, 0), ("GILL", 8, 4, 1, 0)], ("STARC", 1.3, 12, 1, 0))
    # Kohli jumps 48 -> 52 (FOUR + HALF-CENTURY)
    r_48 = make_reading(20.0, 80, 1, 8.0, [("KOHLI", 48, 30, 5, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 2.0, 20, 1, 0))
    r_52 = make_reading(24.0, 84, 1, 8.1, [("KOHLI", 52, 31, 6, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 2.1, 24, 1, 0))
    # Wicket falls on frame T BEFORE scoreboard swaps Kohli out (tests retroactive dismissal!)
    r_wkt = make_reading(28.0, 84, 2, 8.2, [("KOHLI", 52, 31, 6, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 2.2, 24, 2, 0))
    r_wkt.dismissal_text = "c Maxwell b Starc"
    # Replacement batter Pant appears on frame T+1 -> must retroactively attribute CAUGHT dismissal to KOHLI
    r_swap = make_reading(32.0, 84, 2, 8.2, [("PANT", 0, 0, 0, 0), ("GILL", 20, 15, 2, 0)], ("STARC", 2.2, 24, 2, 0))
    # Later match action AFTER Kohli is out -> must be EXCLUDED for Kohli!
    r_after = make_reading(36.0, 90, 2, 8.3, [("PANT", 6, 1, 0, 1), ("GILL", 20, 15, 2, 0)], ("STARC", 2.3, 30, 2, 0))

    det = ScoreboardEventDetector()
    events = det.detect_events([r_prev, r_entry, r_1, r_wd, r_dot, r_48, r_52, r_wkt, r_swap, r_after])
    kohli = next(p for p in det.registry.get_all() if p.canonical_name == "KOHLI")

    selected, dis = filter_events_for_target_player(events, kohli.player_id, HighlightCategory.BATTER)
    assert dis is not None
    assert dis.dismissal_type == "caught"
    labels = [e.label for e in selected]
    assert labels[0] == "OPENING / ENTRY"
    assert "SINGLE (1)" in labels
    assert "WIDE" in labels
    assert "DOT BALL (0)" in labels
    assert any("FOUR (4)" in l and "HALF-CENTURY (50)" in l for l in labels)
    assert labels[-1] == "OUT — CAUGHT"
    # Nothing after dismissal timestamp!
    assert all(e.scoreboard_change_ts <= dis.scoreboard_change_ts for e in selected)


def test_bowler_captures_every_ball_of_both_overs_and_skips_other_bowler() -> None:
    readings = [
        make_reading(0.0, 10, 0, 1.0, [("KOHLI", 6, 4)], ("BUMRAH", 0.0, 0, 0, 0)),
        # Ball 1.1: dot ball (even if batter card stays unchanged -> bowler fallback catches it!)
        make_reading(4.0, 10, 0, 1.1, [("KOHLI", 6, 4)], ("BUMRAH", 0.1, 0, 0, 0)),
        # Ball 1.2: wide (+1)
        make_reading(8.0, 11, 0, 1.1, [("KOHLI", 6, 4)], ("BUMRAH", 0.1, 1, 0, 0)),
        # Ball 1.2 legal: FOUR conceded
        make_reading(12.0, 15, 0, 1.2, [("KOHLI", 10, 5, 1, 0)], ("BUMRAH", 0.2, 5, 0, 0)),
        # Different bowler (STARC) bowls over 2 -> must NOT be in Bumrah's events!
        make_reading(16.0, 19, 0, 2.1, [("KOHLI", 14, 6, 2, 0)], ("STARC", 1.1, 4, 0, 0)),
        # Bumrah returns for over 3 -> wicket!
        make_reading(20.0, 19, 1, 3.1, [("GILL", 0, 0, 0, 0)], ("BUMRAH", 1.1, 5, 1, 0)),
    ]
    readings[2].raw_text = "IND 11/0 (1.1) WD BUMRAH 0.1-0-1-0"
    readings[5].dismissal_text = "b Bumrah"

    det = ScoreboardEventDetector()
    events = det.detect_events(readings)
    bumrah = next(p for p in det.registry.get_all() if p.canonical_name == "BUMRAH")
    selected, _ = filter_events_for_target_player(events, bumrah.player_id, HighlightCategory.BOWLER)

    assert all("STARC" not in e.primary_player_name for e in selected)
    types = [e.event_type for e in selected]
    assert EventType.BALL_FACED in types
    assert EventType.EXTRAS in types
    assert EventType.FOUR in types
    assert EventType.WICKET in types
    # Confirm Starc's four is excluded
    fours = [e for e in selected if e.event_type == EventType.FOUR]
    assert len(fours) == 1 and fours[0].secondary_player_name == "BUMRAH"


def test_live_tracker_early_stop_ignores_glitches_and_stops_on_confirmed_out() -> None:
    tracker = TargetPlayerLiveTracker(
        target_player_name="Virat Kohli",
        target_role=HighlightCategory.BATTER,
        confirm_window_sec=600.0,
    )

    assert tracker.feed(make_reading(0.0, 10, 0, 1.0, [("ROHIT", 6, 3), ("GILL", 4, 3)])) is False
    # Target enters
    assert tracker.feed(make_reading(4.0, 10, 1, 1.1, [("V KOHLI", 0, 0), ("GILL", 4, 3)])) is False
    assert tracker.entered_ts == 4.0

    # Single-batter milestone card (no wicket rise) -> must NOT stop
    assert tracker.feed(make_reading(8.0, 60, 1, 7.0, [("GILL", 50, 30)])) is False

    # Partner gets out -> Kohli still visible -> must NOT stop
    assert tracker.feed(make_reading(12.0, 60, 2, 7.1, [("V KOHLI", 20, 15), ("PANT", 0, 0)])) is False

    # Apparent dismissal at t=100s -> MUST keep scanning for full 10 min (600s)!
    r_out1 = make_reading(100.0, 60, 3, 7.2, [("JADEJA", 0, 0), ("PANT", 0, 0)])
    r_out1.dismissal_text = "c Head b Cummins"
    assert tracker.feed(r_out1) is False

    # 300s later (5 min < 10 min): Kohli reappears -> cancels false dismissal and keeps scanning!
    assert tracker.feed(make_reading(400.0, 75, 3, 9.0, [("V KOHLI", 28, 22), ("PANT", 8, 5)])) is False
    assert tracker.confirmed_dismissed is False

    # Real dismissal at t=500s: stays absent for FULL 10 minutes (600s -> t=1100s) -> STOPS at t=500s!
    r_real1 = make_reading(500.0, 80, 4, 10.0, [("JADEJA", 0, 0), ("PANT", 12, 8)])
    r_real1.dismissal_text = "c Head b Cummins"
    assert tracker.feed(r_real1) is False
    assert tracker.feed(make_reading(800.0, 90, 4, 12.0, [("JADEJA", 6, 4), ("PANT", 16, 12)])) is False
    assert tracker.feed(make_reading(1105.0, 98, 4, 14.0, [("JADEJA", 10, 8), ("PANT", 20, 16)])) is True
    assert tracker.stop_reason == "dismissed_caught"
    assert tracker.dismissal_type == "caught"
    assert tracker.dismissed_ts == 500.0


def test_single_batter_wicket_card_does_not_dismiss_partner_maheshram() -> None:
    r_before = make_reading(22400.0, 74, 2, 13.4, [("MAHESHRAM", 36, 27), ("CHARLIESCOTT", 4, 14)], ("POWLES", 3.4, 27, 0))
    # Single-batter WICKET card showing CHARLIESCOTT lbw b POWLES (MAHESHRAM absent on this graphic!)
    r_card = make_reading(22425.0, 74, 3, 13.5, [("CHARLIESCOTT LBWBPOWLES", 4, 15)], ("POWLES", 3.5, 27, 1))
    r_card.dismissal_text = "lbw b POWLES"
    r_card.raw_text = "415 | 74/3 | CHARLIESCOTT | lbwbPOWLES | POWLES 1-27 3.5 | 13.5 | WICKET"
    # MAHESHRAM returns 10s later with CHARLIESCOTT, then HUSSAIN replaces CHARLIESCOTT!
    r_back = make_reading(22435.0, 74, 3, 13.5, [("MAHESHRAM", 36, 27), ("CHARLIESCOTT", 4, 15)], ("POWLES", 3.5, 27, 1))
    r_new = make_reading(22480.0, 74, 3, 13.5, [("MAHESHRAM", 36, 27), ("HUSSAIN", 0, 0)], ("POWLES", 3.5, 27, 1))
    # MAHESHRAM goes on to score FOUR + HALF-CENTURY!
    r_50 = make_reading(22600.0, 100, 3, 16.0, [("MAHESHRAM", 50, 35), ("HUSSAIN", 4, 6)], ("POWLES", 4.5, 35, 1))

    det = ScoreboardEventDetector()
    events = det.detect_events([r_before, r_card, r_back, r_new, r_50])
    mrec = next(p for p in det.registry.get_all() if p.canonical_name == "MAHESHRAM")
    assert mrec.is_dismissed is False
    selected, dis = filter_events_for_target_player(events, mrec.player_id, HighlightCategory.BATTER)
    assert dis is None
    assert any(e.event_type == EventType.HALF_CENTURY for e in selected)
    # CHARLIESCOTT is the one dismissed (lbw), NOT MAHESHRAM!
    wkt = next(e for e in events if e.event_type == EventType.WICKET)
    assert wkt.secondary_player_name == "CHARLIESCOTT"
    assert wkt.dismissal_type == "lbw"


def test_player_not_declared_out_while_name_still_on_scoreboard_raw_text() -> None:
    from app.scoreboard.ocr_engine import OCRToken
    from app.scoreboard.parser import ScoreboardParser

    # Verify real 2-digit merged R B ("39" -> 3, 9) and 0->O ("M0UGHAL" -> "MOUGHAL")
    tokens = [
        OCRToken(text="37/2", confidence=0.95, x1=100, y1=16, x2=180, y2=50),
        OCRToken(text="8.2", confidence=0.94, x1=110, y1=56, x2=160, y2=80),
        OCRToken(text="MAHESHRAM", confidence=0.96, x1=260, y1=20, x2=420, y2=48),
        OCRToken(text="39", confidence=0.92, x1=430, y1=20, x2=470, y2=48),
        OCRToken(text="SEWARD", confidence=0.91, x1=520, y1=20, x2=640, y2=48),
        OCRToken(text="821", confidence=0.92, x1=650, y1=20, x2=700, y2=48),
        OCRToken(text="M0UGHAL 2-20 3.2", confidence=0.93, x1=760, y1=20, x2=980, y2=48),
    ]
    rd = ScoreboardParser().parse(tokens, timestamp_sec=21350.0)
    bmap = {b.name: b for b in rd.batters}
    assert "MAHESHRAM" in bmap and bmap["MAHESHRAM"].runs == 3 and bmap["MAHESHRAM"].balls == 9
    assert rd.bowler is not None and rd.bowler.name == "MOUGHAL"

    # Even if MAHESHRAM is NOT in reading.batters (OCR dropped his digits), his name IS in raw_text -> NEVER out!
    tracker = TargetPlayerLiveTracker(target_player_name="Maheshram", target_role=HighlightCategory.BATTER)
    assert tracker.feed(make_reading(10.0, 37, 1, 8.1, [("MAHESHRAM", 3, 9), ("SEWARD", 8, 20)])) is False
    for ts in (14.0, 18.0, 22.0, 30.0, 40.0):
        r_still = make_reading(ts, 37, 2, 8.2, [("SEWARD", 8, 21)])
        r_still.raw_text = "37/2 8.2 MAHESHRAM SEWARD 8 21 MOUGHAL 2-20"
        assert tracker.feed(r_still) is False
    assert tracker.confirmed_dismissed is False


def test_allrounder_bowling_in_innings1_does_not_trigger_batter_entry_or_stop() -> None:
    from app.scoreboard.parser import is_player_name_on_scoreboard

    # Innings 1: MAHESHRAM is BOWLING (MAHESHRAM0-00.1) while JOELOWE and MOUGHAL bat
    r_bowl = make_reading(15985.0, 113, 6, 43.1, [("JOELOWE", 3, 16), ("MOUGHAL", 15, 36)], ("MAHESHRAM", 0.1, 0, 0))
    r_bowl.raw_text = "113/6 316 JOELOWE MOUGHAL 1536 MAHESHRAM0-00.1 43.1"
    assert is_player_name_on_scoreboard("Maheshram", r_bowl, exclude_bowler=True) is False

    # Tracker in BATTER mode MUST ignore Innings 1 bowling entirely (even when a wicket falls after his over!)
    tracker = TargetPlayerLiveTracker(target_player_name="Maheshram", target_role=HighlightCategory.BATTER)
    assert tracker.feed(r_bowl) is False
    assert tracker.entered_ts is None
    for ts in (16050.0, 16080.0, 16110.0):
        r_after = make_reading(ts, 115, 7, 44.0, [("JOELOWE", 5, 19), ("CHAPMAN", 0, 0)], ("POWLES", 1.0, 2, 1))
        assert tracker.feed(r_after) is False
    assert tracker.confirmed_dismissed is False

    # Innings 2: MAHESHRAM walks out to BAT -> MUST enter cleanly now!
    r_bat = make_reading(20673.0, 25, 1, 5.1, [("MAHESHRAM", 0, 0), ("SEWARD", 8, 12)], ("MOUGHAL", 1.1, 5, 1))
    assert tracker.feed(r_bat) is False
    assert tracker.entered_ts == 20673.0

    # If MAHESHRAM's digits are missed next to MOUGHAL 2-20, MAHESHRAM MUST still stay alive!
    r_keep = make_reading(21350.0, 37, 2, 8.2, [("SEWARD", 8, 21)], ("MOUGHAL", 3.2, 20, 2))
    r_keep.raw_text = "37/2 8.2 MAHESHRAM SEWARD 8 21 MOUGHAL 2-20 3.2"
    assert is_player_name_on_scoreboard("Maheshram", r_keep, exclude_bowler=True) is True
    assert tracker.feed(r_keep) is False


def test_targeted_batter_api_early_stop_edit_and_one_click_combine(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("app.pipeline.orchestrator.JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr("app.api.routes.JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr("app.api.routes.UPLOAD_DIR", tmp_path / "uploads")

    video_path = tmp_path / "targeted_match.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 6
    dur = 36.0
    writer = cv2.VideoWriter(str(video_path), fourcc, float(fps), (1280, 720))

    phases = [
        (0.0, 6.0, (20, 30, 60), ["IND 20/0 (2.0)", "KOHLI* 0 (0) | GILL 12 (8)", "STARC 1.0-0-10-0"]),
        (6.0, 12.0, (20, 65, 80), ["IND 24/0 (2.1)", "KOHLI* 4 (1) | GILL 12 (8)", "STARC 1.1-0-14-0"]),
        (12.0, 18.0, (20, 95, 100), ["IND 24/1 (2.2)", "PANT* 0 (0) | GILL 12 (8)", "STARC 1.2-0-14-1", "c Head b Starc"]),
        (18.0, 24.0, (20, 125, 120), ["IND 24/1 (2.3)", "PANT* 0 (1) | GILL 12 (8)", "STARC 1.3-0-14-1"]),
        (24.0, 36.0, (20, 165, 140), ["IND 30/1 (2.4)", "PANT* 6 (2) | GILL 12 (8)", "STARC 1.4-0-20-1"]),
    ]

    for i in range(int(dur * fps)):
        t = i / fps
        frame = np.full((720, 1280, 3), (46, 108, 44), dtype=np.uint8)
        cv2.circle(frame, (150 + (i * 12) % 900, 300), 16, (255, 255, 255), -1)
        for s, e, col, lines in phases:
            if s <= t < e:
                draw_scoreboard_card(frame, "bottom", lines, bg_color=col)
                break
        writer.write(frame)
    writer.release()

    def fake_ocr(crop: np.ndarray):
        g = float(np.mean(crop[:, :, 1]))
        if g < 50:
            return make_tokens_from_lines(phases[0][3])
        if g < 80:
            return make_tokens_from_lines(phases[1][3])
        if g < 110:
            return make_tokens_from_lines(phases[2][3])
        if g < 145:
            return make_tokens_from_lines(phases[3][3])
        return make_tokens_from_lines(phases[4][3])

    cfg = AppConfig()
    cfg.sampling.base_sample_interval_sec = 2.0
    cfg.sampling.segment_duration_sec = 15.0
    cfg.events.pre_event_sec = 2.0
    cfg.events.post_event_sec = 1.5
    cfg.events.dismissal_confirm_window_sec = 10.0

    app = create_app(db_path=tmp_path / "targeted.db", ocr_engine=FakeScriptedOCR(fake_ocr), config=cfg)

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs/local",
            json={
                "file_path": str(video_path),
                "highlight_category": "batter",
                "target_role": "batter",
                "requested_player_name": "Virat Kohli",
                "stop_when_out": True,
                "burn_labels": True,
                "analyze_only": True,
                "pre_event_sec": 2.0,
                "post_event_sec": 1.5,
                "sample_interval_sec": 2.0,
                "segment_duration_sec": 15.0,
            },
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        analyzed = None
        for _ in range(240):
            r = client.get(f"/api/jobs/{job_id}")
            analyzed = r.json()
            if analyzed["stage"] in ("awaiting_review", "completed", "failed"):
                break
            time.sleep(0.2)

        assert analyzed is not None
        assert analyzed["stage"] == "awaiting_review", analyzed.get("error")
        assert analyzed["target_player_found"] is True
        assert analyzed["stop_reason"] == "dismissed_caught"
        assert analyzed["skipped_video_sec"] > 10.0

        labels = [e["label"] for e in analyzed["events"]]
        assert labels[0] == "OPENING / ENTRY"
        assert "FOUR (4)" in labels
        assert labels[-1] == "OUT — CAUGHT"
        # Pant's post-dismissal SIX must NOT be present!
        assert not any("SIX" in l for l in labels)

        # User edits Pre/Post timing on every clip and combines with ONE click!
        overrides = [
            {"event_id": e["event_id"], "pre_event_sec": 1.5, "post_event_sec": 1.0}
            for e in analyzed["events"]
        ]
        gen = client.post(
            f"/api/jobs/{job_id}/generate",
            json={
                "highlight_category": "batter",
                "selected_player_ids": [analyzed["target_player_id"]],
                "selected_event_ids": [e["event_id"] for e in analyzed["events"]],
                "event_overrides": overrides,
                "include_player_journey": True,
                "burn_labels": True,
            },
        )
        assert gen.status_code == 200

        final_job = None
        for _ in range(240):
            r = client.get(f"/api/jobs/{job_id}")
            final_job = r.json()
            if final_job["stage"] in ("completed", "failed"):
                break
            time.sleep(0.2)

        assert final_job is not None
        assert final_job["stage"] == "completed", final_job.get("error")
        assert len(final_job["highlights"]) == 2
        kinds = {r["reel_kind"] for r in final_job["highlights"]}
        assert kinds == {"all_events", "highlights_only"}
        hl_reel = next(r for r in final_job["highlights"] if r["reel_kind"] == "highlights_only")
        all_reel = next(r for r in final_job["highlights"] if r["reel_kind"] == "all_events")
        assert all_reel["clip_count"] >= hl_reel["clip_count"]
        assert final_job["clips"][0]["label"] == "OPENING / ENTRY"
        assert final_job["clips"][-1]["label"] == "OUT — CAUGHT"
        out_meta = probe_video(hl_reel["file_path"])
        assert out_meta.duration_sec >= 5.0
        assert probe_video(all_reel["file_path"]).duration_sec >= out_meta.duration_sec


def test_nvplay_scoreboard_real_layout_and_club_rejection() -> None:
    from app.scoreboard.ocr_engine import OCRToken
    from app.scoreboard.parser import ScoreboardParser

    tokens = [
        OCRToken(text="92/4", confidence=0.98, x1=120, y1=16, x2=220, y2=52),
        OCRToken(text="30", confidence=0.96, x1=145, y1=60, x2=190, y2=88),
        OCRToken(text="▸ G THURSTANCE", confidence=0.95, x1=260, y1=20, x2=460, y2=48),
        OCRToken(text="13 31", confidence=0.94, x1=472, y1=20, x2=540, y2=48),
        OCRToken(text="MOUGHAL", confidence=0.95, x1=552, y1=20, x2=670, y2=48),
        OCRToken(text="01", confidence=0.92, x1=680, y1=20, x2=720, y2=48),
        OCRToken(text="CHAPMAN 1-6 3", confidence=0.95, x1=732, y1=20, x2=940, y2=48),
        OCRToken(text="POTTERS BAR CC", confidence=0.91, x1=960, y1=20, x2=1100, y2=48),
        OCRToken(text="Run Rate 3.07", confidence=0.95, x1=260, y1=62, x2=440, y2=88),
        OCRToken(text="Overs Remaining 30", confidence=0.95, x1=480, y1=62, x2=720, y2=88),
    ]
    reading = ScoreboardParser().parse(tokens, timestamp_sec=100.0)
    assert reading.team_runs == 92
    assert reading.team_wickets == 4
    assert reading.overs == 30.0
    batter_map = {b.name: b for b in reading.batters}
    assert "G THURSTANCE" in batter_map
    assert batter_map["G THURSTANCE"].on_strike is True
    assert batter_map["G THURSTANCE"].runs == 13
    assert batter_map["G THURSTANCE"].balls == 31
    assert "MOUGHAL" in batter_map
    assert batter_map["MOUGHAL"].runs == 0
    assert batter_map["MOUGHAL"].balls == 1
    assert "POTTERS BAR CC" not in batter_map
    assert reading.bowler is not None
    assert reading.bowler.name == "CHAPMAN"
    assert reading.bowler.wickets == 1
    assert reading.bowler.runs_conceded == 6


def test_batter_and_bowler_spike_filter_prevents_poisoning_and_bogus_wide6() -> None:
    from app.events.state_tracker import MatchStateSynchronizer

    readings = [
        make_reading(0.0, 50, 2, 10.0, [("MAHESHRAM", 16, 12)], ("CHAPMAN", 2.0, 6, 1)),
        # Single-frame OCR spike: 16 -> 116 (impossible > team_runs=51!) and bowler 6 -> 63!
        make_reading(4.0, 51, 2, 10.1, [("MAHESHRAM", 116, 13)], ("CHAPMAN", 2.1, 63, 1)),
        # Real reading resumes at 17 -> MUST still detect +1 run instead of being frozen at 116!
        make_reading(8.0, 51, 2, 10.1, [("MAHESHRAM", 17, 13)], ("CHAPMAN", 2.1, 7, 1)),
        # Batter hits FOUR (17 -> 21)
        make_reading(12.0, 55, 2, 10.2, [("MAHESHRAM", 21, 14)], ("CHAPMAN", 2.2, 11, 1)),
        # Missing batter rows + team jump +6 -> MUST NOT invent bogus "WIDE (+6) Bowling Team"!
        make_reading(16.0, 61, 2, 10.3, [], None),
    ]

    cleaned = MatchStateSynchronizer.filter_glitches(readings)
    det = ScoreboardEventDetector()
    events = det.detect_events(cleaned)
    mrec = next(p for p in det.registry.get_all() if p.canonical_name == "MAHESHRAM")
    crec = next(p for p in det.registry.get_all() if p.canonical_name == "CHAPMAN")
    assert mrec.latest_runs == 21
    assert crec.latest_runs_conceded == 11

    ev_types = [e.event_type for e in events]
    assert EventType.RUNS in ev_types
    assert EventType.FOUR in ev_types
    assert not any(e.event_type == EventType.EXTRAS and e.runs_delta >= 6 for e in events)


def test_dual_reel_all_events_vs_highlights_only(tmp_path: Path) -> None:
    from app.events.detector import is_broadcast_highlight_event
    from app.models import CricketEvent, ExtractedClip
    from app.video.stitcher import HighlightStitcher

    # Reuse synthetic video creation to build tiny real clips
    vid = tmp_path / "dual.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    w = cv2.VideoWriter(str(vid), fourcc, 6.0, (320, 180))
    for _ in range(24):
        w.write(np.full((180, 320, 3), (40, 100, 40), dtype=np.uint8))
    w.release()

    events = [
        CricketEvent(
            event_id="e1", event_type=EventType.PLAYER_ENTRY, category=HighlightCategory.BATTER,
            primary_player_id="p1", primary_player_name="KOHLI",
            scoreboard_change_ts=0.5, delivery_start_ts=0.0, delivery_end_ts=1.0, label="OPENING / ENTRY",
        ),
        CricketEvent(
            event_id="e2", event_type=EventType.RUNS, category=HighlightCategory.BATTER,
            primary_player_id="p1", primary_player_name="KOHLI",
            scoreboard_change_ts=1.5, delivery_start_ts=1.0, delivery_end_ts=2.0, runs_delta=1, label="SINGLE (1)",
        ),
        CricketEvent(
            event_id="e3", event_type=EventType.FOUR, category=HighlightCategory.BATTER,
            primary_player_id="p1", primary_player_name="KOHLI",
            scoreboard_change_ts=2.5, delivery_start_ts=2.0, delivery_end_ts=3.0, runs_delta=4, label="FOUR (4)",
        ),
        CricketEvent(
            event_id="e4", event_type=EventType.RUN_OUT, category=HighlightCategory.BATTER,
            primary_player_id="p1", primary_player_name="KOHLI",
            scoreboard_change_ts=3.5, delivery_start_ts=3.0, delivery_end_ts=4.0, label="OUT — RUN OUT",
        ),
    ]
    assert is_broadcast_highlight_event(events[0], HighlightCategory.BATTER) is True
    assert is_broadcast_highlight_event(events[1], HighlightCategory.BATTER) is False
    assert is_broadcast_highlight_event(events[2], HighlightCategory.BATTER) is True
    assert is_broadcast_highlight_event(events[3], HighlightCategory.BATTER) is True

    clips = [
        ExtractedClip(
            clip_id=f"c{i}", event_id=ev.event_id, player_id="p1", player_name="KOHLI",
            role=HighlightCategory.BATTER, event_type=ev.event_type, label=ev.label,
            start_ts=ev.delivery_start_ts, end_ts=ev.delivery_end_ts, duration_sec=1.0,
            file_path=str(vid), journey_order=0 if i == 0 else (2 if i == 3 else 1),
        )
        for i, ev in enumerate(events)
    ]
    reels = HighlightStitcher().stitch_all(
        clips=clips, output_dir=tmp_path / "out", has_audio=False, generate_both_reels=True, events=events,
    )
    by_kind = {r.reel_kind: r for r in reels}
    assert set(by_kind.keys()) == {"all_events", "highlights_only"}
    assert by_kind["all_events"].clip_count == 4
    assert by_kind["highlights_only"].clip_count == 3
    assert Path(by_kind["all_events"].file_path).exists()
    assert Path(by_kind["highlights_only"].file_path).exists()


def test_coarse_window_merging() -> None:
    from app.video.reader import _merge_time_windows

    merged = _merge_time_windows([(100.0, 180.0), (190.0, 260.0), (600.0, 680.0)])
    assert merged == [(100.0, 260.0), (600.0, 680.0)]
