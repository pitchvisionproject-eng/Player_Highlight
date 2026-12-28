"""Tests for layout-agnostic scoreboard parsing and disambiguated player registry."""

from app.models import BatterStats
from app.scoreboard.parser import PlayerRegistry, ScoreboardParser
from tests.conftest import make_tokens_from_lines


def test_parse_horizontal_ticker_layout() -> None:
    parser = ScoreboardParser()
    tokens = make_tokens_from_lines(
        [
            "IND 142/3 (16.4) | KOHLI* 45 (32) | GILL 28 (19) | STARC 3.4-0-18-1",
        ]
    )
    reading = parser.parse(tokens, timestamp_sec=12.5)
    assert reading.team_name == "IND"
    assert reading.team_runs == 142
    assert reading.team_wickets == 3
    assert reading.overs == 16.4
    assert len(reading.batters) == 2
    assert reading.batters[0].name == "KOHLI"
    assert reading.batters[0].runs == 45
    assert reading.batters[0].balls == 32
    assert reading.batters[0].on_strike is True
    assert reading.batters[1].name == "GILL"
    assert reading.batters[1].runs == 28
    assert reading.bowler is not None
    assert reading.bowler.name == "STARC"
    assert reading.bowler.overs == 3.4
    assert reading.bowler.runs_conceded == 18
    assert reading.bowler.wickets == 1


def test_parse_vertical_card_with_boundaries() -> None:
    parser = ScoreboardParser()
    tokens = make_tokens_from_lines(
        [
            "AUS 188-5  OV 18.2",
            "HEAD* 74 (41) 4s:8 6s:3",
            "MAXWELL 19 (11) 4s:2 6s:1",
            "BUMRAH 3.2 0 22 2",
        ]
    )
    reading = parser.parse(tokens, timestamp_sec=44.0)
    assert reading.team_name == "AUS"
    assert reading.team_runs == 188
    assert reading.team_wickets == 5
    assert reading.overs == 18.2
    assert reading.batters[0].fours == 8
    assert reading.batters[0].sixes == 3
    assert reading.bowler is not None
    assert reading.bowler.name == "BUMRAH"
    assert reading.bowler.wickets == 2
    assert reading.bowler.runs_conceded == 22


def test_parse_nvplay_two_batter_columns_and_merged_bowler() -> None:
    parser = ScoreboardParser()
    from app.scoreboard.ocr_engine import OCRToken
    row_tokens = [
        OCRToken("97/7", 1.0, 147, 67, 237, 111),
        OCRToken("Y MALHOTRA", 0.99, 296, 68, 426, 94),
        OCRToken("3 14", 0.60, 454, 70, 492, 94),
        OCRToken("A RANDHAWA", 0.85, 598, 67, 735, 94),
        OCRToken("1229", 0.61, 754, 70, 802, 94),
        OCRToken("WALALLAWIT 1-13 85", 0.71, 904, 70, 1110, 94),
        OCRToken("28.5", 0.71, 154, 114, 198, 138),
        OCRToken("PP2", 0.98, 222, 114, 264, 138),
        OCRToken("Run Rate", 1.0, 296, 110, 388, 134),
        OCRToken("3.36", 1.0, 398, 110, 446, 134),
    ]
    reading = parser.parse(row_tokens, timestamp_sec=795.0)
    assert reading.team_runs == 97
    assert reading.team_wickets == 7
    assert reading.overs == 28.5
    assert [(b.name, b.runs, b.balls) for b in reading.batters] == [
        ("Y MALHOTRA", 3, 14),
        ("A RANDHAWA", 12, 29),
    ]
    assert reading.bowler is not None
    assert reading.bowler.name == "WALALLAWIT"
    assert reading.bowler.wickets == 1
    assert reading.bowler.runs_conceded == 13


def test_player_registry_keeps_similar_initials_distinct() -> None:
    reg = PlayerRegistry()
    r1 = reg.register_or_update_batter(BatterStats(name="R SHARMA", runs=30, balls=20, confidence=0.9), 1.0)
    r2 = reg.register_or_update_batter(BatterStats(name="I SHARMA", runs=5, balls=7, confidence=0.9), 2.0)
    assert r1.player_id != r2.player_id
    assert len(reg.get_all()) == 2

    # Unambiguous single surname match merges OCR minor variant
    r3 = reg.register_or_update_batter(BatterStats(name="V KOHLI", runs=10, balls=8, confidence=0.9), 3.0)
    r4 = reg.register_or_update_batter(BatterStats(name="KOHLI", runs=14, balls=9, confidence=0.9), 5.0)
    assert r3.player_id == r4.player_id


def test_bowler_merged_overs_and_canonical_name_promotion() -> None:
    parser = ScoreboardParser()
    tokens = make_tokens_from_lines(["IND 90/6 (25.1)", "CHAPMAN 1-32.1"])
    reading = parser.parse(tokens, timestamp_sec=205.0)
    assert reading.bowler is not None
    assert reading.bowler.name == "CHAPMAN"
    assert reading.bowler.wickets == 1
    assert reading.bowler.runs_conceded == 3
    assert reading.bowler.overs == 2.1

    from app.models import BowlerStats
    reg = PlayerRegistry()
    b1 = reg.register_or_update_bowler(BowlerStats(name="HAPMAN", overs=2.0, runs_conceded=3, wickets=1, confidence=0.8), 10.0)
    b2 = reg.register_or_update_bowler(BowlerStats(name="CHAPMAN", overs=2.1, runs_conceded=3, wickets=1, confidence=0.9), 20.0)
    reg.register_or_update_batter(BatterStats(name="XY", runs=0, balls=0, confidence=0.5), 25.0)
    assert b1.player_id == b2.player_id
    assert b2.canonical_name == "CHAPMAN"
    # 1-frame phantom 2-char zero-stat reading is pruned
    assert [p.canonical_name for p in reg.get_all()] == ["CHAPMAN"]


def test_parse_stacked_player_cards_and_ignore_partnership() -> None:
    from app.scoreboard.ocr_engine import OCRToken

    parser = ScoreboardParser()
    tokens = [
        OCRToken("KL RAHUL", 0.96, 120, 380, 260, 405),
        OCRToken("N. REDDY", 0.95, 420, 380, 560, 405),
        OCRToken("A FERNANDO", 0.94, 720, 380, 860, 405),
        OCRToken("27 (22)", 0.94, 150, 420, 240, 450),
        OCRToken("13 (13)", 0.94, 450, 420, 540, 450),
        OCRToken("1-65 (8.4)", 0.93, 735, 420, 845, 450),
        OCRToken("4s:1 6s:1 SR:122.73", 0.90, 60, 460, 270, 480),
        OCRToken("4s:0 6s:0 SR:100.00", 0.90, 360, 460, 570, 480),
        OCRToken("Econ:7.50", 0.90, 710, 460, 830, 480),
        OCRToken("'SHIP 27(23)", 0.90, 60, 120, 190, 145),
    ]
    reading = parser.parse(tokens, timestamp_sec=10.0)
    assert [(b.name, b.runs, b.balls, b.fours, b.sixes) for b in reading.batters] == [
        ("KL RAHUL", 27, 22, 1, 1),
        ("N. REDDY", 13, 13, 0, 0),
    ]
    assert reading.bowler is not None
    assert reading.bowler.name == "A FERNANDO"
    assert reading.bowler.wickets == 1
    assert reading.bowler.runs_conceded == 65
    assert reading.bowler.overs == 8.4


def test_incremental_ocr_session_reuses_unchanged_boxes_and_falls_back() -> None:
    import numpy as np
    from app.scoreboard.ocr_engine import IncrementalOCRSession, OCRToken

    class StubIncrementalEngine:
        def __init__(self) -> None:
            self.full_calls = 0
            self.box_calls = 0

        def read_tokens(self, crop_bgr):
            self.full_calls += 1
            return [
                OCRToken("KOHLI", 0.95, 10, 10, 80, 35),
                OCRToken("45 (32)", 0.95, 100, 10, 180, 35),
            ]

        def recognize_boxes(self, crop_bgr, boxes):
            self.box_calls += 1
            return [OCRToken("49 (33)", 0.92, bx1, by1, bx2, by2) for (bx1, by1, bx2, by2) in boxes]

    eng = StubIncrementalEngine()
    sess = IncrementalOCRSession(eng)
    crop1 = np.zeros((50, 220, 3), dtype=np.uint8)
    t1 = sess.read(crop1)
    assert eng.full_calls == 1
    assert len(t1) == 2

    # Mutate only the right-side score box
    crop2 = crop1.copy()
    crop2[10:35, 100:180] = 255
    t2 = sess.read(crop2)
    assert eng.full_calls == 1
    assert eng.box_calls == 1
    assert [t.text for t in t2] == ["KOHLI", "49 (33)"]


def test_nvplay_milestone_not_out_trailing_dot_and_dotless_bowler_overs() -> None:
    from app.scoreboard.parser import BatterStats, PlayerRegistry, ScoreboardParser
    from app.scoreboard.ocr_engine import OCRToken

    parser = ScoreboardParser()
    # 1. Milestone banner "MAHESHRAM not out 51 42" + "4s 9 6s 0"
    tokens_banner = [
        OCRToken("95/4", 0.97, 148, 15, 210, 45),
        OCRToken("MAHESHRAM", 0.95, 297, 19, 430, 45),
        OCRToken("not out", 0.90, 435, 28, 490, 45),
        OCRToken("51 42", 0.94, 491, 19, 560, 45),
        OCRToken("17.3", 0.97, 155, 63, 210, 88),
        OCRToken("4s 9", 0.98, 716, 59, 770, 88),
        OCRToken("6s 0", 0.66, 884, 59, 930, 88),
    ]
    rd_banner = parser.parse(tokens_banner, 23205.0)
    assert len(rd_banner.batters) == 1
    assert rd_banner.batters[0].name == "MAHESHRAM"
    assert rd_banner.batters[0].fours == 9
    assert rd_banner.batters[0].sixes == 0

    # 2. Trailing dot on merged runs+balls ("7155.") + dotless bowler ("POWLES 1-3652")
    tokens_dot = [
        OCRToken("121/5", 0.90, 147, 14, 215, 44),
        OCRToken("MAHESHRAM", 0.98, 295, 17, 430, 44),
        OCRToken("7155.", 0.80, 446, 19, 510, 44),
        OCRToken("POWLES 1-3652", 0.99, 903, 14, 1080, 44),
        OCRToken("23.5", 0.99, 154, 63, 210, 88),
    ]
    rd_dot = parser.parse(tokens_dot, 24292.0)
    assert rd_dot.batters[0].name == "MAHESHRAM"
    assert rd_dot.batters[0].runs == 71
    assert rd_dot.batters[0].balls == 55
    assert rd_dot.bowler is not None
    assert rd_dot.bowler.name == "POWLES"
    assert rd_dot.bowler.wickets == 1
    assert rd_dot.bowler.runs_conceded == 36
    assert rd_dot.bowler.overs == 5.2

    # 3. Clipped first-name OCR ("JOE LOWE" vs "OE LOWE" / "DE LOWE") merges, impossible >10 wickets rejected
    reg = PlayerRegistry()
    p1 = reg.register_or_update_batter(BatterStats(name="JOE LOWE", runs=11, balls=32), 100.0)
    p2 = reg.register_or_update_batter(BatterStats(name="OE LOWE", runs=11, balls=32), 110.0)
    assert p1.player_id == p2.player_id
    assert parser.parse([OCRToken("CHAPMAN 22-40 3.4", 0.9, 10, 10, 200, 35)], 120.0).bowler is None
