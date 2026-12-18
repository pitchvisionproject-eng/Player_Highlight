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
