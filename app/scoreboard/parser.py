"""Layout-agnostic cricket scoreboard parser and disambiguated player registry."""

from __future__ import annotations

import re
import uuid
from difflib import SequenceMatcher
from typing import Optional, Sequence

from app.models import (
    BatterStats,
    BoundingBox,
    BowlerStats,
    PlayerRecord,
    PlayerRole,
    ScoreboardReading,
)
from app.scoreboard.ocr_engine import OCRToken

_TEAM_SCORE_RE = re.compile(
    r"(?:\b([A-Z]{2,5})\s+)?(\d{1,3})\s*[/\-]\s*(\d{1,2})\b"
)
_OVERS_EXPLICIT_RE = re.compile(
    r"(?:OV(?:ERS?)?|O)\s*[:.]?\s*(\d{1,2})(?:\.([0-5]))?\b|\((\d{1,2})\.([0-5])\s*(?:OV)?\)|\((\d{1,2})\s+OV\)",
    re.I,
)
_OVERS_DECIMAL_RE = re.compile(r"\b(\d{1,2})\.([0-5])\b")
_BOWLER_FIGURES_RE = re.compile(
    r"\b(\d{1,2}(?:\.[0-5])?)\s*-\s*(\d{1,2})\s*-\s*(\d{1,3})\s*-\s*(\d{1,2})\b"
)
_BOWLER_WICKETS_RUNS_RE = re.compile(
    r"(?<![0-9])(\d{1,2})\s*-\s*(\d{1,4})(?:\s+(\d{1,2}(?:\.[0-5])?))?\b"
)
_RUNS_BALLS_PAREN_RE = re.compile(
    r"(?:^|\s)[*>^\"'+▸►▶‣•]?\s*([A-Za-z0][A-Za-z0-9.\s']{1,24}?)(?:\s*([*>^\"'+▸►▶‣•])\s*|\s+|(?=\d))(\d{1,3})\s*\(\s*(\d{1,3})\s*\)[.,;:]*"
)
_RUNS_BALLS_COL_RE = re.compile(
    r"^([*>^\"'+▸►▶‣•]?)\s*([A-Za-z0][A-Za-z0-9.\s']{1,24}?)\s*([*>^\"'+▸►▶‣•]?)\s+(\d{1,3})\s+(\d{1,3})(?:\s+(\d{1,2}))?(?:\s+(\d{1,2}))?[.,;:]*$"
)
_MERGED_4DIGIT_COL_RE = re.compile(
    r"^([*>^\"'+▸►▶‣•]?)\s*([A-Za-z0][A-Za-z0-9.\s']{1,24}?)\s*([*>^\"'+▸►▶‣•]?)\s+(\d{2,5})[.,;:]*$"
)
_FOUR_SIX_KV_RE = re.compile(r"(4s|6s|FOURS|SIXES)\s*[:=]?\s*(\d{1,2})", re.I)
_WICKET_WORD_RE = re.compile(r"(\d{1,2})\s*W(?:KT)?S?\b", re.I)
_DISMISSAL_LINE_RE = re.compile(
    r"\b(?:c\s*&\s*b\s*[A-Z]|c\s*and\s*b\s*[A-Z]|c\s+[A-Z][A-Za-z.\s'-]{1,20}\s+b\s+[A-Z]|c[A-Z]{3,}b[A-Z]{3,}|lbw\s*b\s*[A-Z]|st\s+[A-Z][A-Za-z.\s'-]{1,20}\s+b\s+[A-Z]|run\s*out|hit\s*wicket|caught|bowled|stumped|\bwicket\b|\bb\s+[A-Z][A-Za-z]{2,})",
    re.I,
)


def parse_dismissal_subtype(text: Optional[str]) -> Optional[str]:
    """Classify dismissal kind from scoreboard dismissal text (handles glued OCR like lbwbPOWLES / candbMOUGHAL)."""
    if not text:
        return None
    low = text.lower()
    if "run out" in low or "runout" in low:
        return "run_out"
    if "hit wicket" in low or "hit wkt" in low:
        return "hit_wicket"
    if (
        "c & b" in low
        or "c&b" in low
        or "candb" in low
        or "c and b" in low
        or "caught" in low
        or re.search(r"\bc\s*[a-z][a-z.\s'-]{1,20}\s*b\s*[a-z]{2,}", low)
    ):
        return "caught"
    if "stumped" in low or re.search(r"\bst\s*[a-z][a-z.\s'-]{1,20}\s*b\s*[a-z]{2,}", low):
        return "stumped"
    if "lbw" in low:
        return "lbw"
    if "bowled" in low or re.search(r"\bb\s+[a-z]{2,}", low):
        return "bowled"
    return None


def is_player_name_on_scoreboard(
    player_name: str,
    reading: ScoreboardReading,
    aliases: Sequence[str] = (),
    threshold: float = 0.84,
    exclude_bowler: bool = True,
) -> bool:
    """Return True if player_name appears as a batter on the scoreboard (parsed batters OR non-bowler raw OCR text).

    - Always ignores bowler figure tokens (e.g. 'MAHESHRAM0-00.1') when exclude_bowler=True
      so all-rounders bowling in Innings 1 are NEVER mistaken for batting!
    - Still catches batters whose runs/balls briefly failed to parse (e.g. 'MAHESHRAM' sitting
      in the batting area of raw_text) so they are NOT falsely declared OUT.
    """
    if not player_name or not reading.scoreboard_visible:
        return False
    for b in reading.batters:
        if match_player_name(player_name, b.name, aliases) >= threshold:
            return True
    if exclude_bowler and reading.bowler is not None:
        if match_player_name(player_name, reading.bowler.name, aliases) >= threshold:
            return False
    raw = reading.raw_text or ""
    if not raw.strip():
        return False
    # Strip bowler-figure tokens like "MAHESHRAM0-00.1" / "MAHESHRAM 0-1 0.2" / "STARC 3.1-0-18-1"
    # (match only the single bowler token adjacent to the figures so neighboring batter names are preserved!)
    if exclude_bowler:
        raw = re.sub(
            r"\b[A-Za-z][A-Za-z0.']{2,20}\s*\d{1,2}(?:\.[0-5])?\s*-\s*\d{1,2}\s*-\s*\d{1,3}\s*-\s*\d{1,2}\b",
            " ",
            raw,
        )
        raw = re.sub(
            r"\b[A-Za-z][A-Za-z0.']{2,20}\s*\d{1,2}\s*-\s*\d{1,4}(?:[.\s]\d{1,2})?",
            " ",
            raw,
        )
    # Check normalized words and adjacent word pairs in remaining OCR text (with 0->O fix)
    cleaned_raw = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "O", raw)
    words = [w for w in re.split(r"[^A-Za-z]+", cleaned_raw) if len(w) >= 3]
    for w in words:
        if match_player_name(player_name, w, aliases) >= threshold:
            return True
    for i in range(len(words) - 1):
        pair = f"{words[i]} {words[i + 1]}"
        if match_player_name(player_name, pair, aliases) >= threshold:
            return True
    return False


def match_player_name(query: str, canonical_name: str, aliases: Sequence[str] = ()) -> float:
    """Return match score [0.0, 1.0] between a user query / OCR name and a player record.

    Handles full names vs initial+surname (e.g. 'Virat Kohli' <-> 'V Kohli' <-> 'Kohli')
    while keeping different explicit first initials strictly distinct ('R Sharma' vs 'I Sharma').
    """
    norm_q = re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", (query or "").upper())).strip()
    if not norm_q:
        return 0.0

    candidates = [canonical_name, *aliases]
    best = 0.0
    parts_q = norm_q.split()
    init_q = parts_q[0][0] if len(parts_q) >= 2 else None
    sur_q = parts_q[-1]

    for cand in candidates:
        norm_c = re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", (cand or "").upper())).strip()
        if not norm_c:
            continue
        if norm_q == norm_c:
            return 1.0

        parts_c = norm_c.split()
        init_c = parts_c[0][0] if len(parts_c) >= 2 else None
        sur_c = parts_c[-1]

        # Reject conflicting explicit first initials when surname matches (R SHARMA vs I SHARMA)
        if (
            init_q
            and init_c
            and init_q != init_c
            and (len(parts_q[0]) == 1 or len(parts_c[0]) == 1)
        ):
            continue

        # Full name vs initial+surname (VIRAT KOHLI <-> V KOHLI)
        if (
            init_q
            and init_c
            and init_q == init_c
            and sur_q == sur_c
            and len(sur_q) >= 3
            and (len(parts_q[0]) == 1 or len(parts_c[0]) == 1)
        ):
            best = max(best, 0.95)
            continue

        # Full/initial name vs surname-only (KOHLI <-> V KOHLI / VIRAT KOHLI)
        if sur_q == sur_c and len(sur_q) >= 4 and (init_q is None or init_c is None):
            best = max(best, 0.88)
            continue

        # Slight OCR clip (CHAPMAN <-> HAPMAN)
        if (
            len(norm_q) >= 5
            and len(norm_c) >= 5
            and abs(len(norm_q) - len(norm_c)) <= 2
            and (norm_q in norm_c or norm_c in norm_q)
        ):
            best = max(best, 0.86)
            continue

        ratio = SequenceMatcher(None, norm_q, norm_c).ratio()
        if ratio >= 0.84 and len(norm_q) >= 4:
            best = max(best, ratio)

    return best

_STOPWORDS = {
    "OV", "OVERS", "OVER", "OVS", "REMAINING", "REM", "RUN", "RATE", "CRR", "RRR", "RR",
    "TARGET", "VS", "EXTRAS", "WD", "NB", "LB", "BYE", "BYES", "ND", "BAT", "BATTER",
    "BOWL", "BOWLER", "BOWLING", "BATTING", "TOTAL", "SCORE", "RUNS", "BALLS", "WICKET",
    "WICKETS", "LIVE", "MATCH", "TEST", "ODI", "T20", "IPL", "IND", "AUS", "ENG", "PAK",
    "NZ", "SA", "SL", "WI", "BAN", "AFG", "CSK", "MI", "RCB", "KKR", "DC",
    "PBKS", "SRH", "GT", "LSG", "NEED", "TO", "WIN", "FROM", "4S", "6S", "65",
    "PP1", "PP2", "PP3", "SR", "MINS", "MIN", "CC", "XI", "XL", "1ST", "IST",
    "PSHIP", "P'SHIP", "SHIP", "PARTNERSHIP", "FINAL", "ECON", "SPEED", "KM", "KMH",
    "NEXT", "LAST", "WIN", "SRI", "LANKA", "INDIA",
    "PRE", "TOSS", "NVPLAY", "PLAY", "RESUME", "PLAXIU", "FOUNDED", "ILLTS", "ELTRS", "TX",
    "CLUB", "CRICKET", "MOTUS", "TRUCK", "VAN", "FLITWICK", "POTTERS", "BAR", "EST",
    "CLUS", "CLUO", "CLUD", "CHUB", "CLHUB", "POWEREDBY",
    "ALL", "DLLERS", "WPLA", "UPB", "AEA",
}

_CLUB_BADGE_WORDS = ("CLUB", "CRICKET", "FLITWICK", "POTTERS", "FOUNDED")


def overs_to_balls(overs: Optional[float]) -> Optional[int]:
    if overs is None:
        return None
    whole = int(overs)
    rem = int(round((overs - whole) * 10))
    if rem > 5:
        rem = 5
    return whole * 6 + rem


def balls_to_overs(balls: int) -> float:
    return round((balls // 6) + (balls % 6) / 10.0, 1)


def _clean_player_name(raw: str) -> tuple[str, bool]:
    on_strike = any(ch in raw for ch in ("*", ">", "^", '"', "+", "▸", "►", "▶", "‣"))
    # Preserve apostrophes inside names (e.g. O'DONNELL), fix OCR 0 -> O inside words (e.g. M0UGHAL -> MOUGHAL)
    fixed = re.sub(r"\b0(?='[A-Za-z])", "O", raw)
    fixed = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "O", fixed)
    cleaned = re.sub(r"[*>^\"'+▸►▶‣•|:\[\]()]+", " ", fixed)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-'")
    # Remove leading role labels like "BAT:" or "BOWL:" and trailing status / glued dismissal clauses
    # e.g. "CHARLIESCOTT LBWBPOWLES" -> "CHARLIESCOTT", "HUSSAIN CANDBMOUGHAL" -> "HUSSAIN", "HERFT CJOELOWEBMOUGHAL" -> "HERFT"
    cleaned = re.sub(r"^(?:BATTER|BAT|BOWLER|BOWL)\s+", "", cleaned, flags=re.I).strip()
    cleaned = re.sub(
        r"\s+(?:LBW\s*B\s*[A-Z0-9]+|C\s*(?:&|AND)\s*B\s*[A-Z0-9]+|C[A-Z]{3,}B[A-Z]{3,}|RUN\s*OUT.*|ST\s+[A-Z]+\s+B\s+[A-Z]+|B\s+[A-Z]{2,}|WICKET|NOT\s+OUT|OUT|RETIRED(?:\s+(?:HURT|OUT))?|RET)\s*$",
        "",
        cleaned,
        flags=re.I,
    ).strip()
    return cleaned.upper(), on_strike


def _is_valid_player_name(name: str) -> bool:
    if not name or len(name) < 3:
        return False
    tokens = [t for t in name.split() if t]
    if not tokens:
        return False
    # Reject club/team banners like "POTTERS BAR CC" or "FLITWICK CRICKET CLUB" (and OCR variants like CLUS/ELITWICK/FOURDED)
    if any(t in {"CC", "CLUB", "CRICKET", "ACADEMY", "XI", "COUNTY", "REMAINING", "RATE", "MINS", "EXTRAS", "WICKET", "OVERS"} for t in tokens):
        return False
    for t in tokens:
        if len(t) >= 4:
            for bw in _CLUB_BADGE_WORDS:
                thresh = 0.75 if len(bw) <= 5 else 0.72
                if SequenceMatcher(None, t, bw).ratio() >= thresh:
                    return False
    if all(t in _STOPWORDS for t in tokens):
        return False
    if any(t in _STOPWORDS for t in tokens) and len(tokens) <= 2:
        if sum(1 for t in tokens if t in _STOPWORDS) == len(tokens):
            return False
    # Reject obvious OCR noise (3+ words usually means glued batter+bowler names)
    if len(tokens) >= 3 and len(name) > 18:
        return False
    alpha_count = sum(c.isalpha() for c in name)
    digit_count = sum(c.isdigit() for c in name)
    if digit_count > 0:
        return False
    return alpha_count >= 3


def _group_tokens_into_lines(tokens: Sequence[OCRToken]) -> list[list[OCRToken]]:
    """Cluster OCR tokens by vertical row so any scoreboard layout parses cleanly."""
    if not tokens:
        return []
    ordered = sorted(tokens, key=lambda t: (t.cy, t.x1))
    lines: list[list[OCRToken]] = []
    for tok in ordered:
        placed = False
        for line in lines:
            mean_cy = sum(t.cy for t in line) / len(line)
            mean_h = sum(t.height for t in line) / len(line)
            if abs(tok.cy - mean_cy) <= max(10.0, mean_h * 0.65):
                line.append(tok)
                placed = True
                break
        if not placed:
            lines.append([tok])

    for line in lines:
        line.sort(key=lambda t: t.x1)
    lines.sort(key=lambda ln: sum(t.cy for t in ln) / len(ln))
    return lines


def _is_alpha_name_token(text: str) -> bool:
    cleaned = re.sub(r"[*>^\"'+▸►▶‣•.\s']", "", text)
    return len(cleaned) >= 2 and cleaned.isalpha()


def _is_numeric_stats_token(text: str) -> bool:
    stripped = text.strip()
    if not stripped:
        return False
    return bool(re.match(r"^[\d(\[\-.\s)]+$", stripped)) and any(c.isdigit() for c in stripped)


def _split_line_segments(line_tokens: Sequence[OCRToken]) -> list[str]:
    """Split a horizontal row into logical segments while keeping NAME + numeric stats paired."""
    if not line_tokens:
        return []
    segments: list[list[str]] = [[]]
    avg_h = max(8.0, sum(t.height for t in line_tokens) / len(line_tokens))

    def push_token_parts(text: str) -> None:
        # EasyOCR sometimes reads '|' separator as '[' or ']' before a player name
        parts = re.split(r"\s*[|•;]\s*|\s+[\[\]]\s*(?=[A-Za-z])", text)
        for idx, part in enumerate(parts):
            cleaned = part.strip()
            if idx > 0:
                segments.append([])
            if cleaned:
                segments[-1].append(cleaned)

    push_token_parts(line_tokens[0].text)
    _NON_NAME_TAIL = {"OV", "OVS", "OVER", "OVERS", "W", "WKTS", "RUN", "RATE", "NOT", "OUT", "4S", "6S", "PP1", "PP2", "PP3", "REM", "REMAINING"}
    for prev, curr in zip(line_tokens, line_tokens[1:]):
        gap = curr.x1 - prev.x2
        prev_is_team_score = bool(re.fullmatch(r"(?:[A-Z]{2,5}\s+)?\d{1,3}\s*[/\-]\s*\d{1,2}", prev.text.strip()))
        curr_first_word = re.match(r"^[*>^\"'+▸►▶‣•]?\s*([A-Za-z][A-Za-z0]{1,})", curr.text.strip())
        curr_head_up = curr_first_word.group(1).upper() if curr_first_word else ""
        # Split cleanly between previous player's trailing numbers (e.g. "13 31", "01") and next player/bowler token (e.g. "MOUGHAL", "CHAPMAN 1-6 3")
        stats_then_new_name = (
            _is_numeric_stats_token(prev.text)
            and curr_first_word is not None
            and curr_head_up not in _NON_NAME_TAIL
            and len(curr_head_up) >= 3
        )
        curr_is_bowler_token = bool(
            re.match(r"^[A-Za-z][A-Za-z0.\s']{2,20}\s+\d{1,2}\s*-\s*\d{1,3}", curr.text.strip())
        )
        keep_name_and_stats_together = (
            _is_alpha_name_token(prev.text)
            and _is_numeric_stats_token(curr.text)
            and gap <= avg_h * 6.5
        )
        if prev_is_team_score or stats_then_new_name or curr_is_bowler_token or (not keep_name_and_stats_together and gap > avg_h * 2.2):
            segments.append([])
        push_token_parts(curr.text)

    return [" ".join(seg).strip() for seg in segments if seg]


def _extract_vertical_card_segments(lines: Sequence[Sequence[OCRToken]]) -> list[str]:
    """Pair horizontally-aligned stacked player cards (e.g. name row above stats row above 4s/6s row)."""
    if len(lines) < 2:
        return []
    card_segments: list[str] = []
    for row_idx in range(len(lines) - 1):
        name_row = lines[row_idx]
        stat_row = lines[row_idx + 1]
        # Only trigger when name_row contains pure-alpha player name tokens and stat_row has numeric tokens below them
        name_tokens = [t for t in name_row if _is_alpha_name_token(t.text)]
        stat_tokens = [t for t in stat_row if any(c.isdigit() for c in t.text)]
        if not name_tokens or not stat_tokens:
            continue
        extra_row = lines[row_idx + 2] if row_idx + 2 < len(lines) else []
        for nt in name_tokens:
            # Find closest stat token in the row below within reasonable horizontal column overlap/proximity
            col_pad = max(60.0, (nt.x2 - nt.x1) * 0.75)
            aligned_stats = [
                st
                for st in stat_tokens
                if not (st.x2 < nt.x1 - col_pad or st.x1 > nt.x2 + col_pad)
            ]
            if not aligned_stats:
                continue
            aligned_stats.sort(key=lambda t: abs(t.cx - nt.cx))
            parts = [nt.text, aligned_stats[0].text]
            for et in extra_row:
                if not (et.x2 < nt.x1 - col_pad or et.x1 > nt.x2 + col_pad):
                    parts.append(et.text)
            card_segments.append(" ".join(parts))
    return card_segments


class ScoreboardParser:
    """Layout-independent parser turning OCR tokens into ScoreboardReading."""

    def parse(
        self,
        tokens: Sequence[OCRToken],
        timestamp_sec: float,
        frame_index: int = 0,
        roi: Optional[BoundingBox] = None,
    ) -> ScoreboardReading:
        if not tokens:
            return ScoreboardReading(
                timestamp_sec=timestamp_sec,
                frame_index=frame_index,
                scoreboard_visible=False,
                roi=roi,
                raw_text="",
                confidence=0.0,
            )

        lines = _group_tokens_into_lines(tokens)
        line_strings = [" ".join(t.text for t in ln) for ln in lines]
        raw_text = "\n".join(line_strings)
        avg_conf = sum(t.confidence for t in tokens) / len(tokens)

        segments: list[str] = []
        for ln in lines:
            segments.extend(_split_line_segments(ln))
        # Also include vertically stacked player cards (name above runs/balls above 4s/6s)
        card_segs = _extract_vertical_card_segments(lines)
        for cs in card_segs:
            if cs not in segments:
                segments.append(cs)
        if not segments:
            segments = line_strings

        team_name: Optional[str] = None
        team_runs: Optional[int] = None
        team_wickets: Optional[int] = None
        overs: Optional[float] = None

        # 1. Extract team score & overs across all segments (ignoring "Overs Remaining" & bowler figures)
        for seg in segments + line_strings:
            if team_runs is None:
                m = _TEAM_SCORE_RE.search(seg)
                if m:
                    cand_team, r_str, w_str = m.group(1), m.group(2), m.group(3)
                    r_val, w_val = int(r_str), int(w_str)
                    if 0 <= w_val <= 10 and r_val <= 999:
                        # Avoid misreading bowler figures like 3-18 or 1-18 where wickets > 10 or team missing
                        if "/" in m.group(0) or cand_team or (w_val <= 10 and r_val >= w_val):
                            team_name = cand_team.upper() if cand_team else None
                            team_runs = r_val
                            team_wickets = w_val

            if overs is None and "REMAINING" not in seg.upper() and "RATE" not in seg.upper():
                mo = _OVERS_EXPLICIT_RE.search(seg)
                if mo and not _BOWLER_WICKETS_RUNS_RE.search(seg):
                    whole = mo.group(1) or mo.group(3) or mo.group(5)
                    dec = mo.group(2) or mo.group(4) or "0"
                    overs = float(f"{int(whole)}.{int(dec)}")

        if overs is None:
            for seg in segments:
                up = seg.upper()
                if (
                    _BOWLER_FIGURES_RE.search(seg)
                    or _BOWLER_WICKETS_RUNS_RE.search(seg)
                    or "REMAINING" in up
                    or "SR " in up
                ):
                    continue
                if "RATE" in up:
                    # e.g. "25.1 PP2 Run Rate 3.58" -> check leading overs before PP/Run Rate
                    m_lead = re.match(r"^\s*(\d{1,2}\.[0-5])\b", seg)
                    if m_lead:
                        overs = float(m_lead.group(1))
                        break
                    continue
                md = _OVERS_DECIMAL_RE.search(seg)
                if md and ("OV" in up or "(" in seg or re.fullmatch(r"\d{1,2}\.[0-5]", seg.strip())):
                    overs = float(f"{int(md.group(1))}.{int(md.group(2))}")
                    break

        # Capture whole-number overs printed directly underneath team score (e.g. "92/4" above "30")
        if overs is None and team_runs is not None:
            score_tok = next(
                (t for t in tokens if _TEAM_SCORE_RE.search(t.text) and "/" in t.text),
                None,
            )
            if score_tok is not None:
                for t in tokens:
                    txt_s = t.text.strip()
                    if re.fullmatch(r"\d{1,2}", txt_s) and t.cy > score_tok.cy and abs(t.cx - score_tok.cx) <= max(65.0, (score_tok.x2 - score_tok.x1) * 0.85):
                        ov_int = int(txt_s)
                        if 0 <= ov_int <= 90:
                            overs = float(ov_int)
                            break

        batters: list[BatterStats] = []
        bowler: Optional[BowlerStats] = None
        dismissal_texts: list[str] = []

        # Capture any dismissal cues across full lines (e.g. "c Gill b Starc", "run out (Maxwell)")
        for ln_str in line_strings:
            if _DISMISSAL_LINE_RE.search(ln_str):
                dismissal_texts.append(ln_str.strip())

        # 2. Parse bowler and batter segments
        for seg in segments:
            seg_clean = seg.strip()
            if not seg_clean:
                continue

            # Check explicit bowler figure pattern O-M-R-W (e.g. "STARC 3.1-0-18-1")
            m_fig = _BOWLER_FIGURES_RE.search(seg_clean)
            if m_fig and bowler is None:
                name_part = seg_clean[: m_fig.start()].strip()
                # If prefix has earlier stats/numbers (e.g. OCR missed a separator), take trailing name words
                if re.search(r"\d", name_part):
                    tail_alpha = re.search(r"([A-Za-z][A-Za-z.\s']{1,24})$", name_part)
                    if tail_alpha:
                        name_part = tail_alpha.group(1).strip()
                b_name, _ = _clean_player_name(name_part)
                if _is_valid_player_name(b_name):
                    b_wickets = int(m_fig.group(4))
                    b_runs = int(m_fig.group(3))
                    if b_wickets <= 10 and b_runs <= 250:
                        b_overs = float(m_fig.group(1))
                        bowler = BowlerStats(
                            name=b_name,
                            overs=b_overs,
                            overs_balls=overs_to_balls(b_overs),
                            maidens=int(m_fig.group(2)),
                            runs_conceded=b_runs,
                            wickets=b_wickets,
                            confidence=round(avg_conf, 3),
                        )
                    # Don't skip if segment also held batters before bowler stats
                    if not _RUNS_BALLS_PAREN_RE.search(seg_clean[: m_fig.start()]):
                        continue

            # Check explicit bowler keywords / W-R [O] or WKT patterns (e.g. "STARC 1-18 3.1" or "WALALLAWIT 1-11 8")
            has_bowler_cue = (
                "BOWL" in seg_clean.upper()
                or bool(_WICKET_WORD_RE.search(seg_clean))
                or bool(_BOWLER_WICKETS_RUNS_RE.search(seg_clean))
            )
            is_team_slash_score = bool(re.search(r"\b\d{1,3}\s*/\s*\d{1,2}\b", seg_clean))
            if has_bowler_cue and bowler is None and not is_team_slash_score:
                parsed_bowler = self._parse_bowler_segment(seg_clean, avg_conf)
                if parsed_bowler is not None:
                    bowler = parsed_bowler
                    continue

            if _DISMISSAL_LINE_RE.search(seg_clean):
                continue

            # Check batter patterns: "NAME* 45 (32)" (possibly multiple in one segment)
            paren_matches = list(_RUNS_BALLS_PAREN_RE.finditer(seg_clean))
            if paren_matches:
                for m_paren in paren_matches:
                    b_name, star = _clean_player_name(m_paren.group(1))
                    on_strike = star or bool(m_paren.group(2))
                    if _is_valid_player_name(b_name) and not self._is_same_as_team(b_name, team_name):
                        fours, sixes = self._extract_boundary_counts(seg_clean[m_paren.end() : m_paren.end() + 24])
                        batters.append(
                            BatterStats(
                                name=b_name,
                                runs=int(m_paren.group(3)),
                                balls=int(m_paren.group(4)),
                                fours=fours,
                                sixes=sixes,
                                on_strike=on_strike,
                                confidence=round(avg_conf, 3),
                            )
                        )
                continue

            m_col = _RUNS_BALLS_COL_RE.match(seg_clean)
            if m_col:
                lead_star = bool(m_col.group(1))
                b_name, star = _clean_player_name(m_col.group(2))
                on_strike = lead_star or star or bool(m_col.group(3))
                n1 = int(m_col.group(4))
                n2 = int(m_col.group(5))
                n3 = int(m_col.group(6)) if m_col.group(6) is not None else None
                n4 = int(m_col.group(7)) if m_col.group(7) is not None else None
                if _is_valid_player_name(b_name) and not self._is_same_as_team(b_name, team_name):
                    batters.append(
                        BatterStats(
                            name=b_name,
                            runs=n1,
                            balls=n2,
                            fours=n3,
                            sixes=n4,
                            on_strike=on_strike,
                            confidence=round(avg_conf, 3),
                        )
                    )
                continue

            m_4d = _MERGED_4DIGIT_COL_RE.match(seg_clean)
            if m_4d:
                lead_star = bool(m_4d.group(1))
                b_name, star = _clean_player_name(m_4d.group(2))
                on_strike = lead_star or star or bool(m_4d.group(3))
                d_str = m_4d.group(4)
                if len(d_str) == 2:
                    # Merged single-digit runs + balls e.g. "MAHESHRAM 39" -> 3 (9), "MOUGHAL 01" -> 0 (1)
                    r_val, b_val = int(d_str[0]), int(d_str[1])
                elif len(d_str) == 4:
                    r_val, b_val = int(d_str[:2]), int(d_str[2:])
                elif len(d_str) == 5:
                    cand_r = int(d_str[:3])
                    if cand_r <= 250:
                        r_val, b_val = cand_r, int(d_str[3:])
                    else:
                        r_val, b_val = int(d_str[:2]), int(d_str[2:])
                else:
                    r_val, b_val = int(d_str[:1]), int(d_str[1:])
                if r_val <= 300 and b_val <= 350 and _is_valid_player_name(b_name) and not self._is_same_as_team(b_name, team_name):
                    batters.append(
                        BatterStats(
                            name=b_name,
                            runs=r_val,
                            balls=b_val,
                            on_strike=on_strike,
                            confidence=round(avg_conf * 0.85, 3),
                        )
                    )
                continue

        # 3. Handle vertical/compact layouts where bowler appears without explicit "BOWL" cue
        # e.g., 3rd player line with decimal overs like "STARC 3.1 18 1"
        if bowler is None:
            for seg in segments:
                if _OVERS_DECIMAL_RE.search(seg) and not _TEAM_SCORE_RE.search(seg):
                    cand = self._parse_bowler_segment(seg, avg_conf)
                    if cand is not None and not any(b.name == cand.name for b in batters):
                        bowler = cand
                        break

        # Deduplicate batters by name keeping highest info
        dedup_batters: dict[str, BatterStats] = {}
        for b in batters:
            if b.name not in dedup_batters:
                dedup_batters[b.name] = b

        final_batters = list(dedup_batters.values())[:2]
        # On single-batter milestone cards (e.g. "MAHESHRAM not out 51 42" + row 2 "4s 9  6s 0"),
        # attach 4s/6s from raw_text when missing.
        if len(final_batters) == 1 and (final_batters[0].fours is None or final_batters[0].sixes is None):
            f_all, s_all = self._extract_boundary_counts(raw_text)
            if f_all is not None and final_batters[0].fours is None:
                final_batters[0].fours = f_all
            if s_all is not None and final_batters[0].sixes is None:
                final_batters[0].sixes = s_all

        # Compute overall structured reading confidence
        signals = 0
        if team_runs is not None:
            signals += 1
        if overs is not None:
            signals += 1
        if final_batters:
            signals += 1
        if bowler is not None:
            signals += 1

        # Non-scoreboard splash/replay screens with zero structured cricket signals
        if signals == 0:
            return ScoreboardReading(
                timestamp_sec=timestamp_sec,
                frame_index=frame_index,
                scoreboard_visible=False,
                roi=roi,
                raw_text=raw_text,
                confidence=round(avg_conf * 0.25, 4),
            )

        struct_factor = min(1.0, signals / 3.0)
        overall_conf = round(avg_conf * (0.4 + 0.6 * struct_factor), 4)

        return ScoreboardReading(
            timestamp_sec=timestamp_sec,
            frame_index=frame_index,
            scoreboard_visible=True,
            roi=roi,
            team_name=team_name,
            team_runs=team_runs,
            team_wickets=team_wickets,
            overs=overs,
            overs_balls=overs_to_balls(overs),
            batters=final_batters,
            bowler=bowler,
            dismissal_text=" | ".join(dismissal_texts) if dismissal_texts else None,
            raw_text=raw_text,
            confidence=overall_conf,
        )

    @staticmethod
    def _is_same_as_team(name: str, team_name: Optional[str]) -> bool:
        return bool(team_name and name.upper() == team_name.upper())

    @staticmethod
    def _extract_boundary_counts(seg: str) -> tuple[Optional[int], Optional[int]]:
        fours = None
        sixes = None
        for label, num in _FOUR_SIX_KV_RE.findall(seg):
            if label.upper().startswith("4") or label.upper() == "FOURS":
                fours = int(num)
            else:
                sixes = int(num)
        return fours, sixes

    @staticmethod
    def _parse_bowler_segment(seg: str, avg_conf: float) -> Optional[BowlerStats]:
        cleaned = re.sub(r"^(?:BOWLER|BOWL)\s*[:\-]?\s*", "", seg, flags=re.I).strip()
        # Fix OCR digit-for-letter inside bowler name (e.g. "M0UGHAL 2-20 3.2" -> "MOUGHAL 2-20 3.2")
        cleaned = re.sub(r"(?<=[A-Za-z])0(?=[A-Za-z])", "O", cleaned)
        # Handle merged W-R+decimal-overs like "CHAPMAN 1-32.1" -> wickets=1, runs=3, overs=2.1
        m_merged = re.search(r"(?<![0-9])(\d{1,2})\s*-\s*(\d{2,})(\.[0-5])\b", cleaned)
        if m_merged:
            first_digit = re.search(r"\d", cleaned)
            if first_digit:
                name_raw = cleaned[: first_digit.start()].strip()
                b_name, _ = _clean_player_name(name_raw)
                if _is_valid_player_name(b_name):
                    wickets = int(m_merged.group(1))
                    r_digits = m_merged.group(2)
                    runs_conc = int(r_digits[:-1])
                    b_overs = float(f"{r_digits[-1]}{m_merged.group(3)}")
                    if wickets <= 10 and runs_conc <= 250 and b_overs <= 60.0:
                        return BowlerStats(
                            name=b_name,
                            overs=b_overs,
                            overs_balls=overs_to_balls(b_overs),
                            runs_conceded=runs_conc,
                            wickets=wickets,
                            confidence=round(avg_conf * 0.9, 3),
                        )

        # Pattern A: "NAME W-R (O)" or "NAME W-R O" (also recovers dot-dropped overs like "1-3652" or "1-1525")
        m_wr = _BOWLER_WICKETS_RUNS_RE.search(cleaned)
        m_ov = _OVERS_DECIMAL_RE.search(cleaned)
        if m_wr:
            # Find name before first digit
            first_digit = re.search(r"\d", cleaned)
            if first_digit:
                name_raw = cleaned[: first_digit.start()].strip()
                b_name, _ = _clean_player_name(name_raw)
                if _is_valid_player_name(b_name):
                    wickets = int(m_wr.group(1))
                    if wickets > 10:
                        return None
                    r_raw = m_wr.group(2)
                    runs_conc = int(r_raw)
                    b_overs: Optional[float] = None
                    if m_ov:
                        b_overs = float(f"{int(m_ov.group(1))}.{int(m_ov.group(2))}")
                    elif m_wr.group(3):
                        b_overs = float(m_wr.group(3))

                    # Recover runs + overs when OCR drops space and decimal (e.g. 1-3652 -> 36 runs, 5.2 ov)
                    # OR drops space before a 2-digit integer over (e.g. 5-3619 -> 36 runs, 19.0 ov)!
                    if b_overs is None and runs_conc > 200 and len(r_raw) >= 3:
                        if len(r_raw) == 4:
                            cand_runs = int(r_raw[:-2])
                            cand_int_ov = int(r_raw[-2:])
                            if int(r_raw[-1]) > 5 and cand_int_ov <= 50:
                                b_overs = float(cand_int_ov)
                                runs_conc = cand_runs
                            elif int(r_raw[-2]) > 5 and cand_int_ov <= 50:
                                b_overs = float(cand_int_ov)
                                runs_conc = cand_runs
                            elif int(r_raw[-1]) <= 5 and int(r_raw[-2]) <= 5:
                                b_overs = float(f"{int(r_raw[-2])}.{int(r_raw[-1])}")
                                runs_conc = cand_runs
                        elif len(r_raw) == 3:
                            if int(r_raw[-1]) <= 5 and int(r_raw[:-2]) <= 15 and int(r_raw[-2]) <= 5:
                                b_overs = float(f"{int(r_raw[-2])}.{int(r_raw[-1])}")
                                runs_conc = int(r_raw[:-2])
                            elif runs_conc > 200:
                                b_overs = float(int(r_raw[-1]))
                                runs_conc = int(r_raw[:-1])

                    if runs_conc > 250:
                        return None
                    if b_overs is not None and b_overs > 50.0:
                        b_overs = None
                    return BowlerStats(
                        name=b_name,
                        overs=b_overs,
                        overs_balls=overs_to_balls(b_overs),
                        runs_conceded=runs_conc,
                        wickets=wickets,
                        confidence=round(avg_conf, 3),
                    )

        # Pattern B: "NAME 3.1 18 1W" or "NAME 3.1 0 18 1"
        first_digit = re.search(r"\d", cleaned)
        if not first_digit:
            return None
        name_raw = cleaned[: first_digit.start()].strip()
        b_name, _ = _clean_player_name(name_raw)
        if not _is_valid_player_name(b_name):
            return None

        tail = cleaned[first_digit.start() :]
        m_wkt = _WICKET_WORD_RE.search(tail)
        nums = re.findall(r"\d+(?:\.\d+)?", tail)
        if not nums:
            return None

        b_overs: Optional[float] = None
        maidens: Optional[int] = None
        runs_conc: Optional[int] = None
        wickets: Optional[int] = None

        if len(nums) >= 4:
            b_overs = float(nums[0])
            maidens = int(float(nums[1]))
            runs_conc = int(float(nums[2]))
            wickets = int(float(nums[3]))
        elif len(nums) == 3:
            b_overs = float(nums[0])
            runs_conc = int(float(nums[1]))
            wickets = int(m_wkt.group(1)) if m_wkt else int(float(nums[2]))
        elif len(nums) == 2 and m_wkt:
            b_overs = float(nums[0])
            wickets = int(m_wkt.group(1))
        else:
            return None

        if wickets is not None and wickets > 10:
            return None
        if runs_conc is not None and runs_conc > 250:
            return None
        if b_overs is not None and b_overs > 60.0:
            b_overs = None

        return BowlerStats(
            name=b_name,
            overs=b_overs,
            overs_balls=overs_to_balls(b_overs),
            maidens=maidens,
            runs_conceded=runs_conc,
            wickets=wickets,
            confidence=round(avg_conf, 3),
        )


class PlayerRegistry:
    """Maintains structured player records while avoiding collisions between similar names."""

    def __init__(self) -> None:
        self._players: dict[str, PlayerRecord] = {}
        self._sightings: dict[str, int] = {}

    @staticmethod
    def _normalize(name: str) -> str:
        cleaned, _ = _clean_player_name(name or "")
        return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", cleaned.upper())).strip()

    @staticmethod
    def _split_initial_surname(norm_name: str) -> tuple[Optional[str], str]:
        parts = norm_name.split()
        if len(parts) >= 2:
            return parts[0][0], parts[-1]
        return None, norm_name

    @staticmethod
    def _promote_canonical_name(rec: PlayerRecord, raw_name: str) -> None:
        candidate = raw_name.strip().upper()
        if not candidate or candidate == rec.canonical_name:
            return
        cur = rec.canonical_name
        # Prefer spaced names ("A RANDHAWA" > "ARANDHAWA") and longer unclipped names ("CHAPMAN" > "HAPMAN")
        cand_score = (1 if " " in candidate else 0, len(candidate.replace(".", "")))
        cur_score = (1 if " " in cur else 0, len(cur.replace(".", "")))
        if "." not in candidate and cand_score > cur_score:
            if cur not in rec.aliases:
                rec.aliases.append(cur)
            rec.canonical_name = candidate
        elif candidate not in rec.aliases:
            rec.aliases.append(candidate)

    def _find_match(self, raw_name: str) -> Optional[str]:
        norm = self._normalize(raw_name)
        if not norm:
            return None
        for pid, rec in self._players.items():
            if norm == self._normalize(rec.canonical_name) or norm in {self._normalize(a) for a in rec.aliases}:
                return pid

        init_a, sur_a = self._split_initial_surname(norm)
        best_pid: Optional[str] = None
        best_score = 0.0

        for pid, rec in self._players.items():
            cand_norm = self._normalize(rec.canonical_name)
            init_b, sur_b = self._split_initial_surname(cand_norm)

            # Never merge two players with explicitly different single-letter initials on same surname (e.g. R SHARMA vs I SHARMA)
            parts_a = norm.split()
            parts_b = cand_norm.split()
            if (
                init_a
                and init_b
                and init_a != init_b
                and (len(parts_a[0]) == 1 or len(parts_b[0]) == 1)
            ):
                continue

            # Allow surname match when one reading omits initial (e.g. "KOHLI" and "V KOHLI") only if unique
            if sur_a == sur_b and (init_a is None or init_b is None) and len(sur_a) >= 4:
                same_surname_matches = [
                    p
                    for p, r in self._players.items()
                    if self._split_initial_surname(self._normalize(r.canonical_name))[1] == sur_a
                ]
                if len(same_surname_matches) == 1:
                    return pid

            score = match_player_name(raw_name, rec.canonical_name, rec.aliases)
            if score >= 0.84 and score > best_score:
                best_score = score
                best_pid = pid

        return best_pid

    def register_or_update_batter(self, batter: BatterStats, timestamp_sec: float) -> PlayerRecord:
        clean_bname, _ = _clean_player_name(batter.name)
        eff_name = clean_bname or batter.name.strip().upper()
        pid = self._find_match(eff_name)
        if pid is None:
            pid = f"pl_{uuid.uuid4().hex[:8]}"
            rec = PlayerRecord(
                player_id=pid,
                canonical_name=eff_name,
                roles=[PlayerRole.BATTER],
                first_seen_sec=timestamp_sec,
                first_batter_seen_sec=timestamp_sec,
                last_seen_sec=timestamp_sec,
                confidence=batter.confidence,
            )
            self._players[pid] = rec
            self._sightings[pid] = 1
        else:
            rec = self._players[pid]
            if rec.first_batter_seen_sec is None:
                rec.first_batter_seen_sec = timestamp_sec
            else:
                rec.first_batter_seen_sec = min(rec.first_batter_seen_sec, timestamp_sec)
            self._sightings[pid] = self._sightings.get(pid, 1) + 1
            self._promote_canonical_name(rec, eff_name)
            if PlayerRole.BOWLER in rec.roles and PlayerRole.ALLROUNDER not in rec.roles:
                rec.roles = [PlayerRole.ALLROUNDER]
            elif PlayerRole.BATTER not in rec.roles and PlayerRole.ALLROUNDER not in rec.roles:
                rec.roles.append(PlayerRole.BATTER)

        if batter.runs is not None:
            rec.latest_runs = max(rec.latest_runs, batter.runs)
        if batter.balls is not None:
            rec.latest_balls = max(rec.latest_balls, batter.balls)
        if batter.fours is not None:
            rec.latest_fours = max(rec.latest_fours, batter.fours)
        if batter.sixes is not None:
            rec.latest_sixes = max(rec.latest_sixes, batter.sixes)
        rec.last_seen_sec = max(rec.last_seen_sec, timestamp_sec)
        rec.confidence = max(rec.confidence, batter.confidence)
        return rec

    def register_or_update_bowler(self, bowler: BowlerStats, timestamp_sec: float) -> PlayerRecord:
        pid = self._find_match(bowler.name)
        if pid is None:
            pid = f"pl_{uuid.uuid4().hex[:8]}"
            rec = PlayerRecord(
                player_id=pid,
                canonical_name=bowler.name.strip().upper(),
                roles=[PlayerRole.BOWLER],
                first_seen_sec=timestamp_sec,
                first_bowler_seen_sec=timestamp_sec,
                last_seen_sec=timestamp_sec,
                confidence=bowler.confidence,
            )
            self._players[pid] = rec
            self._sightings[pid] = 1
        else:
            rec = self._players[pid]
            if rec.first_bowler_seen_sec is None:
                rec.first_bowler_seen_sec = timestamp_sec
            else:
                rec.first_bowler_seen_sec = min(rec.first_bowler_seen_sec, timestamp_sec)
            self._sightings[pid] = self._sightings.get(pid, 1) + 1
            self._promote_canonical_name(rec, bowler.name)
            if PlayerRole.BATTER in rec.roles and PlayerRole.ALLROUNDER not in rec.roles:
                rec.roles = [PlayerRole.ALLROUNDER]
            elif PlayerRole.BOWLER not in rec.roles and PlayerRole.ALLROUNDER not in rec.roles:
                rec.roles.append(PlayerRole.BOWLER)

        if bowler.overs is not None and 0 <= bowler.overs <= 60.0:
            rec.latest_overs = max(rec.latest_overs, bowler.overs)
        if bowler.runs_conceded is not None and 0 <= bowler.runs_conceded <= 250:
            rec.latest_runs_conceded = max(rec.latest_runs_conceded, bowler.runs_conceded)
        if bowler.wickets is not None and 0 <= bowler.wickets <= 10:
            rec.latest_wickets = max(rec.latest_wickets, bowler.wickets)
        if bowler.maidens is not None and 0 <= bowler.maidens <= 30:
            rec.latest_maidens = max(rec.latest_maidens, bowler.maidens)
        rec.last_seen_sec = max(rec.last_seen_sec, timestamp_sec)
        rec.confidence = max(rec.confidence, bowler.confidence)
        return rec

    def resolve_player_id(self, name: str) -> Optional[str]:
        return self._find_match(name)

    def get_record(self, player_id: str) -> Optional[PlayerRecord]:
        return self._players.get(player_id)

    def get_all(
        self,
        prune_phantom: bool = True,
        protected_ids: Optional[set[str]] = None,
    ) -> list[PlayerRecord]:
        protected = protected_ids or set()
        records: list[PlayerRecord] = []
        for pid, rec in self._players.items():
            if prune_phantom and pid not in protected:
                sightings = self._sightings.get(pid, 1)
                has_stats = (
                    rec.latest_runs > 0
                    or rec.latest_balls > 0
                    or rec.latest_wickets > 0
                    or rec.latest_overs > 0
                    or rec.latest_runs_conceded > 0
                )
                if sightings <= 1 and not has_stats and (len(rec.canonical_name) <= 4 or rec.confidence < 0.78):
                    continue
            records.append(rec)
        return sorted(records, key=lambda p: p.first_seen_sec)
