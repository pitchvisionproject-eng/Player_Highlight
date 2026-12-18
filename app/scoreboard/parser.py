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
    r"(?<![0-9])(\d{1,2})\s*-\s*(\d{1,3})(?:\s+(\d{1,2}(?:\.[0-5])?))?\b"
)
_RUNS_BALLS_PAREN_RE = re.compile(
    r"([A-Za-z0][A-Za-z0-9.\s']{1,24}?)(?:\s*([*>^\"'+])\s*|\s+|(?=\d))(\d{1,3})\s*\(\s*(\d{1,3})\s*\)"
)
_RUNS_BALLS_COL_RE = re.compile(
    r"^([A-Za-z0][A-Za-z0-9.\s']{1,24}?)\s*([*>^\"'+]?)\s+(\d{1,3})\s+(\d{1,3})(?:\s+(\d{1,2}))?(?:\s+(\d{1,2}))?$"
)
_MERGED_4DIGIT_COL_RE = re.compile(
    r"^([A-Za-z0][A-Za-z0-9.\s']{1,24}?)\s*([*>^\"'+]?)\s+(\d{4})$"
)
_FOUR_SIX_KV_RE = re.compile(r"(4s|6s|FOURS|SIXES)\s*[:=]?\s*(\d{1,2})", re.I)
_WICKET_WORD_RE = re.compile(r"(\d{1,2})\s*W(?:KT)?S?\b", re.I)
_DISMISSAL_LINE_RE = re.compile(r"\b(?:b|c|lbw|st|run\s+out)\s+[A-Z]", re.I)

_STOPWORDS = {
    "OV", "OVERS", "OVER", "OVS", "REMAINING", "REM", "RUN", "RATE", "CRR", "RRR", "RR",
    "TARGET", "VS", "EXTRAS", "WD", "NB", "LB", "BYE", "BYES", "ND", "BAT", "BOWL",
    "BOWLING", "BATTING", "TOTAL", "SCORE", "RUNS", "BALLS", "WICKET", "WICKETS",
    "LIVE", "MATCH", "TEST", "ODI", "T20", "IPL", "IND", "AUS", "ENG", "PAK",
    "NZ", "SA", "SL", "WI", "BAN", "AFG", "CSK", "MI", "RCB", "KKR", "DC",
    "PBKS", "SRH", "GT", "LSG", "NEED", "TO", "WIN", "FROM", "4S", "6S", "65",
    "PP1", "PP2", "PP3", "SR", "MINS", "MIN", "CC", "XI", "XL", "1ST", "IST",
}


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
    on_strike = any(ch in raw for ch in ("*", ">", "^", '"', "+"))
    # Preserve apostrophes inside names (e.g. O'DONNELL), fix OCR 0' -> O' first
    fixed = re.sub(r"\b0(?='[A-Za-z])", "O", raw)
    cleaned = re.sub(r"[*>^\"+|:\[\]()]+", " ", fixed)
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-'")
    # Remove leading role labels like "BAT:" or "BOWL:"
    cleaned = re.sub(r"^(?:BATTER|BAT|BOWLER|BOWL)\s+", "", cleaned, flags=re.I).strip()
    return cleaned.upper(), on_strike


def _is_valid_player_name(name: str) -> bool:
    if not name or len(name) < 3:
        return False
    tokens = [t for t in name.split() if t]
    if not tokens:
        return False
    if all(t in _STOPWORDS for t in tokens):
        return False
    if any(t in _STOPWORDS for t in tokens) and len(tokens) <= 2:
        # Reject phrases like "RUN RATE" or "OVERS REMAINING"
        if sum(1 for t in tokens if t in _STOPWORDS) == len(tokens):
            return False
    if any(t in {"REMAINING", "RATE", "MINS", "EXTRAS", "WICKET", "OVERS"} for t in tokens):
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
    cleaned = re.sub(r"[*>^\"'+.\s']", "", text)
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
    for prev, curr in zip(line_tokens, line_tokens[1:]):
        gap = curr.x1 - prev.x2
        prev_is_team_score = bool(re.fullmatch(r"(?:[A-Z]{2,5}\s+)?\d{1,3}\s*[/\-]\s*\d{1,2}", prev.text.strip()))
        keep_name_and_stats_together = (
            _is_alpha_name_token(prev.text)
            and _is_numeric_stats_token(curr.text)
            and gap <= avg_h * 6.5
        )
        if prev_is_team_score or (not keep_name_and_stats_together and gap > avg_h * 2.2):
            segments.append([])
        push_token_parts(curr.text)

    return [" ".join(seg).strip() for seg in segments if seg]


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

        batters: list[BatterStats] = []
        bowler: Optional[BowlerStats] = None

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
                    b_overs = float(m_fig.group(1))
                    bowler = BowlerStats(
                        name=b_name,
                        overs=b_overs,
                        overs_balls=overs_to_balls(b_overs),
                        maidens=int(m_fig.group(2)),
                        runs_conceded=int(m_fig.group(3)),
                        wickets=int(m_fig.group(4)),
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
                b_name, star = _clean_player_name(m_col.group(1))
                on_strike = star or bool(m_col.group(2))
                n1 = int(m_col.group(3))
                n2 = int(m_col.group(4))
                n3 = int(m_col.group(5)) if m_col.group(5) is not None else None
                n4 = int(m_col.group(6)) if m_col.group(6) is not None else None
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
                b_name, star = _clean_player_name(m_4d.group(1))
                on_strike = star or bool(m_4d.group(2))
                d4 = m_4d.group(3)
                r_val, b_val = int(d4[:2]), int(d4[2:])
                if _is_valid_player_name(b_name) and not self._is_same_as_team(b_name, team_name):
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

        struct_factor = min(1.0, signals / 3.0)
        overall_conf = round(avg_conf * (0.4 + 0.6 * struct_factor), 4) if signals > 0 else round(avg_conf * 0.25, 4)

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
                    return BowlerStats(
                        name=b_name,
                        overs=b_overs,
                        overs_balls=overs_to_balls(b_overs),
                        runs_conceded=runs_conc,
                        wickets=wickets,
                        confidence=round(avg_conf * 0.9, 3),
                    )

        # Pattern A: "NAME W-R (O)" or "NAME W-R O"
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
                    runs_conc = int(m_wr.group(2))
                    b_overs: Optional[float] = None
                    if m_ov:
                        b_overs = float(f"{int(m_ov.group(1))}.{int(m_ov.group(2))}")
                    elif m_wr.group(3):
                        b_overs = float(m_wr.group(3))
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
        return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", name.upper())).strip()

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
        best_ratio = 0.0

        for pid, rec in self._players.items():
            cand_norm = self._normalize(rec.canonical_name)
            init_b, sur_b = self._split_initial_surname(cand_norm)

            # Never merge two players with explicitly different first initials on same surname (e.g. R SHARMA vs I SHARMA)
            if init_a and init_b and init_a != init_b:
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

            # Match slightly clipped prefixes/suffixes like HAPMAN <-> CHAPMAN
            if (
                len(norm) >= 5
                and len(cand_norm) >= 5
                and abs(len(norm) - len(cand_norm)) <= 2
                and (norm in cand_norm or cand_norm in norm)
            ):
                return pid

            ratio = SequenceMatcher(None, norm, cand_norm).ratio()
            if ratio >= 0.85 and len(norm) >= 4 and ratio > best_ratio:
                best_ratio = ratio
                best_pid = pid

        return best_pid

    def register_or_update_batter(self, batter: BatterStats, timestamp_sec: float) -> PlayerRecord:
        pid = self._find_match(batter.name)
        if pid is None:
            pid = f"pl_{uuid.uuid4().hex[:8]}"
            rec = PlayerRecord(
                player_id=pid,
                canonical_name=batter.name.strip().upper(),
                roles=[PlayerRole.BATTER],
                first_seen_sec=timestamp_sec,
                last_seen_sec=timestamp_sec,
                confidence=batter.confidence,
            )
            self._players[pid] = rec
            self._sightings[pid] = 1
        else:
            rec = self._players[pid]
            self._sightings[pid] = self._sightings.get(pid, 1) + 1
            self._promote_canonical_name(rec, batter.name)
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
                last_seen_sec=timestamp_sec,
                confidence=bowler.confidence,
            )
            self._players[pid] = rec
            self._sightings[pid] = 1
        else:
            rec = self._players[pid]
            self._sightings[pid] = self._sightings.get(pid, 1) + 1
            self._promote_canonical_name(rec, bowler.name)
            if PlayerRole.BATTER in rec.roles and PlayerRole.ALLROUNDER not in rec.roles:
                rec.roles = [PlayerRole.ALLROUNDER]
            elif PlayerRole.BOWLER not in rec.roles and PlayerRole.ALLROUNDER not in rec.roles:
                rec.roles.append(PlayerRole.BOWLER)

        if bowler.overs is not None:
            rec.latest_overs = max(rec.latest_overs, bowler.overs)
        if bowler.runs_conceded is not None:
            rec.latest_runs_conceded = max(rec.latest_runs_conceded, bowler.runs_conceded)
        if bowler.wickets is not None:
            rec.latest_wickets = max(rec.latest_wickets, bowler.wickets)
        if bowler.maidens is not None:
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
