"""Centralized match state synchronizer and reading stabilizer across parallel segments."""

from __future__ import annotations

import re
from typing import Optional, Sequence

from app.models import BatterStats, BowlerStats, ScoreboardReading


def _norm_key(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", (name or "").upper())).strip()


class MatchStateSynchronizer:
    """Merges overlapping segment readings chronologically and filters transient OCR glitches."""

    @staticmethod
    def merge_and_deduplicate(readings: Sequence[ScoreboardReading], overlap_tol_sec: float = 0.25) -> list[ScoreboardReading]:
        """Sort readings from parallel segments by timestamp and deduplicate overlap frames."""
        ordered = sorted(readings, key=lambda r: (r.timestamp_sec, -r.confidence))
        merged: list[ScoreboardReading] = []
        for r in ordered:
            if not merged:
                merged.append(r)
                continue
            prev = merged[-1]
            if abs(r.timestamp_sec - prev.timestamp_sec) <= overlap_tol_sec:
                # Keep the higher-confidence / richer reading when two segments overlap at same timestamp
                r_richness = (1 if r.team_runs is not None else 0) + len(r.batters) + (1 if r.bowler else 0)
                p_richness = (1 if prev.team_runs is not None else 0) + len(prev.batters) + (1 if prev.bowler else 0)
                if (r_richness, r.confidence) > (p_richness, prev.confidence):
                    merged[-1] = r
                continue
            merged.append(r)
        return merged

    @staticmethod
    def filter_glitches(readings: Sequence[ScoreboardReading]) -> list[ScoreboardReading]:
        """Suppress isolated OCR misreads across team, batter, AND bowler stats while preserving genuine updates."""
        if len(readings) <= 2:
            return list(readings)

        cleaned: list[ScoreboardReading] = []
        for i, curr in enumerate(readings):
            if not curr.scoreboard_visible:
                cleaned.append(curr)
                continue

            # 1. Check if team_wickets spikes or dips transiently and immediately reverts in next visible reading
            if curr.team_wickets is not None and cleaned:
                prev_w = next((r for r in reversed(cleaned) if r.scoreboard_visible and r.team_wickets is not None), None)
                next_w = next((r for r in readings[i + 1 :] if r.scoreboard_visible and r.team_wickets is not None), None)
                if prev_w and next_w:
                    if (
                        curr.team_wickets > prev_w.team_wickets + 2
                        and next_w.team_wickets <= prev_w.team_wickets + 2
                    ) or (
                        curr.team_wickets < prev_w.team_wickets
                        and next_w.team_wickets >= prev_w.team_wickets
                    ):
                        continue

            # 2. Check if team_runs spikes wildly and immediately reverts in next visible reading
            if curr.team_runs is not None and cleaned:
                prev_vis = next((r for r in reversed(cleaned) if r.scoreboard_visible and r.team_runs is not None), None)
                next_vis = next((r for r in readings[i + 1 :] if r.scoreboard_visible and r.team_runs is not None), None)
                if prev_vis and next_vis:
                    if (
                        curr.team_runs > prev_vis.team_runs + 12
                        and next_vis.team_runs <= prev_vis.team_runs + 12
                    ) or (
                        curr.team_runs < prev_vis.team_runs
                        and next_vis.team_runs >= prev_vis.team_runs
                    ):
                        continue

            # 3. Cross-validate individual batter runs/balls against team_runs & neighbors (stops 16->116->17 poisoning!)
            fixed_batters: list[BatterStats] = []
            for b in curr.batters:
                b_key = _norm_key(b.name)
                b_runs = b.runs
                b_balls = b.balls

                if b_runs is not None and curr.team_runs is not None and b_runs > curr.team_runs + 2:
                    b_runs = None

                if b_runs is not None and b_key:
                    prev_b = MatchStateSynchronizer._find_neighbor_batter(cleaned, b_key, reverse=True)
                    next_b = MatchStateSynchronizer._find_neighbor_batter(readings[i + 1 :], b_key, reverse=False)
                    if prev_b and next_b and prev_b.runs is not None and next_b.runs is not None:
                        if b_runs > prev_b.runs + 12 and next_b.runs <= prev_b.runs + 12:
                            b_runs = None
                        elif b_runs < prev_b.runs and next_b.runs >= prev_b.runs:
                            b_runs = None
                    elif prev_b and prev_b.runs is not None and b_runs > prev_b.runs + 30:
                        # Single massive jump with no confirming next reading (likely OCR digit insertion e.g. 16->116)
                        if next_b is None or (next_b.runs is not None and next_b.runs < b_runs - 15):
                            b_runs = None

                if b_balls is not None and b_key:
                    prev_b = MatchStateSynchronizer._find_neighbor_batter(cleaned, b_key, reverse=True)
                    next_b = MatchStateSynchronizer._find_neighbor_batter(readings[i + 1 :], b_key, reverse=False)
                    if prev_b and next_b and prev_b.balls is not None and next_b.balls is not None:
                        if b_balls > prev_b.balls + 10 and next_b.balls <= prev_b.balls + 10:
                            b_balls = None
                        elif b_balls < prev_b.balls and next_b.balls >= prev_b.balls:
                            b_balls = None

                if b_runs != b.runs or b_balls != b.balls:
                    fixed_batters.append(b.model_copy(update={"runs": b_runs, "balls": b_balls}))
                else:
                    fixed_batters.append(b)

            # 4. Cross-validate bowler runs_conceded/wickets against team score & neighbors (stops 1-6 3 -> 1-63 / 1-177!)
            fixed_bowler: Optional[BowlerStats] = curr.bowler
            if fixed_bowler is not None:
                bow_key = _norm_key(fixed_bowler.name)
                bw_runs = fixed_bowler.runs_conceded
                bw_wkts = fixed_bowler.wickets
                if bw_runs is not None and curr.team_runs is not None and bw_runs > curr.team_runs + 2:
                    bw_runs = None
                if bw_wkts is not None and curr.team_wickets is not None and bw_wkts > curr.team_wickets:
                    bw_wkts = None
                if bw_runs is not None and bow_key:
                    prev_bw = MatchStateSynchronizer._find_neighbor_bowler(cleaned, bow_key, reverse=True)
                    next_bw = MatchStateSynchronizer._find_neighbor_bowler(readings[i + 1 :], bow_key, reverse=False)
                    if prev_bw and next_bw and prev_bw.runs_conceded is not None and next_bw.runs_conceded is not None:
                        if bw_runs > prev_bw.runs_conceded + 18 and next_bw.runs_conceded <= prev_bw.runs_conceded + 18:
                            bw_runs = None
                        elif bw_runs < prev_bw.runs_conceded and next_bw.runs_conceded >= prev_bw.runs_conceded:
                            bw_runs = None
                    elif prev_bw and prev_bw.runs_conceded is not None and bw_runs > prev_bw.runs_conceded + 30:
                        if next_bw is None or (next_bw.runs_conceded is not None and next_bw.runs_conceded < bw_runs - 15):
                            bw_runs = None
                if bw_runs != fixed_bowler.runs_conceded or bw_wkts != fixed_bowler.wickets:
                    fixed_bowler = fixed_bowler.model_copy(update={"runs_conceded": bw_runs, "wickets": bw_wkts})

            cleaned.append(curr.model_copy(update={"batters": fixed_batters, "bowler": fixed_bowler}))
        return cleaned

    @staticmethod
    def _find_neighbor_batter(
        readings: Sequence[ScoreboardReading],
        b_key: str,
        reverse: bool = False,
        max_look: int = 8,
    ) -> Optional[BatterStats]:
        seq = reversed(readings) if reverse else readings
        checked = 0
        for r in seq:
            if not r.scoreboard_visible:
                continue
            checked += 1
            for b in r.batters:
                if _norm_key(b.name) == b_key and (b.runs is not None or b.balls is not None):
                    return b
            if checked >= max_look:
                break
        return None

    @staticmethod
    def _find_neighbor_bowler(
        readings: Sequence[ScoreboardReading],
        bow_key: str,
        reverse: bool = False,
        max_look: int = 8,
    ) -> Optional[BowlerStats]:
        seq = reversed(readings) if reverse else readings
        checked = 0
        for r in seq:
            if not r.scoreboard_visible or r.bowler is None:
                continue
            checked += 1
            if _norm_key(r.bowler.name) == bow_key and r.bowler.runs_conceded is not None:
                return r.bowler
            if checked >= max_look:
                break
        return None
