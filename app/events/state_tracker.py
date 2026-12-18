"""Centralized match state synchronizer and reading stabilizer across parallel segments."""

from __future__ import annotations

from typing import Sequence

from app.models import ScoreboardReading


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
        """Suppress isolated 1-frame OCR misreads while preserving genuine updates."""
        if len(readings) <= 2:
            return list(readings)

        cleaned: list[ScoreboardReading] = []
        for i, curr in enumerate(readings):
            if not curr.scoreboard_visible:
                cleaned.append(curr)
                continue

            # Check if team_runs spikes wildly and immediately reverts in next visible reading
            if curr.team_runs is not None and cleaned:
                prev_vis = next((r for r in reversed(cleaned) if r.scoreboard_visible and r.team_runs is not None), None)
                next_vis = next((r for r in readings[i + 1 :] if r.scoreboard_visible and r.team_runs is not None), None)
                if prev_vis and next_vis:
                    # Single-frame spike (e.g. 142 -> 942 -> 142) or backward drop (142 -> 12 -> 146)
                    if (
                        curr.team_runs > prev_vis.team_runs + 12
                        and next_vis.team_runs <= prev_vis.team_runs + 12
                    ) or (
                        curr.team_runs < prev_vis.team_runs
                        and next_vis.team_runs >= prev_vis.team_runs
                    ):
                        # Drop glitch reading
                        continue
            cleaned.append(curr)
        return cleaned
