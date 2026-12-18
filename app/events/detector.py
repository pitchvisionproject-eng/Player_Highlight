"""Scoreboard-based batter and bowler cricket event detection."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Optional, Sequence

from app.config import EventDetectionConfig
from app.models import (
    BatterStats,
    BowlerStats,
    CricketEvent,
    EventType,
    HighlightCategory,
    ScoreboardReading,
)
from app.scoreboard.parser import PlayerRegistry


@dataclass
class _BatterState:
    player_id: str
    name: str
    runs: int
    balls: int
    fours: Optional[int]
    sixes: Optional[int]
    last_seen_ts: float


@dataclass
class _BowlerState:
    player_id: str
    name: str
    overs_balls: int
    runs_conceded: int
    wickets: int
    maidens: Optional[int]
    over_start_runs: int = 0
    over_start_balls: int = 0
    last_seen_ts: float = 0.0


@dataclass
class _PendingTeamWicket:
    timestamp_sec: float
    prev_team_wickets: int
    curr_team_wickets: int
    dismissed_batter_id: Optional[str]
    dismissed_batter_name: Optional[str]
    active_bowler_id: Optional[str]
    active_bowler_name: Optional[str]
    confidence: float


@dataclass
class MatchTrackerState:
    team_runs: Optional[int] = None
    team_wickets: Optional[int] = None
    overs_balls: Optional[int] = None
    batters: dict[str, _BatterState] = field(default_factory=dict)
    bowlers: dict[str, _BowlerState] = field(default_factory=dict)
    active_bowler_id: Optional[str] = None
    pending_team_wickets: list[_PendingTeamWicket] = field(default_factory=list)


class ScoreboardEventDetector:
    """Detects batting, bowling, and multi-player events from sequential ScoreboardReadings."""

    def __init__(
        self,
        registry: Optional[PlayerRegistry] = None,
        config: Optional[EventDetectionConfig] = None,
    ) -> None:
        self.registry = registry or PlayerRegistry()
        self.config = config or EventDetectionConfig()

    def detect_events(self, readings: Sequence[ScoreboardReading]) -> list[CricketEvent]:
        """Process chronological readings and emit structured CricketEvent objects."""
        state = MatchTrackerState()
        events: list[CricketEvent] = []

        for reading in readings:
            if not reading.scoreboard_visible:
                # Retain last reliable state when scoreboard is hidden/absent
                self._flush_expired_pending_wickets(state, reading.timestamp_sec, events)
                continue

            ts = reading.timestamp_sec
            self._flush_expired_pending_wickets(state, ts, events)

            # Register players in registry
            current_batters: dict[str, tuple[str, BatterStats]] = {}
            for b in reading.batters:
                rec = self.registry.register_or_update_batter(b, ts)
                current_batters[rec.player_id] = (rec.canonical_name, b)

            current_bowler: Optional[tuple[str, str, BowlerStats]] = None
            if reading.bowler is not None:
                brec = self.registry.register_or_update_bowler(reading.bowler, ts)
                current_bowler = (brec.player_id, brec.canonical_name, reading.bowler)
                state.active_bowler_id = brec.player_id

            # Detect team-level deltas (extras / team wickets)
            team_runs_delta = 0
            if reading.team_runs is not None:
                if state.team_runs is not None:
                    diff = reading.team_runs - state.team_runs
                    if 0 < diff <= 20:
                        team_runs_delta = diff
                state.team_runs = reading.team_runs

            team_wkts_delta = 0
            prev_team_wkts = state.team_wickets
            if reading.team_wickets is not None:
                if state.team_wickets is not None:
                    wdiff = reading.team_wickets - state.team_wickets
                    if 0 < wdiff <= 2:
                        team_wkts_delta = wdiff
                state.team_wickets = reading.team_wickets

            if reading.overs_balls is not None:
                state.overs_balls = reading.overs_balls

            # Identify if a crease batter was replaced (helps attribute run-outs)
            dismissed_batter: Optional[tuple[str, str]] = None
            if team_wkts_delta > 0 and state.batters and current_batters:
                missing_ids = [pid for pid in state.batters if pid not in current_batters]
                if missing_ids:
                    # Pick most recently seen missing batter
                    mid = max(missing_ids, key=lambda k: state.batters[k].last_seen_ts)
                    dismissed_batter = (mid, state.batters[mid].name)

            # 1. Batter event detection
            total_batter_runs_delta = 0
            for pid, (canon_name, bstats) in current_batters.items():
                prev_b = state.batters.get(pid)
                if prev_b is None:
                    state.batters[pid] = _BatterState(
                        player_id=pid,
                        name=canon_name,
                        runs=bstats.runs or 0,
                        balls=bstats.balls or 0,
                        fours=bstats.fours,
                        sixes=bstats.sixes,
                        last_seen_ts=ts,
                    )
                    # If a brand-new batter appears already on >0 runs mid-clip, don't fabricate fake runs
                    continue

                curr_runs = bstats.runs if bstats.runs is not None else prev_b.runs
                curr_balls = bstats.balls if bstats.balls is not None else prev_b.balls
                runs_delta = curr_runs - prev_b.runs
                balls_delta = curr_balls - prev_b.balls

                if runs_delta < 0 or runs_delta > 24 or balls_delta < 0 or balls_delta > 12:
                    # Likely OCR glitch or innings reset; flag if moderate jump, ignore wild negative
                    if 0 < runs_delta <= 24:
                        pass
                    else:
                        prev_b.last_seen_ts = ts
                        continue

                if runs_delta > 0:
                    total_batter_runs_delta += runs_delta
                    ev = self._build_batter_event(
                        pid=pid,
                        name=canon_name,
                        prev_b=prev_b,
                        bstats=bstats,
                        runs_delta=runs_delta,
                        balls_delta=max(0, balls_delta),
                        ts=ts,
                        reading_conf=reading.confidence,
                        bowler=current_bowler,
                    )
                    if ev is not None:
                        events.append(ev)
                elif balls_delta > 0 and self.config.include_dot_balls:
                    events.append(
                        self._make_event(
                            event_type=EventType.BALL_FACED,
                            category=HighlightCategory.BATTER,
                            primary_id=pid,
                            primary_name=canon_name,
                            secondary_id=current_bowler[0] if current_bowler else None,
                            secondary_name=current_bowler[1] if current_bowler else None,
                            ts=ts,
                            runs_delta=0,
                            balls_delta=balls_delta,
                            description=f"{canon_name} faces {balls_delta} dot ball(s)",
                            confidence=min(1.0, reading.confidence * 0.9),
                            before_summary={"runs": prev_b.runs, "balls": prev_b.balls},
                            after_summary={"runs": curr_runs, "balls": curr_balls},
                        )
                    )

                prev_b.runs = curr_runs
                prev_b.balls = curr_balls
                if bstats.fours is not None:
                    prev_b.fours = bstats.fours
                if bstats.sixes is not None:
                    prev_b.sixes = bstats.sixes
                prev_b.last_seen_ts = ts

            # Check Extras (team score increased without corresponding batter run increment)
            if team_runs_delta > 0 and total_batter_runs_delta == 0 and team_wkts_delta == 0:
                # Could be byes, leg-byes, wides, no-balls (avoid assigning boundary to batter!)
                if current_bowler is not None:
                    events.append(
                        self._make_event(
                            event_type=EventType.EXTRAS,
                            category=HighlightCategory.BOWLER,
                            primary_id=current_bowler[0],
                            primary_name=current_bowler[1],
                            ts=ts,
                            runs_delta=team_runs_delta,
                            description=f"Extras +{team_runs_delta} runs (not credited to batter)",
                            confidence=min(1.0, reading.confidence * 0.85),
                            before_summary={"team_runs": (state.team_runs or 0) - team_runs_delta},
                            after_summary={"team_runs": state.team_runs},
                        )
                    )

            # 2. Bowler event detection
            bowler_wicket_credited_now = False
            if current_bowler is not None:
                bpid, bname, bow_stats = current_bowler
                prev_bow = state.bowlers.get(bpid)
                curr_oballs = bow_stats.overs_balls if bow_stats.overs_balls is not None else 0
                curr_bruns = bow_stats.runs_conceded if bow_stats.runs_conceded is not None else 0
                curr_bwkts = bow_stats.wickets if bow_stats.wickets is not None else 0
                curr_bmaidens = bow_stats.maidens

                if prev_bow is None:
                    state.bowlers[bpid] = _BowlerState(
                        player_id=bpid,
                        name=bname,
                        overs_balls=curr_oballs,
                        runs_conceded=curr_bruns,
                        wickets=curr_bwkts,
                        maidens=curr_bmaidens,
                        over_start_runs=curr_bruns,
                        over_start_balls=curr_oballs,
                        last_seen_ts=ts,
                    )
                else:
                    w_delta = curr_bwkts - prev_bow.wickets if bow_stats.wickets is not None else 0
                    r_delta = curr_bruns - prev_bow.runs_conceded if bow_stats.runs_conceded is not None else 0
                    o_delta = curr_oballs - prev_bow.overs_balls if bow_stats.overs_balls is not None else 0
                    m_delta = (
                        (curr_bmaidens - prev_bow.maidens)
                        if (curr_bmaidens is not None and prev_bow.maidens is not None)
                        else 0
                    )

                    if 0 < w_delta <= 2:
                        bowler_wicket_credited_now = True
                        # Resolve any pending team wicket within reconciliation window
                        sec_id = dismissed_batter[0] if dismissed_batter else None
                        sec_name = dismissed_batter[1] if dismissed_batter else None
                        if state.pending_team_wickets:
                            pending = state.pending_team_wickets.pop(0)
                            if sec_id is None and pending.dismissed_batter_id:
                                sec_id = pending.dismissed_batter_id
                                sec_name = pending.dismissed_batter_name

                        events.append(
                            self._make_event(
                                event_type=EventType.WICKET,
                                category=HighlightCategory.BOWLER,
                                primary_id=bpid,
                                primary_name=bname,
                                secondary_id=sec_id,
                                secondary_name=sec_name,
                                ts=ts,
                                wickets_delta=w_delta,
                                runs_delta=max(0, r_delta),
                                balls_delta=max(0, o_delta),
                                description=f"Wicket by {bname}" + (f" (batter {sec_name})" if sec_name else ""),
                                confidence=min(1.0, reading.confidence * 0.95),
                                before_summary={
                                    "overs_balls": prev_bow.overs_balls,
                                    "runs_conceded": prev_bow.runs_conceded,
                                    "wickets": prev_bow.wickets,
                                },
                                after_summary={
                                    "overs_balls": curr_oballs,
                                    "runs_conceded": curr_bruns,
                                    "wickets": curr_bwkts,
                                },
                            )
                        )
                        if curr_bwkts in (3, 5) and prev_bow.wickets < curr_bwkts:
                            events.append(
                                self._make_event(
                                    event_type=EventType.MILESTONE,
                                    category=HighlightCategory.BOWLER,
                                    primary_id=bpid,
                                    primary_name=bname,
                                    ts=ts,
                                    wickets_delta=w_delta,
                                    description=f"{bname} reaches {curr_bwkts} wickets",
                                    confidence=min(1.0, reading.confidence * 0.92),
                                )
                            )

                    # Maiden over detection
                    maiden_detected = False
                    if m_delta == 1:
                        maiden_detected = True
                    elif (
                        o_delta > 0
                        and curr_oballs > prev_bow.overs_balls
                        and curr_oballs % 6 == 0
                        and (curr_oballs - prev_bow.over_start_balls) >= 6
                        and (curr_bruns - prev_bow.over_start_runs) == 0
                    ):
                        maiden_detected = True

                    if maiden_detected:
                        events.append(
                            self._make_event(
                                event_type=EventType.MAIDEN_OVER,
                                category=HighlightCategory.BOWLER,
                                primary_id=bpid,
                                primary_name=bname,
                                ts=ts,
                                balls_delta=max(0, o_delta),
                                description=f"Maiden over completed by {bname}",
                                confidence=min(1.0, reading.confidence * 0.9),
                                before_summary={"overs_balls": prev_bow.over_start_balls, "runs": prev_bow.over_start_runs},
                                after_summary={"overs_balls": curr_oballs, "runs": curr_bruns},
                            )
                        )
                    elif o_delta > 0 and curr_oballs > prev_bow.overs_balls and curr_oballs % 6 == 0:
                        events.append(
                            self._make_event(
                                event_type=EventType.OVER_COMPLETED,
                                category=HighlightCategory.BOWLER,
                                primary_id=bpid,
                                primary_name=bname,
                                ts=ts,
                                balls_delta=o_delta,
                                runs_delta=max(0, r_delta),
                                description=f"Over completed by {bname}",
                                confidence=min(1.0, reading.confidence * 0.85),
                            )
                        )

                    if curr_oballs > prev_bow.overs_balls and curr_oballs % 6 == 0:
                        prev_bow.over_start_balls = curr_oballs
                        prev_bow.over_start_runs = curr_bruns

                    if bow_stats.overs_balls is not None and curr_oballs >= prev_bow.overs_balls:
                        prev_bow.overs_balls = curr_oballs
                    if bow_stats.runs_conceded is not None and curr_bruns >= prev_bow.runs_conceded:
                        prev_bow.runs_conceded = curr_bruns
                    if bow_stats.wickets is not None and curr_bwkts >= prev_bow.wickets:
                        prev_bow.wickets = curr_bwkts
                    if curr_bmaidens is not None:
                        prev_bow.maidens = curr_bmaidens
                    prev_bow.last_seen_ts = ts

            # Queue team wicket if bowler wicket wasn't credited yet (wait for reconciliation window to distinguish delayed bowler update vs Run-Out!)
            if team_wkts_delta > 0 and not bowler_wicket_credited_now:
                state.pending_team_wickets.append(
                    _PendingTeamWicket(
                        timestamp_sec=ts,
                        prev_team_wickets=prev_team_wkts or 0,
                        curr_team_wickets=state.team_wickets or 0,
                        dismissed_batter_id=dismissed_batter[0] if dismissed_batter else None,
                        dismissed_batter_name=dismissed_batter[1] if dismissed_batter else None,
                        active_bowler_id=current_bowler[0] if current_bowler else None,
                        active_bowler_name=current_bowler[1] if current_bowler else None,
                        confidence=reading.confidence,
                    )
                )

        # End of video: flush remaining pending team wickets as run-outs / non-bowler dismissals
        self._flush_expired_pending_wickets(state, float("inf"), events)
        deduped = self._deduplicate_events(events)

        # Sync detected boundary counts into PlayerRecord (for scoreboards without 4s/6s columns)
        # and refresh canonical names in case a longer unclipped spelling was promoted later.
        four_counts: dict[str, int] = {}
        six_counts: dict[str, int] = {}
        for ev in deduped:
            rec_p = self.registry.get_record(ev.primary_player_id)
            if rec_p is not None:
                ev.primary_player_name = rec_p.canonical_name
            if ev.secondary_player_id:
                rec_s = self.registry.get_record(ev.secondary_player_id)
                if rec_s is not None:
                    ev.secondary_player_name = rec_s.canonical_name
            if ev.event_type == EventType.FOUR:
                four_counts[ev.primary_player_id] = four_counts.get(ev.primary_player_id, 0) + 1
            elif ev.event_type == EventType.SIX:
                six_counts[ev.primary_player_id] = six_counts.get(ev.primary_player_id, 0) + 1

        for rec in self.registry.get_all(prune_phantom=False):
            rec.latest_fours = max(rec.latest_fours, four_counts.get(rec.player_id, 0))
            rec.latest_sixes = max(rec.latest_sixes, six_counts.get(rec.player_id, 0))

        return deduped

    def _flush_expired_pending_wickets(
        self,
        state: MatchTrackerState,
        current_ts: float,
        events: list[CricketEvent],
    ) -> None:
        remaining: list[_PendingTeamWicket] = []
        for pending in state.pending_team_wickets:
            if current_ts - pending.timestamp_sec >= self.config.reconciliation_window_sec:
                # Bowler wickets did NOT increment -> Run-out / non-bowler dismissal!
                p_id = pending.dismissed_batter_id or pending.active_bowler_id or "unknown"
                p_name = pending.dismissed_batter_name or pending.active_bowler_name or "Unknown Player"
                events.append(
                    self._make_event(
                        event_type=EventType.RUN_OUT,
                        category=HighlightCategory.BATTER,
                        primary_id=p_id,
                        primary_name=p_name,
                        secondary_id=pending.active_bowler_id if pending.dismissed_batter_id else None,
                        secondary_name=pending.active_bowler_name if pending.dismissed_batter_id else None,
                        ts=pending.timestamp_sec,
                        wickets_delta=1,
                        description=(
                            f"Non-bowler dismissal / Run-out involving {p_name} "
                            "(not credited as bowler wicket)"
                        ),
                        confidence=min(1.0, pending.confidence * 0.85),
                        needs_review=pending.dismissed_batter_id is None,
                        review_reason=(
                            "Team wicket increased without bowler wicket increment; verify run-out/retired"
                            if pending.dismissed_batter_id is None
                            else None
                        ),
                        before_summary={"team_wickets": pending.prev_team_wickets},
                        after_summary={"team_wickets": pending.curr_team_wickets},
                    )
                )
            else:
                remaining.append(pending)
        state.pending_team_wickets = remaining

    def _build_batter_event(
        self,
        pid: str,
        name: str,
        prev_b: _BatterState,
        bstats: BatterStats,
        runs_delta: int,
        balls_delta: int,
        ts: float,
        reading_conf: float,
        bowler: Optional[tuple[str, str, BowlerStats]],
    ) -> Optional[CricketEvent]:
        fours_delta = (
            (bstats.fours - prev_b.fours)
            if (bstats.fours is not None and prev_b.fours is not None)
            else None
        )
        sixes_delta = (
            (bstats.sixes - prev_b.sixes)
            if (bstats.sixes is not None and prev_b.sixes is not None)
            else None
        )

        is_boundary_confirmed: Optional[bool] = None
        needs_review = False
        review_reason: Optional[str] = None
        conf = reading_conf

        if runs_delta == 6:
            if sixes_delta is not None:
                is_boundary_confirmed = sixes_delta >= 1
                if not is_boundary_confirmed:
                    # +6 without sixes column incrementing (e.g. 2 + 4 overthrows)
                    event_type = EventType.RUNS
                    desc = f"{name} +{runs_delta} runs (no six recorded in 6s column; possible running/overthrows)"
                    needs_review = True
                    review_reason = "Score +6 without 6s count increment"
                    conf *= 0.8
                else:
                    event_type = EventType.SIX
                    desc = f"SIX by {name} (+6 runs)"
                    conf = min(1.0, conf * 1.05)
            else:
                event_type = EventType.SIX
                desc = f"SIX by {name} (+6 runs)"
        elif runs_delta == 4:
            if fours_delta is not None:
                is_boundary_confirmed = fours_delta >= 1
                if not is_boundary_confirmed:
                    event_type = EventType.RUNS
                    desc = f"{name} +{runs_delta} runs (no four recorded in 4s column; possible all-run 4 or overthrows)"
                    needs_review = True
                    review_reason = "Score +4 without 4s count increment"
                    conf *= 0.8
                else:
                    event_type = EventType.FOUR
                    desc = f"FOUR by {name} (+4 runs)"
                    conf = min(1.0, conf * 1.05)
            else:
                event_type = EventType.FOUR
                desc = f"FOUR by {name} (+4 runs)"
        else:
            if not self.config.include_singles_twos_threes and runs_delta in (1, 2, 3):
                return None
            event_type = EventType.RUNS
            desc = f"{name} scores +{runs_delta} run(s)"
            if runs_delta > 6:
                needs_review = True
                review_reason = f"Large score jump (+{runs_delta}); may span multiple deliveries"
                conf *= 0.72

        if conf < self.config.min_event_confidence:
            needs_review = True
            review_reason = review_reason or f"Low OCR/event confidence ({conf:.2f})"

        return self._make_event(
            event_type=event_type,
            category=HighlightCategory.BATTER,
            primary_id=pid,
            primary_name=name,
            secondary_id=bowler[0] if bowler else None,
            secondary_name=bowler[1] if bowler else None,
            ts=ts,
            runs_delta=runs_delta,
            balls_delta=balls_delta,
            is_boundary_confirmed=is_boundary_confirmed,
            description=desc,
            confidence=round(min(1.0, conf), 4),
            needs_review=needs_review,
            review_reason=review_reason,
            before_summary={"runs": prev_b.runs, "balls": prev_b.balls},
            after_summary={"runs": bstats.runs, "balls": bstats.balls},
        )

    def _make_event(
        self,
        event_type: EventType,
        category: HighlightCategory,
        primary_id: str,
        primary_name: str,
        ts: float,
        description: str,
        confidence: float,
        secondary_id: Optional[str] = None,
        secondary_name: Optional[str] = None,
        runs_delta: int = 0,
        balls_delta: int = 0,
        wickets_delta: int = 0,
        is_boundary_confirmed: Optional[bool] = None,
        needs_review: bool = False,
        review_reason: Optional[str] = None,
        before_summary: Optional[dict] = None,
        after_summary: Optional[dict] = None,
    ) -> CricketEvent:
        involved = [primary_name]
        if secondary_name and secondary_name not in involved:
            involved.append(secondary_name)
        start_ts = max(0.0, ts - self.config.pre_event_sec)
        end_ts = ts + self.config.post_event_sec
        return CricketEvent(
            event_id=f"ev_{uuid.uuid4().hex[:10]}",
            event_type=event_type,
            category=category,
            primary_player_id=primary_id,
            primary_player_name=primary_name,
            secondary_player_id=secondary_id,
            secondary_player_name=secondary_name,
            involved_players=involved,
            scoreboard_change_ts=round(ts, 3),
            delivery_start_ts=round(start_ts, 3),
            delivery_end_ts=round(end_ts, 3),
            runs_delta=runs_delta,
            balls_delta=balls_delta,
            wickets_delta=wickets_delta,
            is_boundary_confirmed=is_boundary_confirmed,
            description=description,
            confidence=round(max(0.0, min(1.0, confidence)), 4),
            needs_review=needs_review,
            review_reason=review_reason,
            before_summary=before_summary or {},
            after_summary=after_summary or {},
        )

    def _deduplicate_events(self, events: list[CricketEvent]) -> list[CricketEvent]:
        """Remove duplicate events created across overlapping segments or rapid animations."""
        if len(events) <= 1:
            return events
        ordered = sorted(events, key=lambda e: e.scoreboard_change_ts)
        deduped: list[CricketEvent] = []
        for ev in ordered:
            duplicate = False
            for prev in reversed(deduped):
                if ev.scoreboard_change_ts - prev.scoreboard_change_ts > self.config.duplicate_event_merge_sec:
                    break
                if (
                    prev.event_type == ev.event_type
                    and prev.primary_player_id == ev.primary_player_id
                    and prev.runs_delta == ev.runs_delta
                    and prev.wickets_delta == ev.wickets_delta
                ):
                    duplicate = True
                    break
            if not duplicate:
                deduped.append(ev)
        return deduped
