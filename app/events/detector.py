"""Scoreboard-based batter and bowler cricket event detection."""

from __future__ import annotations

import re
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
from app.scoreboard.parser import PlayerRegistry, is_player_name_on_scoreboard, parse_dismissal_subtype

_WIDE_RE = re.compile(r"\b(?:wides?|wd|\d+wd|wd\+\d+)\b", re.I)
_NO_BALL_RE = re.compile(r"\b(?:no[- ]?balls?|nb|\d+nb|nb\+\d+)\b", re.I)
_LEG_BYE_RE = re.compile(r"\b(?:leg[- ]?byes?|lb|\d+lb)\b", re.I)
_BYE_RE = re.compile(r"\b(?:byes?|\d+b)\b", re.I)


def build_event_label(
    event_type: EventType,
    event_subtype: Optional[str] = None,
    runs_delta: int = 0,
    dismissal_type: Optional[str] = None,
    milestone_tags: Optional[Sequence[str]] = None,
    category: HighlightCategory = HighlightCategory.BATTER,
) -> str:
    """Build a crisp, consistent human-readable highlight label for UI and video overlay."""
    sub = (event_subtype or "").lower()
    dis = (dismissal_type or "").lower()

    if event_type == EventType.PLAYER_ENTRY:
        return "SPELL START" if category == HighlightCategory.BOWLER else "OPENING / ENTRY"
    if event_type == EventType.FOUR:
        base = "FOUR (4)"
    elif event_type == EventType.SIX:
        base = "SIX (6)"
    elif event_type == EventType.HALF_CENTURY:
        base = "HALF-CENTURY (50)"
    elif event_type == EventType.CENTURY:
        base = "CENTURY (100)"
    elif event_type == EventType.BALL_FACED:
        base = "DOT BALL (0)"
    elif event_type == EventType.RUNS:
        if sub == "overthrows_4":
            base = "4 RUNS (ALL-RUN)"
        elif sub == "overthrows_6":
            base = "6 RUNS (OVERTHROWS)"
        elif runs_delta == 1:
            base = "SINGLE (1)"
        elif runs_delta == 2:
            base = "DOUBLE (2)"
        elif runs_delta == 3:
            base = "TRIPLE (3)"
        elif runs_delta == 5:
            base = "FIVE (5)"
        elif runs_delta > 0:
            base = f"+{runs_delta} RUNS"
        else:
            base = "RUNS"
    elif event_type == EventType.EXTRAS:
        if sub == "wide":
            base = f"WIDE (+{runs_delta})" if runs_delta > 1 else "WIDE"
        elif sub == "no_ball":
            base = f"NO BALL (+{runs_delta})" if runs_delta > 1 else "NO BALL"
        elif sub == "leg_bye":
            base = f"LEG BYE (+{runs_delta})" if runs_delta > 0 else "LEG BYE"
        elif sub == "bye":
            base = f"BYE (+{runs_delta})" if runs_delta > 0 else "BYE"
        elif sub == "bye_or_leg_bye":
            base = f"BYE / LEG BYE (+{runs_delta})" if runs_delta > 0 else "BYE / LEG BYE"
        else:
            base = f"EXTRAS (+{runs_delta})" if runs_delta > 0 else "EXTRAS"
    elif event_type == EventType.WICKET:
        if dis == "caught":
            base = "WICKET — CAUGHT"
        elif dis == "bowled":
            base = "WICKET — BOWLED"
        elif dis == "lbw":
            base = "WICKET — LBW"
        elif dis == "stumped":
            base = "WICKET — STUMPED"
        elif dis == "hit_wicket":
            base = "WICKET — HIT WICKET"
        else:
            base = "WICKET"
    elif event_type == EventType.RUN_OUT:
        base = "RUN OUT"
    elif event_type == EventType.MAIDEN_OVER:
        base = "WICKET MAIDEN" if sub == "wicket_maiden" else "MAIDEN OVER"
    elif event_type == EventType.OVER_COMPLETED:
        base = "OVER COMPLETED"
    elif event_type == EventType.MILESTONE:
        if sub == "3w_milestone":
            base = "3-WICKET HAUL"
        elif sub == "4w_milestone":
            base = "4-WICKET HAUL"
        elif sub == "5w_milestone":
            base = "5-WICKET HAUL"
        elif sub == "150_milestone":
            base = "150 RUNS MILESTONE"
        elif sub == "200_milestone":
            base = "DOUBLE CENTURY (200)"
        else:
            base = "MILESTONE"
    else:
        base = event_type.value.replace("_", " ").upper()

    tags = [t for t in (milestone_tags or []) if t and t != base]
    if tags:
        return f"{base} + {' + '.join(tags)}"
    return base


def find_batter_dismissal(
    events: Sequence[CricketEvent],
    player_id: str,
) -> Optional[CricketEvent]:
    """Return the first confirmed dismissal event (wicket or run-out) for a batter, if any."""
    for ev in sorted(events, key=lambda e: e.scoreboard_change_ts):
        if ev.event_type == EventType.RUN_OUT and ev.primary_player_id == player_id:
            return ev
        if ev.event_type == EventType.WICKET and ev.secondary_player_id == player_id:
            return ev
    return None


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
    over_start_wickets: int = 0
    over_start_ts: Optional[float] = None
    last_seen_ts: float = 0.0
    last_active_ts: float = 0.0
    last_over_number: Optional[int] = None
    last_over_ball: Optional[str] = None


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
    over_number: Optional[int] = None
    over_ball: Optional[str] = None
    dismissal_type: Optional[str] = None
    prev_crease_ids: list[str] = field(default_factory=list)


@dataclass
class _UnresolvedDismissal:
    event: CricketEvent
    timestamp_sec: float
    prev_crease_ids: list[str]


@dataclass
class _PendingTeamExtras:
    timestamp_sec: float
    runs_delta: int
    event: CricketEvent


@dataclass
class MatchTrackerState:
    team_runs: Optional[int] = None
    team_wickets: Optional[int] = None
    peak_team_wickets: int = 0
    overs_balls: Optional[int] = None
    batters: dict[str, _BatterState] = field(default_factory=dict)
    bowlers: dict[str, _BowlerState] = field(default_factory=dict)
    active_crease_batter_ids: list[str] = field(default_factory=list)
    dismissed_batter_ids: set[str] = field(default_factory=set)
    last_on_strike_batter_id: Optional[str] = None
    active_bowler_id: Optional[str] = None
    pending_team_wickets: list[_PendingTeamWicket] = field(default_factory=list)
    unresolved_dismissals: list[_UnresolvedDismissal] = field(default_factory=list)
    pending_team_extras: list[_PendingTeamExtras] = field(default_factory=list)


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
        had_visible_reading = False

        for reading in readings:
            if not reading.scoreboard_visible:
                # Retain last reliable state when scoreboard is hidden/absent
                self._flush_expired_pending_wickets(state, reading.timestamp_sec, events)
                self._flush_expired_pending_extras(state, reading.timestamp_sec, events)
                continue

            ts = reading.timestamp_sec
            self._flush_expired_pending_wickets(state, ts, events)
            self._flush_expired_pending_extras(state, ts, events)

            prev_overs_balls = state.overs_balls

            # Detect clean innings switch (2nd innings starts much lower than 1st innings end)
            if (
                reading.team_runs is not None
                and state.team_runs is not None
                and reading.team_runs + 40 < state.team_runs
                and (reading.team_wickets is None or reading.team_wickets <= 2)
            ):
                self._flush_expired_pending_wickets(state, float("inf"), events)
                self._flush_expired_pending_extras(state, float("inf"), events)
                state = MatchTrackerState(team_runs=reading.team_runs, team_wickets=reading.team_wickets, peak_team_wickets=reading.team_wickets or 0)
                prev_overs_balls = None

            # Register players in registry
            prev_crease_ids = list(state.active_crease_batter_ids)
            current_batters: dict[str, tuple[str, BatterStats]] = {}
            for b in reading.batters:
                rec = self.registry.register_or_update_batter(b, ts)
                current_batters[rec.player_id] = (rec.canonical_name, b)

            prev_active_bowler_id = state.active_bowler_id
            current_bowler: Optional[tuple[str, str, BowlerStats]] = None
            if reading.bowler is not None:
                brec = self.registry.register_or_update_bowler(reading.bowler, ts)
                current_bowler = (brec.player_id, brec.canonical_name, reading.bowler)
                state.active_bowler_id = brec.player_id

            reading_dismissal_type = parse_dismissal_subtype(reading.dismissal_text)
            on_strike_batter: Optional[tuple[str, str]] = None
            for pid_b, (nm_b, bst) in current_batters.items():
                if bst.on_strike:
                    on_strike_batter = (pid_b, nm_b)
                    break
            if on_strike_batter is None and len(current_batters) == 1:
                only_pid = next(iter(current_batters))
                on_strike_batter = (only_pid, current_batters[only_pid][0])

            # Detect team-level deltas (extras / team wickets)
            team_runs_delta = 0
            team_runs_jumped = False
            if reading.team_runs is not None:
                if state.team_runs is not None:
                    diff = reading.team_runs - state.team_runs
                    if 0 < diff <= 20:
                        team_runs_delta = diff
                    elif diff > 20:
                        team_runs_jumped = True
                state.team_runs = reading.team_runs

            team_wkts_delta = 0
            prev_team_wkts = state.team_wickets
            if reading.team_wickets is not None:
                if state.team_wickets is not None and reading.team_wickets > state.peak_team_wickets:
                    wdiff = reading.team_wickets - state.peak_team_wickets
                    if 0 < wdiff <= 2:
                        team_wkts_delta = wdiff
                if reading.team_wickets > state.peak_team_wickets:
                    state.peak_team_wickets = reading.team_wickets
                state.team_wickets = reading.team_wickets

            if reading.overs_balls is not None:
                state.overs_balls = reading.overs_balls

            over_number, over_ball = self._resolve_over_info(reading, state)
            legal_balls_delta = (
                (reading.overs_balls - prev_overs_balls)
                if (reading.overs_balls is not None and prev_overs_balls is not None)
                else None
            )

            # Track which batter holds the strike arrow (▸ / * / >) for dismissal disambiguation
            prev_striker_id = getattr(state, "last_on_strike_batter_id", None)
            if on_strike_batter is not None:
                state.last_on_strike_batter_id = on_strike_batter[0]

            # Identify dismissed batter:
            # 1. If a single-batter WICKET / dismissal card is shown (e.g. "CHARLIESCOTT lbw b POWLES WICKET"),
            #    the batter ON that card IS the dismissed batter — NOT their missing partner!
            # 2. Otherwise check which active crease batter was genuinely REMOVED from the scoreboard.
            is_single_dismissal_card = bool(
                len(current_batters) == 1
                and (
                    reading_dismissal_type is not None
                    or "wicket" in (reading.raw_text or "").lower()
                )
            )
            dismissed_batter: Optional[tuple[str, str]] = None
            if is_single_dismissal_card and (team_wkts_delta > 0 or reading_dismissal_type is not None):
                only_pid = next(iter(current_batters))
                dismissed_batter = (only_pid, current_batters[only_pid][0])
            elif team_wkts_delta > 0 and prev_crease_ids and current_batters:
                dismissed_batter = self._find_replaced_crease_batter(
                    prev_crease_ids=prev_crease_ids,
                    current_batter_ids=set(current_batters.keys()),
                    state=state,
                    reading=reading,
                    preferred_id=prev_striker_id,
                )
            elif team_wkts_delta > 0 and state.batters and current_batters and not prev_crease_ids:
                missing_ids = [
                    pid
                    for pid in state.batters
                    if pid not in current_batters
                    and pid not in state.dismissed_batter_ids
                    and not is_player_name_on_scoreboard(state.batters[pid].name, reading)
                ]
                if missing_ids:
                    mid = (
                        prev_striker_id
                        if prev_striker_id in missing_ids
                        else max(missing_ids, key=lambda k: state.batters[k].last_seen_ts)
                    )
                    dismissed_batter = (mid, state.batters[mid].name)

            # Retroactively resolve any recent pending/unresolved dismissals when the replacement batter appears
            if current_batters:
                self._resolve_delayed_dismissals(
                    state=state,
                    current_batter_ids=set(current_batters.keys()),
                    ts=ts,
                    dismissal_type=reading_dismissal_type,
                    dismissal_text=reading.dismissal_text,
                    reading=reading,
                )

            # 1. Batter event detection
            total_batter_runs_delta = 0
            total_batter_balls_delta = 0
            batter_event_emitted_this_reading = False
            for pid, (canon_name, bstats) in current_batters.items():
                prev_b = state.batters.get(pid)
                if prev_b is None:
                    init_runs = bstats.runs or 0
                    init_balls = bstats.balls or 0
                    state.batters[pid] = _BatterState(
                        player_id=pid,
                        name=canon_name,
                        runs=init_runs,
                        balls=init_balls,
                        fours=bstats.fours,
                        sixes=bstats.sixes,
                        last_seen_ts=ts,
                    )
                    # Emit PLAYER_ENTRY when a new batter enters the crease at 0 (0) during the match
                    if had_visible_reading and init_runs == 0 and init_balls == 0:
                        events.append(
                            self._make_event(
                                event_type=EventType.PLAYER_ENTRY,
                                category=HighlightCategory.BATTER,
                                primary_id=pid,
                                primary_name=canon_name,
                                secondary_id=current_bowler[0] if current_bowler else None,
                                secondary_name=current_bowler[1] if current_bowler else None,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype="player_entry",
                                description=f"{canon_name} enters the crease (0 runs, 0 balls)",
                                confidence=min(1.0, reading.confidence * 0.92),
                                after_summary={"runs": init_runs, "balls": init_balls},
                            )
                        )
                    # If a brand-new batter appears already on >0 runs mid-clip, don't fabricate fake runs
                    continue

                curr_runs = bstats.runs if bstats.runs is not None else prev_b.runs
                curr_balls = bstats.balls if bstats.balls is not None else prev_b.balls
                runs_delta = curr_runs - prev_b.runs
                balls_delta = curr_balls - prev_b.balls

                if runs_delta < 0 or runs_delta > 24 or balls_delta < 0 or balls_delta > 12:
                    # Likely OCR glitch or innings/break jump; resync forward jumps so later balls still detect
                    if 0 < runs_delta <= 24:
                        pass
                    else:
                        if runs_delta >= 0 and balls_delta >= 0:
                            prev_b.runs = curr_runs
                            prev_b.balls = curr_balls
                            if bstats.fours is not None:
                                prev_b.fours = bstats.fours
                            if bstats.sixes is not None:
                                prev_b.sixes = bstats.sixes
                        prev_b.last_seen_ts = ts
                        continue

                if runs_delta > 0:
                    total_batter_runs_delta += runs_delta
                    total_batter_balls_delta += max(0, balls_delta)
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
                        over_number=over_number,
                        over_ball=over_ball,
                    )
                    if ev is not None:
                        batter_event_emitted_this_reading = True
                        milestone_tags: list[str] = []
                        if prev_b.runs < 50 <= curr_runs < 100:
                            milestone_tags.append("HALF-CENTURY (50)")
                        if prev_b.runs < 100 <= curr_runs:
                            milestone_tags.append("CENTURY (100)")
                        elif prev_b.runs < 150 <= curr_runs < 200:
                            milestone_tags.append("150 RUNS")
                        elif prev_b.runs < 200 <= curr_runs:
                            milestone_tags.append("DOUBLE CENTURY (200)")
                        if milestone_tags:
                            ev.milestone_tags = milestone_tags
                            ev.label = build_event_label(
                                ev.event_type,
                                ev.event_subtype,
                                ev.runs_delta,
                                ev.dismissal_type,
                                milestone_tags=milestone_tags,
                                category=ev.category,
                            )
                        events.append(ev)

                    # Milestone events: Half-Century (50) and Century (100)
                    if prev_b.runs < 50 <= curr_runs < 100:
                        events.append(
                            self._make_event(
                                event_type=EventType.HALF_CENTURY,
                                category=HighlightCategory.BATTER,
                                primary_id=pid,
                                primary_name=canon_name,
                                secondary_id=current_bowler[0] if current_bowler else None,
                                secondary_name=current_bowler[1] if current_bowler else None,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype="half_century",
                                runs_delta=runs_delta,
                                balls_delta=max(0, balls_delta),
                                description=f"HALF-CENTURY (50) by {canon_name} — {curr_runs} ({curr_balls})",
                                confidence=min(1.0, reading.confidence * 0.98),
                                before_summary={"runs": prev_b.runs, "balls": prev_b.balls},
                                after_summary={"runs": curr_runs, "balls": curr_balls},
                            )
                        )
                    if prev_b.runs < 100 <= curr_runs:
                        events.append(
                            self._make_event(
                                event_type=EventType.CENTURY,
                                category=HighlightCategory.BATTER,
                                primary_id=pid,
                                primary_name=canon_name,
                                secondary_id=current_bowler[0] if current_bowler else None,
                                secondary_name=current_bowler[1] if current_bowler else None,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype="century",
                                runs_delta=runs_delta,
                                balls_delta=max(0, balls_delta),
                                description=f"CENTURY (100) by {canon_name} — {curr_runs} ({curr_balls})",
                                confidence=min(1.0, reading.confidence * 0.98),
                                before_summary={"runs": prev_b.runs, "balls": prev_b.balls},
                                after_summary={"runs": curr_runs, "balls": curr_balls},
                            )
                        )
                    if prev_b.runs < 150 <= curr_runs < 200:
                        events.append(
                            self._make_event(
                                event_type=EventType.MILESTONE,
                                category=HighlightCategory.BATTER,
                                primary_id=pid,
                                primary_name=canon_name,
                                secondary_id=current_bowler[0] if current_bowler else None,
                                secondary_name=current_bowler[1] if current_bowler else None,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype="150_milestone",
                                runs_delta=runs_delta,
                                balls_delta=max(0, balls_delta),
                                description=f"150 RUNS by {canon_name} — {curr_runs} ({curr_balls})",
                                confidence=min(1.0, reading.confidence * 0.98),
                                before_summary={"runs": prev_b.runs, "balls": prev_b.balls},
                                after_summary={"runs": curr_runs, "balls": curr_balls},
                            )
                        )
                    if prev_b.runs < 200 <= curr_runs:
                        events.append(
                            self._make_event(
                                event_type=EventType.MILESTONE,
                                category=HighlightCategory.BATTER,
                                primary_id=pid,
                                primary_name=canon_name,
                                secondary_id=current_bowler[0] if current_bowler else None,
                                secondary_name=current_bowler[1] if current_bowler else None,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype="200_milestone",
                                runs_delta=runs_delta,
                                balls_delta=max(0, balls_delta),
                                description=f"DOUBLE CENTURY (200) by {canon_name} — {curr_runs} ({curr_balls})",
                                confidence=min(1.0, reading.confidence * 0.98),
                                before_summary={"runs": prev_b.runs, "balls": prev_b.balls},
                                after_summary={"runs": curr_runs, "balls": curr_balls},
                            )
                        )
                elif balls_delta > 0 and self.config.include_dot_balls:
                    total_batter_balls_delta += balls_delta
                    batter_event_emitted_this_reading = True
                    events.append(
                        self._make_event(
                            event_type=EventType.BALL_FACED,
                            category=HighlightCategory.BATTER,
                            primary_id=pid,
                            primary_name=canon_name,
                            secondary_id=current_bowler[0] if current_bowler else None,
                            secondary_name=current_bowler[1] if current_bowler else None,
                            ts=ts,
                            over_number=over_number,
                            over_ball=over_ball,
                            event_subtype="dot_ball",
                            runs_delta=0,
                            balls_delta=balls_delta,
                            description=f"{canon_name} dot ball (0 runs, {balls_delta} ball)",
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

            # Reconcile lagged batter catches against recent pending team-only extras
            # (Never cancel during a large scoreboard time-jump where raw team score delta was > 20!)
            if total_batter_runs_delta > 0 and team_runs_delta == 0 and not team_runs_jumped and state.pending_team_extras:
                remaining_to_match = total_batter_runs_delta
                kept_extras: list[_PendingTeamExtras] = []
                for pex in state.pending_team_extras:
                    if remaining_to_match > 0 and ts - pex.timestamp_sec <= 35.0 and pex.runs_delta <= remaining_to_match:
                        remaining_to_match -= pex.runs_delta
                        continue
                    kept_extras.append(pex)
                state.pending_team_extras = kept_extras

            # Check Extras (only when team score rises without batter run increments)
            bowler_runs_delta_hint = 0
            bowler_balls_delta_hint: Optional[int] = None
            if current_bowler is not None:
                prev_bow_hint = state.bowlers.get(current_bowler[0])
                if prev_bow_hint is not None:
                    if current_bowler[2].runs_conceded is not None and current_bowler[2].runs_conceded <= 250:
                        bowler_runs_delta_hint = max(0, current_bowler[2].runs_conceded - prev_bow_hint.runs_conceded)
                    if current_bowler[2].overs_balls is not None:
                        bowler_balls_delta_hint = current_bowler[2].overs_balls - prev_bow_hint.overs_balls

            # Check Extras:
            # Case A: team score rises without batter run increments (wide, no-ball, bye, leg-bye)
            # Case B: batter scored runs AND team score rose by MORE (e.g. no-ball + 4 -> team +5, batter +4!)
            # Guard: never invent bogus WIDE/EXTRAS on frames where batter rows disappeared or delta > 5
            # without an explicit OCR keyword (e.g. a missed SIX or garbled batter name).
            unexplained_team_runs = team_runs_delta - total_batter_runs_delta
            raw_text_val = reading.raw_text or ""
            explicit_extra_cue = bool(
                _WIDE_RE.search(raw_text_val)
                or _NO_BALL_RE.search(raw_text_val)
                or _LEG_BYE_RE.search(raw_text_val)
                or _BYE_RE.search(raw_text_val)
            )
            has_reliable_batters = len(current_batters) > 0
            if (
                0 < team_runs_delta <= 8
                and total_batter_runs_delta == 0
                and team_wkts_delta == 0
                and (explicit_extra_cue or (has_reliable_batters and team_runs_delta <= 5))
            ):
                if current_bowler is not None or explicit_extra_cue:
                    legal_delta = bowler_balls_delta_hint if bowler_balls_delta_hint is not None else (legal_balls_delta or total_batter_balls_delta)
                    if _WIDE_RE.search(raw_text_val):
                        extra_sub = "wide"
                        extra_label = f"Wide +{team_runs_delta}"
                    elif _NO_BALL_RE.search(raw_text_val):
                        extra_sub = "no_ball"
                        extra_label = f"No-ball +{team_runs_delta}"
                    elif _LEG_BYE_RE.search(raw_text_val):
                        extra_sub = "leg_bye"
                        extra_label = f"Leg bye +{team_runs_delta}"
                    elif _BYE_RE.search(raw_text_val):
                        extra_sub = "bye"
                        extra_label = f"Bye +{team_runs_delta}"
                    elif legal_delta == 0 and (bowler_runs_delta_hint > 0 or total_batter_balls_delta == 0):
                        extra_sub = "wide"
                        extra_label = f"Wide / No-ball +{team_runs_delta} extra"
                    elif bowler_runs_delta_hint == 0 and legal_delta > 0:
                        extra_sub = "bye_or_leg_bye"
                        extra_label = f"Bye / Leg bye +{team_runs_delta} runs"
                    else:
                        extra_sub = "extras"
                        extra_label = f"Extras +{team_runs_delta} runs (not credited to batter)"

                    ev_pid = current_bowler[0] if current_bowler is not None else "team_extras"
                    ev_pname = current_bowler[1] if current_bowler is not None else (reading.team_name or "Bowling Team")
                    ex_ev = self._make_event(
                        event_type=EventType.EXTRAS,
                        category=HighlightCategory.BOWLER,
                        primary_id=ev_pid,
                        primary_name=ev_pname,
                        secondary_id=on_strike_batter[0] if on_strike_batter else None,
                        secondary_name=on_strike_batter[1] if on_strike_batter else None,
                        ts=ts,
                        over_number=over_number,
                        over_ball=over_ball,
                        event_subtype=extra_sub,
                        runs_delta=team_runs_delta,
                        description=extra_label,
                        confidence=min(1.0, reading.confidence * 0.85),
                        before_summary={"team_runs": (state.team_runs or 0) - team_runs_delta},
                        after_summary={"team_runs": state.team_runs},
                    )
                    confirmed_by_bowler = bowler_runs_delta_hint > 0 and legal_delta == 0 and team_runs_delta <= 5
                    if explicit_extra_cue or confirmed_by_bowler:
                        events.append(ex_ev)
                    else:
                        state.pending_team_extras.append(
                            _PendingTeamExtras(timestamp_sec=ts, runs_delta=team_runs_delta, event=ex_ev)
                        )
            elif (
                total_batter_runs_delta > 0
                and 1 <= unexplained_team_runs <= 2
                and (legal_balls_delta == 0 or _NO_BALL_RE.search(reading.raw_text or "") or _WIDE_RE.search(reading.raw_text or ""))
                and team_wkts_delta == 0
            ):
                extra_sub = "wide" if _WIDE_RE.search(reading.raw_text or "") else "no_ball"
                ev_pid = current_bowler[0] if current_bowler is not None else "team_extras"
                ev_pname = current_bowler[1] if current_bowler is not None else (reading.team_name or "Bowling Team")
                events.append(
                    self._make_event(
                        event_type=EventType.EXTRAS,
                        category=HighlightCategory.BOWLER,
                        primary_id=ev_pid,
                        primary_name=ev_pname,
                        secondary_id=on_strike_batter[0] if on_strike_batter else None,
                        secondary_name=on_strike_batter[1] if on_strike_batter else None,
                        ts=ts,
                        over_number=over_number,
                        over_ball=over_ball,
                        event_subtype=extra_sub,
                        runs_delta=unexplained_team_runs,
                        description=(
                            f"{'Wide' if extra_sub == 'wide' else 'No-ball'} (+{unexplained_team_runs} extra) "
                            f"alongside +{total_batter_runs_delta} batter run(s)"
                        ),
                        confidence=min(1.0, reading.confidence * 0.85),
                    )
                )

            # 2. Bowler event detection
            bowler_wicket_credited_now = False
            if current_bowler is not None:
                bpid, bname, bow_stats = current_bowler
                curr_oballs = bow_stats.overs_balls if bow_stats.overs_balls is not None else 0
                curr_bruns = bow_stats.runs_conceded if (bow_stats.runs_conceded is not None and bow_stats.runs_conceded <= 250) else 0
                curr_bwkts = bow_stats.wickets if (bow_stats.wickets is not None and bow_stats.wickets <= 10) else 0
                curr_bmaidens = bow_stats.maidens
                prev_bow = state.bowlers.get(bpid)

                if prev_bow is None:
                    over_floor = (curr_oballs // 6) * 6 if (curr_oballs % 6 != 0) else curr_oballs
                    state.bowlers[bpid] = _BowlerState(
                        player_id=bpid,
                        name=bname,
                        overs_balls=curr_oballs,
                        runs_conceded=curr_bruns,
                        wickets=curr_bwkts,
                        maidens=curr_bmaidens,
                        over_start_runs=curr_bruns,
                        over_start_balls=over_floor,
                        over_start_wickets=curr_bwkts,
                        over_start_ts=ts if (curr_oballs % 6 != 0) else None,
                        last_seen_ts=ts,
                        last_active_ts=ts,
                        last_over_number=over_number,
                        last_over_ball=over_ball,
                    )
                else:
                    switched_from_other_bowler = bool(
                        prev_active_bowler_id is not None and prev_active_bowler_id != bpid
                    )
                    w_delta = curr_bwkts - prev_bow.wickets if bow_stats.wickets is not None else 0
                    r_delta = curr_bruns - prev_bow.runs_conceded if bow_stats.runs_conceded is not None else 0
                    o_delta = curr_oballs - prev_bow.overs_balls if bow_stats.overs_balls is not None else 0
                    m_delta = (
                        (curr_bmaidens - prev_bow.maidens)
                        if (curr_bmaidens is not None and prev_bow.maidens is not None)
                        else 0
                    )

                    # Latch the start timestamp of a new over on the first active ball (.1 - .5)
                    if bow_stats.overs_balls is not None and curr_oballs >= prev_bow.overs_balls and curr_oballs % 6 != 0:
                        curr_over_floor = (curr_oballs // 6) * 6
                        if curr_over_floor > prev_bow.over_start_balls:
                            # If an entire over was skipped without seeing .0, resync baselines safely
                            if curr_over_floor - prev_bow.over_start_balls >= 6:
                                prev_bow.over_start_balls = curr_over_floor
                                prev_bow.over_start_runs = curr_bruns
                                prev_bow.over_start_wickets = curr_bwkts
                            prev_bow.over_start_ts = ts
                        elif prev_bow.over_start_ts is None:
                            prev_bow.over_start_ts = ts

                    if 0 < w_delta <= 2:
                        bowler_wicket_credited_now = True
                        # Resolve any pending team wicket within reconciliation window
                        sec_id = dismissed_batter[0] if dismissed_batter else None
                        sec_name = dismissed_batter[1] if dismissed_batter else None
                        dis_type = reading_dismissal_type
                        if state.pending_team_wickets:
                            pending = state.pending_team_wickets.pop(0)
                            if sec_id is None and pending.dismissed_batter_id:
                                sec_id = pending.dismissed_batter_id
                                sec_name = pending.dismissed_batter_name
                            if dis_type is None:
                                dis_type = pending.dismissal_type

                        if sec_id is not None:
                            state.dismissed_batter_ids.add(sec_id)
                            brec_dis = self.registry.get_record(sec_id)
                            if brec_dis is not None:
                                brec_dis.is_dismissed = True
                                brec_dis.dismissed_at_sec = ts
                                brec_dis.dismissal_type = dis_type or "wicket"

                        w_ev = self._make_event(
                            event_type=EventType.WICKET,
                            category=HighlightCategory.BOWLER,
                            primary_id=bpid,
                            primary_name=bname,
                            secondary_id=sec_id,
                            secondary_name=sec_name,
                            ts=ts,
                            over_number=over_number,
                            over_ball=over_ball,
                            event_subtype=dis_type or "bowler_wicket",
                            dismissal_type=dis_type or "wicket",
                            wickets_delta=w_delta,
                            runs_delta=max(0, r_delta),
                            balls_delta=max(0, o_delta),
                            description=(
                                f"Wicket ({dis_type.upper()}) by {bname}" if dis_type else f"Wicket by {bname}"
                            )
                            + (f" (batter {sec_name} out)" if sec_name else ""),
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
                        events.append(w_ev)
                        if sec_id is None and prev_crease_ids:
                            state.unresolved_dismissals.append(
                                _UnresolvedDismissal(
                                    event=w_ev,
                                    timestamp_sec=ts,
                                    prev_crease_ids=list(prev_crease_ids),
                                )
                            )
                        if curr_bwkts in (3, 4, 5) and prev_bow.wickets < curr_bwkts:
                            events.append(
                                self._make_event(
                                    event_type=EventType.MILESTONE,
                                    category=HighlightCategory.BOWLER,
                                    primary_id=bpid,
                                    primary_name=bname,
                                    ts=ts,
                                    over_number=over_number,
                                    over_ball=over_ball,
                                    event_subtype=f"{curr_bwkts}w_milestone",
                                    wickets_delta=w_delta,
                                    description=f"{bname} reaches {curr_bwkts} wickets",
                                    confidence=min(1.0, reading.confidence * 0.92),
                                )
                            )

                    # Maiden over detection (strictly validates exactly 6 legal balls & 0 runs)
                    maiden_detected = False
                    if m_delta == 1:
                        maiden_detected = True
                    elif (
                        o_delta > 0
                        and curr_oballs > prev_bow.overs_balls
                        and curr_oballs % 6 == 0
                        and (curr_oballs - prev_bow.over_start_balls) == 6
                        and (curr_bruns - prev_bow.over_start_runs) == 0
                    ):
                        maiden_detected = True

                    if maiden_detected:
                        # If the scoreboard just switched from ANOTHER bowler (or after an over gap > 90s),
                        # this bowler's maiden actually finished earlier — back-anchor to their real over end!
                        gap_sec = ts - prev_bow.last_active_ts if prev_bow.last_active_ts > 0 else 0.0
                        is_back_anchored = bool(
                            prev_bow.last_active_ts > 0
                            and (switched_from_other_bowler or gap_sec > 90.0)
                        )
                        maiden_end_ts = prev_bow.last_active_ts if is_back_anchored else ts
                        over_wkts = max(0, curr_bwkts - prev_bow.over_start_wickets)
                        is_wicket_maiden = over_wkts > 0
                        m_subtype = "wicket_maiden" if is_wicket_maiden else "maiden_over"
                        m_over_num = (
                            prev_bow.last_over_number
                            if (is_back_anchored and prev_bow.last_over_number is not None)
                            else over_number
                        )
                        m_over_ball = (
                            f"{m_over_num}.0"
                            if (is_back_anchored and m_over_num is not None)
                            else over_ball
                        )
                        m_desc = (
                            f"Wicket maiden ({over_wkts}W-0R) completed by {bname}"
                            if is_wicket_maiden
                            else f"Maiden over (0R) completed by {bname}"
                        )
                        events.append(
                            self._make_event(
                                event_type=EventType.MAIDEN_OVER,
                                category=HighlightCategory.BOWLER,
                                primary_id=bpid,
                                primary_name=bname,
                                ts=maiden_end_ts,
                                over_number=m_over_num,
                                over_ball=m_over_ball,
                                event_subtype=m_subtype,
                                balls_delta=6,
                                wickets_delta=over_wkts,
                                description=m_desc,
                                confidence=min(1.0, reading.confidence * 0.9),
                                before_summary={
                                    "overs_balls": prev_bow.over_start_balls,
                                    "runs": prev_bow.over_start_runs,
                                    "wickets": prev_bow.over_start_wickets,
                                },
                                after_summary={
                                    "overs_balls": curr_oballs,
                                    "runs": curr_bruns,
                                    "wickets": curr_bwkts,
                                    "over_wickets": over_wkts,
                                },
                            )
                        )
                    elif (
                        o_delta > 0
                        and curr_oballs > prev_bow.overs_balls
                        and curr_oballs % 6 == 0
                        and not switched_from_other_bowler
                    ):
                        events.append(
                            self._make_event(
                                event_type=EventType.OVER_COMPLETED,
                                category=HighlightCategory.BOWLER,
                                primary_id=bpid,
                                primary_name=bname,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype="over_completed",
                                balls_delta=o_delta,
                                runs_delta=max(0, r_delta),
                                description=f"Over completed by {bname}",
                                confidence=min(1.0, reading.confidence * 0.85),
                            )
                        )

                    # Ensure EVERY ball of the bowler's over is captured even when batter card didn't emit an event
                    # (Never emit a bogus ball on a pre-loaded incoming-bowler break frame at .0!)
                    gap_since_active = ts - prev_bow.last_active_ts if prev_bow.last_active_ts > 0 else 0.0
                    is_preloaded_bowler_break = bool(
                        curr_oballs % 6 == 0 and (switched_from_other_bowler or gap_since_active > 90.0)
                    )
                    if (
                        not is_preloaded_bowler_break
                        and o_delta > 0
                        and w_delta == 0
                        and team_wkts_delta == 0
                        and not batter_event_emitted_this_reading
                        and team_runs_delta == 0
                        and self.config.include_dot_balls
                    ):
                        events.append(
                            self._make_event(
                                event_type=EventType.BALL_FACED,
                                category=HighlightCategory.BOWLER,
                                primary_id=bpid,
                                primary_name=bname,
                                secondary_id=on_strike_batter[0] if on_strike_batter else None,
                                secondary_name=on_strike_batter[1] if on_strike_batter else None,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype="dot_ball",
                                runs_delta=0,
                                balls_delta=o_delta,
                                description=f"Dot ball bowled by {bname}",
                                confidence=min(1.0, reading.confidence * 0.88),
                                before_summary={"overs_balls": prev_bow.overs_balls, "runs_conceded": prev_bow.runs_conceded},
                                after_summary={"overs_balls": curr_oballs, "runs_conceded": curr_bruns},
                            )
                        )
                    elif (
                        not is_preloaded_bowler_break
                        and 0 < r_delta <= 6
                        and o_delta > 0
                        and w_delta == 0
                        and team_wkts_delta == 0
                        and not batter_event_emitted_this_reading
                        and total_batter_runs_delta == 0
                        and not state.pending_team_extras
                    ):
                        bow_ev_type = (
                            EventType.FOUR if r_delta == 4 else (EventType.SIX if r_delta == 6 else EventType.RUNS)
                        )
                        bow_sub = {1: "single", 2: "double", 3: "triple", 4: "four", 6: "six"}.get(r_delta, f"runs_{r_delta}")
                        events.append(
                            self._make_event(
                                event_type=bow_ev_type,
                                category=HighlightCategory.BOWLER,
                                primary_id=bpid,
                                primary_name=bname,
                                secondary_id=on_strike_batter[0] if on_strike_batter else None,
                                secondary_name=on_strike_batter[1] if on_strike_batter else None,
                                ts=ts,
                                over_number=over_number,
                                over_ball=over_ball,
                                event_subtype=bow_sub,
                                runs_delta=r_delta,
                                balls_delta=o_delta,
                                description=f"{bname} concedes +{r_delta} run(s)",
                                confidence=min(1.0, reading.confidence * 0.84),
                                before_summary={"overs_balls": prev_bow.overs_balls, "runs_conceded": prev_bow.runs_conceded},
                                after_summary={"overs_balls": curr_oballs, "runs_conceded": curr_bruns},
                            )
                        )

                    # Track the true end of this bowler's active over BEFORE mutating prev_bow
                    # (ignore incoming-bowler pre-load breaks and impossible run spikes > team_runs or +24/ball!)
                    impossible_team_runs = (
                        reading.team_runs is not None and curr_bruns > reading.team_runs + 2
                    )
                    has_sane_runs = (
                        bow_stats.runs_conceded is None
                        or (not impossible_team_runs and (0 <= r_delta <= 24 or prev_bow.runs_conceded > (reading.team_runs or 9999)))
                    )
                    is_active_ball = bool(
                        not is_preloaded_bowler_break
                        and bow_stats.overs_balls is not None
                        and curr_oballs >= prev_bow.overs_balls
                        and has_sane_runs
                        and (curr_oballs % 6 != 0 or (prev_bow.last_active_ts > 0 and gap_since_active <= 90.0))
                    )
                    if is_active_ball:
                        prev_bow.last_active_ts = ts
                        if over_number is not None and (
                            prev_bow.last_over_number is None
                            or abs(over_number - prev_bow.last_over_number) <= 20
                        ):
                            prev_bow.last_over_number = over_number
                            prev_bow.last_over_ball = over_ball

                    if curr_oballs > prev_bow.overs_balls and curr_oballs % 6 == 0:
                        prev_bow.over_start_balls = curr_oballs
                        prev_bow.over_start_runs = curr_bruns
                        prev_bow.over_start_wickets = curr_bwkts
                        prev_bow.over_start_ts = None

                    if bow_stats.overs_balls is not None and curr_oballs >= prev_bow.overs_balls:
                        prev_bow.overs_balls = curr_oballs
                    if (
                        bow_stats.runs_conceded is not None
                        and not impossible_team_runs
                        and curr_bruns >= prev_bow.runs_conceded
                        and (curr_bruns - prev_bow.runs_conceded <= 36)
                    ):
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
                        over_number=over_number,
                        over_ball=over_ball,
                        dismissal_type=reading_dismissal_type,
                        prev_crease_ids=list(prev_crease_ids),
                    )
                )

            # Update active crease batter pair (keep up to 2 most recent visible batters)
            # Do NOT overwrite the active crease pair with a single-batter WICKET card!
            if len(current_batters) >= 2:
                state.active_crease_batter_ids = list(current_batters.keys())[:2]
            elif len(current_batters) == 1 and not is_single_dismissal_card:
                only_id = next(iter(current_batters.keys()))
                if not prev_crease_ids:
                    state.active_crease_batter_ids = [only_id]
                elif only_id in prev_crease_ids:
                    # Keep previous pair only if no wicket just happened
                    if team_wkts_delta > 0 or bowler_wicket_credited_now:
                        state.active_crease_batter_ids = [only_id]
                    else:
                        state.active_crease_batter_ids = list(prev_crease_ids)
                else:
                    kept = [p for p in prev_crease_ids if p not in state.dismissed_batter_ids][:1]
                    state.active_crease_batter_ids = [only_id] + kept

            had_visible_reading = True

        # End of video: flush remaining pending team wickets & extras
        self._flush_expired_pending_wickets(state, float("inf"), events)
        self._flush_expired_pending_extras(state, float("inf"), events)
        deduped = self._deduplicate_events(events)

        # 10-minute post-wicket verification: if a supposedly dismissed batter REAPPEARS
        # in the batting rows within dismissal_confirm_window_sec (default 600s), the wicket
        # belonged to their partner — REVOKE the false dismissal immediately!
        self._verify_dismissals_against_reappearances(deduped, readings)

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
            # Sync stats from the glitch-filtered tracker state so isolated spikes never stick
            bst = state.batters.get(rec.player_id)
            if bst is not None:
                rec.latest_runs = bst.runs
                rec.latest_balls = bst.balls
            bwst = state.bowlers.get(rec.player_id)
            if bwst is not None:
                rec.latest_runs_conceded = bwst.runs_conceded
                rec.latest_wickets = bwst.wickets
                if bwst.overs_balls > 0:
                    rec.latest_overs = round((bwst.overs_balls // 6) + (bwst.overs_balls % 6) / 10.0, 1)

        return deduped

    @staticmethod
    def _flush_expired_pending_extras(
        state: MatchTrackerState,
        current_ts: float,
        events: list[CricketEvent],
    ) -> None:
        remaining: list[_PendingTeamExtras] = []
        for pex in state.pending_team_extras:
            if current_ts - pex.timestamp_sec >= 12.0:
                events.append(pex.event)
            else:
                remaining.append(pex)
        state.pending_team_extras = remaining

    @staticmethod
    def _resolve_over_info(
        reading: ScoreboardReading,
        state: MatchTrackerState,
    ) -> tuple[Optional[int], Optional[str]]:
        ob = reading.overs_balls if reading.overs_balls is not None else state.overs_balls
        if ob is not None:
            if ob <= 0:
                return 1, "0.0"
            return ((ob - 1) // 6) + 1, f"{ob // 6}.{ob % 6}"
        if reading.overs is not None:
            completed = int(reading.overs)
            balls = max(0, min(5, int(round((reading.overs - completed) * 10))))
            total_b = completed * 6 + balls
            if total_b <= 0:
                return 1, "0.0"
            return ((total_b - 1) // 6) + 1, f"{total_b // 6}.{total_b % 6}"
        return None, None

    def _verify_dismissals_against_reappearances(
        self,
        events: list[CricketEvent],
        readings: Sequence[ScoreboardReading],
    ) -> None:
        """Revoke any false dismissal if the batter reappears batting within dismissal_confirm_window_sec."""
        confirm_win = max(60.0, float(getattr(self.config, "dismissal_confirm_window_sec", 60.0)))
        grace_sec = min(45.0, confirm_win * 0.5)  # Allow lingering greyed-out card before new batter enters
        # Precompute batting appearances (player_id -> sorted timestamps)
        appearances: dict[str, list[float]] = {}
        for r in readings:
            if not r.scoreboard_visible:
                continue
            for b in r.batters:
                pid = self.registry.resolve_player_id(b.name)
                if pid:
                    appearances.setdefault(pid, []).append(r.timestamp_sec)

        for ev in events:
            if ev.event_type == EventType.WICKET and ev.secondary_player_id:
                dis_pid = ev.secondary_player_id
                later = [
                    t
                    for t in appearances.get(dis_pid, [])
                    if (ev.scoreboard_change_ts + grace_sec) < t <= (ev.scoreboard_change_ts + confirm_win)
                ]
                if later:
                    # False attribution! This batter continued batting after the wicket.
                    rec_false = self.registry.get_record(dis_pid)
                    if rec_false is not None and rec_false.dismissed_at_sec == ev.scoreboard_change_ts:
                        rec_false.is_dismissed = False
                        rec_false.dismissed_at_sec = None
                        rec_false.dismissal_type = None
                    # Try to find the crease partner who actually left (present right before, gone right after)
                    ev_ts = ev.scoreboard_change_ts
                    before_ids = {
                        pid
                        for pid, ts_list in appearances.items()
                        if pid != dis_pid and any((ev_ts - 90.0) <= t <= ev_ts for t in ts_list)
                    }
                    after_ids = {
                        pid
                        for pid, ts_list in appearances.items()
                        if pid != dis_pid and any((ev_ts + 30.0) <= t <= (ev_ts + confirm_win) for t in ts_list)
                    }
                    gone_partners = [pid for pid in before_ids if pid not in after_ids]
                    if len(gone_partners) == 1:
                        real_pid = gone_partners[0]
                        real_rec = self.registry.get_record(real_pid)
                        real_name = real_rec.canonical_name if real_rec else real_pid
                        ev.secondary_player_id = real_pid
                        ev.secondary_player_name = real_name
                        ev.description = f"Wicket by {ev.primary_player_name} (batter {real_name} out)"
                        if real_rec is not None:
                            real_rec.is_dismissed = True
                            real_rec.dismissed_at_sec = ev_ts
                            real_rec.dismissal_type = ev.dismissal_type or "wicket"
                    else:
                        ev.secondary_player_id = None
                        ev.secondary_player_name = None
                        ev.needs_review = True
                        ev.review_reason = "Original batter reappeared within confirmation window"
            elif ev.event_type == EventType.RUN_OUT and ev.primary_player_id and ev.primary_player_id != "unknown":
                dis_pid = ev.primary_player_id
                later = [
                    t
                    for t in appearances.get(dis_pid, [])
                    if (ev.scoreboard_change_ts + grace_sec) < t <= (ev.scoreboard_change_ts + confirm_win)
                ]
                if later:
                    rec_false = self.registry.get_record(dis_pid)
                    if rec_false is not None and rec_false.dismissed_at_sec == ev.scoreboard_change_ts:
                        rec_false.is_dismissed = False
                        rec_false.dismissed_at_sec = None
                        rec_false.dismissal_type = None
                    ev.primary_player_id = ev.secondary_player_id or "unknown"
                    ev.primary_player_name = ev.secondary_player_name or "Unknown Batter"
                    ev.needs_review = True
                    ev.review_reason = "Batter reappeared within confirmation window"

    @staticmethod
    def _find_replaced_crease_batter(
        prev_crease_ids: Sequence[str],
        current_batter_ids: set[str],
        state: MatchTrackerState,
        reading: Optional[ScoreboardReading] = None,
        preferred_id: Optional[str] = None,
    ) -> Optional[tuple[str, str]]:
        # Never declare a batter replaced if their name is still present anywhere on the scoreboard!
        missing = [
            pid
            for pid in prev_crease_ids
            if pid not in current_batter_ids
            and pid not in state.dismissed_batter_ids
            and pid in state.batters
            and not (reading is not None and is_player_name_on_scoreboard(state.batters[pid].name, reading))
        ]
        if len(missing) == 1:
            mid = missing[0]
            return (mid, state.batters[mid].name)
        if len(missing) > 1:
            # Prefer the batter holding the strike arrow (▸ / * / >) if known!
            mid = (
                preferred_id
                if preferred_id in missing
                else max(missing, key=lambda k: state.batters[k].last_seen_ts)
            )
            return (mid, state.batters[mid].name)
        return None

    def _resolve_delayed_dismissals(
        self,
        state: MatchTrackerState,
        current_batter_ids: set[str],
        ts: float,
        dismissal_type: Optional[str],
        dismissal_text: Optional[str],
        reading: Optional[ScoreboardReading] = None,
    ) -> None:
        # 1. Update pending team wickets that didn't yet know who got out
        for pending in state.pending_team_wickets:
            if dismissal_type and not pending.dismissal_type:
                pending.dismissal_type = dismissal_type
            if pending.dismissed_batter_id is None and ts - pending.timestamp_sec <= 25.0:
                if pending.prev_crease_ids:
                    found = self._find_replaced_crease_batter(
                        pending.prev_crease_ids, current_batter_ids, state, reading=reading
                    )
                    if found:
                        pending.dismissed_batter_id, pending.dismissed_batter_name = found

        # 2. Update already-emitted wicket/run-out events waiting for batter replacement or dismissal text
        kept: list[_UnresolvedDismissal] = []
        for item in state.unresolved_dismissals:
            ev = item.event
            if ts - item.timestamp_sec > 25.0:
                continue
            resolved = False
            if dismissal_type and ev.event_type == EventType.WICKET and (not ev.dismissal_type or ev.dismissal_type == "wicket"):
                ev.dismissal_type = dismissal_type
                ev.event_subtype = dismissal_type
                ev.label = build_event_label(
                    ev.event_type, ev.event_subtype, ev.runs_delta, ev.dismissal_type, ev.milestone_tags, ev.category
                )
            found = self._find_replaced_crease_batter(
                item.prev_crease_ids, current_batter_ids, state, reading=reading
            )
            if found:
                did, dname = found
                state.dismissed_batter_ids.add(did)
                brec_dis = self.registry.get_record(did)
                if brec_dis is not None:
                    brec_dis.is_dismissed = True
                    brec_dis.dismissed_at_sec = ev.scoreboard_change_ts
                    brec_dis.dismissal_type = ev.dismissal_type or ("run_out" if ev.event_type == EventType.RUN_OUT else "wicket")
                if ev.event_type == EventType.WICKET:
                    ev.secondary_player_id = did
                    ev.secondary_player_name = dname
                    if dname not in ev.involved_players:
                        ev.involved_players.append(dname)
                    dis_lbl = (ev.dismissal_type or "wicket").upper()
                    ev.description = f"Wicket ({dis_lbl}) by {ev.primary_player_name} (batter {dname} out)"
                    ev.needs_review = False
                    ev.review_reason = None
                    resolved = True
                elif ev.event_type == EventType.RUN_OUT:
                    ev.primary_player_id = did
                    ev.primary_player_name = dname
                    ev.involved_players = [dname] + (
                        [ev.secondary_player_name] if ev.secondary_player_name else []
                    )
                    ev.description = f"Run-out — {dname} out (not credited as bowler wicket)"
                    ev.needs_review = False
                    ev.review_reason = None
                    resolved = True
            if not resolved:
                kept.append(item)
        state.unresolved_dismissals = kept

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
                if pending.dismissed_batter_id:
                    state.dismissed_batter_ids.add(pending.dismissed_batter_id)
                    brec_dis = self.registry.get_record(pending.dismissed_batter_id)
                    if brec_dis is not None:
                        brec_dis.is_dismissed = True
                        brec_dis.dismissed_at_sec = pending.timestamp_sec
                        brec_dis.dismissal_type = "run_out"
                ro_ev = self._make_event(
                    event_type=EventType.RUN_OUT,
                    category=HighlightCategory.BATTER,
                    primary_id=p_id,
                    primary_name=p_name,
                    secondary_id=pending.active_bowler_id if pending.dismissed_batter_id else None,
                    secondary_name=pending.active_bowler_name if pending.dismissed_batter_id else None,
                    ts=pending.timestamp_sec,
                    over_number=pending.over_number,
                    over_ball=pending.over_ball,
                    event_subtype="run_out",
                    dismissal_type="run_out",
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
                events.append(ro_ev)
                if pending.dismissed_batter_id is None and pending.prev_crease_ids:
                    state.unresolved_dismissals.append(
                        _UnresolvedDismissal(
                            event=ro_ev,
                            timestamp_sec=pending.timestamp_sec,
                            prev_crease_ids=list(pending.prev_crease_ids),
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
        over_number: Optional[int] = None,
        over_ball: Optional[str] = None,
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
        event_subtype: Optional[str] = None

        if runs_delta == 6:
            if sixes_delta is not None:
                is_boundary_confirmed = sixes_delta >= 1
                if not is_boundary_confirmed:
                    # +6 without sixes column incrementing (e.g. 2 + 4 overthrows)
                    event_type = EventType.RUNS
                    event_subtype = "overthrows_6"
                    desc = f"{name} +{runs_delta} runs (no six recorded in 6s column; possible running/overthrows)"
                    needs_review = True
                    review_reason = "Score +6 without 6s count increment"
                    conf *= 0.8
                else:
                    event_type = EventType.SIX
                    event_subtype = "six"
                    desc = f"SIX by {name} (+6 runs)"
                    conf = min(1.0, conf * 1.05)
            else:
                event_type = EventType.SIX
                event_subtype = "six"
                desc = f"SIX by {name} (+6 runs)"
        elif runs_delta == 4:
            if fours_delta is not None:
                is_boundary_confirmed = fours_delta >= 1
                if not is_boundary_confirmed:
                    event_type = EventType.RUNS
                    event_subtype = "overthrows_4"
                    desc = f"{name} +{runs_delta} runs (no four recorded in 4s column; possible all-run 4 or overthrows)"
                    needs_review = True
                    review_reason = "Score +4 without 4s count increment"
                    conf *= 0.8
                else:
                    event_type = EventType.FOUR
                    event_subtype = "four"
                    desc = f"FOUR by {name} (+4 runs)"
                    conf = min(1.0, conf * 1.05)
            else:
                event_type = EventType.FOUR
                event_subtype = "four"
                desc = f"FOUR by {name} (+4 runs)"
        else:
            if not self.config.include_singles_twos_threes and runs_delta in (1, 2, 3):
                return None
            event_type = EventType.RUNS
            event_subtype = {1: "single", 2: "double", 3: "triple"}.get(runs_delta, f"runs_{runs_delta}")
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
            over_number=over_number,
            over_ball=over_ball,
            event_subtype=event_subtype,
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
        over_number: Optional[int] = None,
        over_ball: Optional[str] = None,
        event_subtype: Optional[str] = None,
        dismissal_type: Optional[str] = None,
        milestone_tags: Optional[list[str]] = None,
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
        label = build_event_label(
            event_type=event_type,
            event_subtype=event_subtype,
            runs_delta=runs_delta,
            dismissal_type=dismissal_type,
            milestone_tags=milestone_tags,
            category=category,
        )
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
            action_anchor_ts=round(ts, 3),
            pre_event_sec=self.config.pre_event_sec,
            post_event_sec=self.config.post_event_sec,
            over_number=over_number,
            over_ball=over_ball,
            event_subtype=event_subtype,
            dismissal_type=dismissal_type,
            label=label,
            milestone_tags=list(milestone_tags or []),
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


def filter_events_for_target_player(
    events: Sequence[CricketEvent],
    player_id: str,
    target_role: HighlightCategory,
) -> tuple[list[CricketEvent], Optional[CricketEvent]]:
    """Filter chronological events for a single target player and role.

    - BATTER: Entry -> every ball faced (0, 1, 2, 3, 4, 6), wides/no-balls/extras
      while active, half-century, century -> stops AT dismissal (wicket / catch / run-out).
    - BOWLER: Spell start -> every single ball of every over bowled by this bowler
      (dots, runs, 4s, 6s, wides, no-balls, byes, wickets, run-outs, maidens, over end).

    Returns (filtered_events, dismissal_event_or_none).
    """
    ordered = sorted(events, key=lambda e: (e.scoreboard_change_ts, 0 if e.event_type == EventType.PLAYER_ENTRY else 1))
    if not ordered:
        return [], None

    if target_role == HighlightCategory.BOWLER:
        selected: list[CricketEvent] = []
        for ev in ordered:
            if ev.event_type == EventType.PLAYER_ENTRY:
                if ev.category == HighlightCategory.BOWLER and ev.primary_player_id == player_id:
                    selected.append(ev)
                continue
            if ev.category == HighlightCategory.BOWLER and ev.primary_player_id == player_id:
                selected.append(ev)
            elif ev.secondary_player_id == player_id:
                # Exclude batter-only personal milestones (50/100/150/200) from a bowler's events!
                if ev.category == HighlightCategory.BATTER and ev.event_type in (
                    EventType.HALF_CENTURY,
                    EventType.CENTURY,
                    EventType.MILESTONE,
                ):
                    continue
                selected.append(ev)
        return selected, None

    # BATTER mode
    entry_ev = next(
        (
            ev
            for ev in ordered
            if ev.event_type == EventType.PLAYER_ENTRY
            and ev.category == HighlightCategory.BATTER
            and ev.primary_player_id == player_id
        ),
        None,
    )
    dismissal_ev = find_batter_dismissal(ordered, player_id)
    min_ts = entry_ev.scoreboard_change_ts if entry_ev is not None else -1.0
    max_ts = dismissal_ev.scoreboard_change_ts if dismissal_ev is not None else float("inf")

    selected = []
    for ev in ordered:
        if ev.scoreboard_change_ts < min_ts - 1e-6:
            continue
        if ev.scoreboard_change_ts > max_ts + 1e-6:
            # Stop strictly at the player's dismissal!
            continue
        if ev.event_type == EventType.PLAYER_ENTRY:
            if ev.category == HighlightCategory.BATTER and ev.primary_player_id == player_id:
                selected.append(ev)
            continue
        if ev.category == HighlightCategory.BATTER and ev.primary_player_id == player_id:
            if ev.event_type == EventType.RUN_OUT:
                lbl = "OUT — RUN OUT"
                selected.append(ev.model_copy(update={"label": lbl}))
            else:
                selected.append(ev)
        elif ev.event_type == EventType.WICKET and ev.secondary_player_id == player_id:
            dis = (ev.dismissal_type or "").lower()
            out_lbl = {
                "caught": "OUT — CAUGHT",
                "bowled": "OUT — BOWLED",
                "lbw": "OUT — LBW",
                "stumped": "OUT — STUMPED",
                "hit_wicket": "OUT — HIT WICKET",
            }.get(dis, "OUT — WICKET")
            selected.append(ev.model_copy(update={"label": out_lbl}))
        elif ev.event_type == EventType.EXTRAS:
            if ev.secondary_player_id == player_id:
                selected.append(ev)
            elif (
                ev.secondary_player_id is None
                and entry_ev is not None
                and ev.event_subtype in ("wide", "no_ball")
                and ev.primary_player_id != "team_extras"
                and ev.runs_delta <= 5
                and ev.confidence >= 0.72
            ):
                # Only include high-confidence genuine wide/no-ball when bowler is known & delta <= 5
                selected.append(ev)

    return selected, dismissal_ev


def is_broadcast_highlight_event(ev: CricketEvent, role: HighlightCategory) -> bool:
    """Return True if this event belongs in the curated Highlights-Only reel (vs All-Events reel).

    - BOWLER Highlights: WICKETS ONLY (no entry, no exit, no maidens, no separate milestone clips).
      All overs, balls, extras, and maiden overs remain in the bowler's All-Events reel.
    - BATTER Highlights: Opening/Entry, 4s, 6s, 4+ run plays, Milestones (50/100/150/200), Dismissal (Out).
    """
    if role == HighlightCategory.BOWLER:
        return ev.event_type == EventType.WICKET
    # Batter highlight curation
    if ev.event_type in (
        EventType.PLAYER_ENTRY,
        EventType.FOUR,
        EventType.SIX,
        EventType.HALF_CENTURY,
        EventType.CENTURY,
        EventType.MILESTONE,
        EventType.WICKET,
        EventType.RUN_OUT,
    ):
        return True
    if ev.event_type == EventType.RUNS and ev.runs_delta >= 4:
        return True
    return False
