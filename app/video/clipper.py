"""Parallel FFmpeg video clipping with quality/audio preservation and frame-accurate boundaries."""

from __future__ import annotations

import re
import subprocess
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Callable, Optional, Sequence

from app.config import WorkerConfig
from app.models import (
    CricketEvent,
    EventType,
    ExtractedClip,
    HighlightCategory,
    HighlightEventMode,
    VideoMetadata,
)
from app.video.probe import compute_optimal_workers, detect_hardware_encoder

_KEY_BATTER_EVENTS = {
    EventType.FOUR,
    EventType.SIX,
    EventType.HALF_CENTURY,
    EventType.CENTURY,
    EventType.MILESTONE,
}
_ALL_BATTER_EVENTS = {
    EventType.FOUR,
    EventType.SIX,
    EventType.HALF_CENTURY,
    EventType.CENTURY,
    EventType.RUNS,
    EventType.MILESTONE,
}
_BOWLER_HIGHLIGHT_EVENTS = {EventType.WICKET}
_EVENT_PRIORITY = {
    EventType.CENTURY: 100,
    EventType.HALF_CENTURY: 95,
    EventType.MILESTONE: 90,
    EventType.WICKET: 85,
    EventType.RUN_OUT: 84,
    EventType.SIX: 80,
    EventType.FOUR: 75,
    EventType.MAIDEN_OVER: 70,
    EventType.PLAYER_ENTRY: 65,
    EventType.EXTRAS: 50,
    EventType.RUNS: 40,
    EventType.BALL_FACED: 20,
    EventType.OVER_COMPLETED: 10,
}


def slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return slug or "player"


def _escape_drawtext(text: str) -> str:
    """Escape text safely for FFmpeg drawtext filter."""
    return (
        text.replace("\\", "\\\\")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("%", "\\%")
        .replace("\n", " ")
        .strip()
    )


def _build_drawtext_filter(ev: CricketEvent, player_name: str) -> Optional[str]:
    lbl = (ev.label or ev.event_type.value.replace("_", " ").upper()).strip()
    if not lbl:
        return None
    parts = [lbl]
    if ev.over_ball:
        parts.append(f"Ov {ev.over_ball}")
    elif ev.over_number is not None:
        parts.append(f"Ov {ev.over_number}")
    if player_name:
        parts.append(player_name.upper())
    banner_text = _escape_drawtext("  |  ".join(parts))

    font_opt = ""
    for candidate in (
        Path("C:/Windows/Fonts/arialbd.ttf"),
        Path("C:/Windows/Fonts/segoeuib.ttf"),
        Path("C:/Windows/Fonts/arial.ttf"),
    ):
        if candidate.exists():
            escaped_path = str(candidate).replace("\\", "/").replace(":", "\\:")
            font_opt = f"fontfile='{escaped_path}':"
            break

    return (
        f"drawtext={font_opt}text='{banner_text}':"
        "x=28:y=24:fontsize=28:fontcolor=white:"
        "box=1:boxcolor=0x0b1220@0.78:boxborderw=10"
    )


_BOWLER_EVENT_PRIORITY = {
    EventType.WICKET: 100,
    EventType.MILESTONE: 95,
    EventType.RUN_OUT: 92,
    EventType.MAIDEN_OVER: 85,
    EventType.SIX: 72,
    EventType.FOUR: 70,
    EventType.PLAYER_ENTRY: 65,
    EventType.EXTRAS: 50,
    EventType.RUNS: 40,
    EventType.BALL_FACED: 20,
    EventType.OVER_COMPLETED: 15,
    EventType.CENTURY: 10,
    EventType.HALF_CENTURY: 10,
}


def _priority_for_role(ev_type: EventType, role: HighlightCategory) -> int:
    if role == HighlightCategory.BOWLER:
        return _BOWLER_EVENT_PRIORITY.get(ev_type, 0)
    return _EVENT_PRIORITY.get(ev_type, 0)


def _merge_unique_labels(label_a: str, label_b: str) -> str:
    parts: list[str] = []
    for raw in (label_a, label_b):
        for piece in (raw or "").split(" + "):
            p = piece.strip()
            if p and p not in parts:
                parts.append(p)
    return " + ".join(parts)


class ParallelVideoClipper:
    """Extracts event clips concurrently using FFmpeg with clean keyframes and A/V sync."""

    def __init__(self, worker_config: Optional[WorkerConfig] = None) -> None:
        self.worker_config = worker_config or WorkerConfig()
        self._encoder: Optional[str] = None

    def _get_encoder(self) -> str:
        if self._encoder is None:
            self._encoder = detect_hardware_encoder() if self.worker_config.prefer_gpu else "libx264"
        return self._encoder

    def extract_clips(
        self,
        video: VideoMetadata,
        events: Sequence[CricketEvent],
        output_dir: Path,
        target_category: HighlightCategory,
        selected_player_ids: Optional[Sequence[str]] = None,
        highlight_event_mode: HighlightEventMode = HighlightEventMode.KEY_HIGHLIGHTS,
        selected_event_types: Optional[Sequence[EventType]] = None,
        selected_event_ids: Optional[Sequence[str]] = None,
        include_player_journey: bool = False,
        burn_labels: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event=None,
    ) -> list[ExtractedClip]:
        output_dir.mkdir(parents=True, exist_ok=True)
        selected_set = set(selected_player_ids or [])
        selected_type_set = set(selected_event_types) if selected_event_types is not None else None
        selected_id_set = set(selected_event_ids) if selected_event_ids is not None else None

        allowed_batter = (
            set(selected_type_set)
            if selected_type_set is not None
            else (
                set(_ALL_BATTER_EVENTS)
                if highlight_event_mode == HighlightEventMode.ALL_SCORING
                else set(_KEY_BATTER_EVENTS)
            )
        )
        allowed_bowler = set(selected_type_set) if selected_type_set is not None else set(_BOWLER_HIGHLIGHT_EVENTS)

        if include_player_journey and (selected_set or selected_type_set is not None or selected_id_set is not None):
            allowed_batter |= {EventType.PLAYER_ENTRY, EventType.RUN_OUT}

        raw_tasks: list[tuple[CricketEvent, str, str, HighlightCategory, int]] = []
        for ev in events:
            if selected_id_set is not None and ev.event_id not in selected_id_set:
                continue

            matched = False
            if (
                ev.category == HighlightCategory.BATTER
                and (selected_id_set is not None or ev.event_type in allowed_batter)
                and target_category in (HighlightCategory.BATTER, HighlightCategory.BOTH)
            ):
                if not selected_set or ev.primary_player_id in selected_set:
                    j_order = (
                        0
                        if ev.event_type == EventType.PLAYER_ENTRY
                        else (2 if ev.event_type == EventType.RUN_OUT else 1)
                    )
                    raw_tasks.append((ev, ev.primary_player_id, ev.primary_player_name, HighlightCategory.BATTER, j_order))
                    matched = True

            # Include batter's dismissal (wicket) at the end of their journey when batter highlights are requested
            if (
                ev.event_type == EventType.WICKET
                and ev.secondary_player_id
                and target_category in (HighlightCategory.BATTER, HighlightCategory.BOTH)
                and (
                    selected_id_set is not None
                    or (
                        (selected_type_set is not None and EventType.WICKET in selected_type_set)
                        or (include_player_journey and selected_set)
                    )
                )
            ):
                if not selected_set or ev.secondary_player_id in selected_set:
                    bname = ev.secondary_player_name or ev.secondary_player_id
                    raw_tasks.append((ev, ev.secondary_player_id, bname, HighlightCategory.BATTER, 2))
                    matched = True

            if (
                ev.category == HighlightCategory.BOWLER
                and (selected_id_set is not None or ev.event_type in allowed_bowler)
                and target_category in (HighlightCategory.BOWLER, HighlightCategory.BOTH)
            ):
                if not selected_set or ev.primary_player_id in selected_set:
                    j_order = 0 if ev.event_type == EventType.PLAYER_ENTRY else 1
                    raw_tasks.append((ev, ev.primary_player_id, ev.primary_player_name, HighlightCategory.BOWLER, j_order))
                    matched = True

            # Include batter/extras/run-out balls bowled BY the target bowler when bowler highlights are requested
            if (
                not matched
                and target_category == HighlightCategory.BOWLER
                and ev.secondary_player_id
                and (selected_id_set is not None or ev.event_type in allowed_bowler)
                and ev.event_type != EventType.PLAYER_ENTRY
            ):
                if not selected_set or ev.secondary_player_id in selected_set:
                    bname = ev.secondary_player_name or ev.secondary_player_id
                    raw_tasks.append((ev, ev.secondary_player_id, bname, HighlightCategory.BOWLER, 1))
                    matched = True

            if not matched and selected_id_set is not None and ev.event_id in selected_id_set:
                pid = ev.primary_player_id
                pname = ev.primary_player_name
                role_out = ev.category
                if target_category == HighlightCategory.BOWLER and ev.secondary_player_id in selected_set:
                    pid = ev.secondary_player_id
                    pname = ev.secondary_player_name or pid
                    role_out = HighlightCategory.BOWLER
                elif target_category == HighlightCategory.BATTER and ev.secondary_player_id in selected_set:
                    pid = ev.secondary_player_id
                    pname = ev.secondary_player_name or pid
                    role_out = HighlightCategory.BATTER
                if not selected_set or pid in selected_set:
                    j_order = (
                        0
                        if ev.event_type == EventType.PLAYER_ENTRY
                        else (
                            2
                            if ev.event_type in (EventType.WICKET, EventType.RUN_OUT)
                            and role_out == HighlightCategory.BATTER
                            else 1
                        )
                    )
                    raw_tasks.append((ev, pid, pname, role_out, j_order))

        # Avoid double-clipping the exact same delivery if e.g. both FOUR and HALF_CENTURY share the same timestamp
        tasks = self._dedupe_overlapping_tasks(raw_tasks)
        if not tasks:
            return []

        workers = min(
            len(tasks),
            compute_optimal_workers(
                self.worker_config.max_clip_workers,
                max_ram_percent=self.worker_config.max_ram_percent,
                task_kind="clip",
            ),
        )
        encoder = self._get_encoder()
        clips: list[ExtractedClip] = []
        done = 0
        total = len(tasks)

        pool = ThreadPoolExecutor(max_workers=max(1, workers))
        try:
            futures = [
                pool.submit(
                    self._clip_with_retry,
                    video,
                    ev,
                    pid,
                    pname,
                    role,
                    j_order,
                    output_dir,
                    encoder,
                    burn_labels,
                )
                for ev, pid, pname, role, j_order in tasks
            ]
            for fut in as_completed(futures):
                if cancel_event and cancel_event.is_set():
                    for f in futures:
                        f.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                clip = fut.result()
                clips.append(clip)
                done += 1
                if progress_cb and not (cancel_event and cancel_event.is_set()):
                    progress_cb(done / total, f"Clipped {done}/{total} event segments")
        finally:
            if cancel_event and cancel_event.is_set():
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)

        clips.sort(key=lambda c: (c.journey_order, c.start_ts, c.end_ts))
        return clips

    @staticmethod
    def _dedupe_overlapping_tasks(
        raw_tasks: list[tuple[CricketEvent, str, str, HighlightCategory, int]],
    ) -> list[tuple[CricketEvent, str, str, HighlightCategory, int]]:
        if len(raw_tasks) <= 1:
            return raw_tasks
        ordered = sorted(
            raw_tasks,
            key=lambda t: (
                t[1],
                t[3].value,
                t[4],
                t[0].scoreboard_change_ts,
                -_priority_for_role(t[0].event_type, t[3]),
            ),
        )
        kept: list[tuple[CricketEvent, str, str, HighlightCategory, int]] = []
        for item in ordered:
            ev, pid, _pname, role, j_order = item
            dup_idx = None
            for idx in range(len(kept) - 1, -1, -1):
                prev_ev, prev_pid, _ppname, prev_role, prev_j = kept[idx]
                if prev_pid != pid or prev_role != role or prev_j != j_order:
                    continue
                if (
                    abs(ev.scoreboard_change_ts - prev_ev.scoreboard_change_ts) <= 1.0
                    and abs(ev.delivery_start_ts - prev_ev.delivery_start_ts) <= 1.0
                    and abs(ev.delivery_end_ts - prev_ev.delivery_end_ts) <= 1.0
                ):
                    dup_idx = idx
                    break
            if dup_idx is not None:
                prev_ev, prev_pid, prev_pname, prev_role, prev_j = kept[dup_idx]
                merged_lbl = _merge_unique_labels(prev_ev.label or "", ev.label or "")
                kept[dup_idx] = (
                    prev_ev.model_copy(update={"label": merged_lbl}),
                    prev_pid,
                    prev_pname,
                    prev_role,
                    prev_j,
                )
            else:
                kept.append(item)
        return kept

    def _clip_with_retry(
        self,
        video: VideoMetadata,
        ev: CricketEvent,
        player_id: str,
        player_name: str,
        role: HighlightCategory,
        journey_order: int,
        output_dir: Path,
        encoder: str,
        burn_labels: bool = False,
    ) -> ExtractedClip:
        attempts = 0
        max_attempts = 1 + self.worker_config.max_retries
        use_labels = burn_labels
        last_err: Optional[Exception] = None
        while attempts < max_attempts:
            try:
                return self._extract_single(
                    video,
                    ev,
                    player_id,
                    player_name,
                    role,
                    journey_order,
                    output_dir,
                    encoder,
                    burn_labels=use_labels,
                )
            except Exception as exc:
                last_err = exc
                attempts += 1
                # Fallback to software libx264 and disable drawtext if encoder/filter errored
                encoder = "libx264"
                use_labels = False
        raise RuntimeError(f"Failed clipping event {ev.event_id}: {last_err}")

    @staticmethod
    def _extract_single(
        video: VideoMetadata,
        ev: CricketEvent,
        player_id: str,
        player_name: str,
        role: HighlightCategory,
        journey_order: int,
        output_dir: Path,
        encoder: str,
        burn_labels: bool = False,
    ) -> ExtractedClip:
        start_ts = max(0.0, min(ev.delivery_start_ts, max(0.0, video.duration_sec - 0.5)))
        end_ts = min(video.duration_sec, max(start_ts + 0.5, ev.delivery_end_ts))
        dur = max(0.5, end_ts - start_ts)

        player_dir = output_dir / f"{slugify_name(player_name)}_{player_id}"
        player_dir.mkdir(parents=True, exist_ok=True)
        clip_id = f"cl_{uuid.uuid4().hex[:10]}"
        out_path = player_dir / f"{int(start_ts * 1000):09d}_{ev.event_type.value}_{clip_id}.mp4"

        # Fast seek slightly before, then accurate trim & normalize FPS/pixel format for seamless concat
        pre_seek = max(0.0, start_ts - 2.0)
        accurate_offset = start_ts - pre_seek
        target_fps = max(15.0, min(60.0, video.fps if video.fps > 0 else 25.0))

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-ss",
            f"{pre_seek:.3f}",
            "-i",
            video.file_path,
            "-ss",
            f"{accurate_offset:.3f}",
            "-t",
            f"{dur:.3f}",
        ]
        if burn_labels:
            vf = _build_drawtext_filter(ev, player_name)
            if vf:
                cmd.extend(["-vf", vf])
        cmd.extend(["-c:v", encoder])
        if encoder == "libx264":
            cmd.extend(["-preset", "veryfast", "-crf", "19"])
        cmd.extend(
            [
                "-pix_fmt",
                "yuv420p",
                "-r",
                f"{target_fps:.2f}",
                "-movflags",
                "+faststart",
                "-avoid_negative_ts",
                "make_zero",
            ]
        )

        if video.has_audio:
            cmd.extend(["-c:a", "aac", "-b:a", "192k", "-ar", "48000", "-ac", "2"])
        else:
            cmd.extend(["-an"])

        cmd.append(str(out_path))
        ff_timeout = max(180, int(dur * 3))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=ff_timeout)
        if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg clip failed ({proc.returncode}): {proc.stderr.strip()}")

        return ExtractedClip(
            clip_id=clip_id,
            event_id=ev.event_id,
            player_id=player_id,
            player_name=player_name,
            role=role,
            event_type=ev.event_type,
            label=ev.label or ev.event_type.value.replace("_", " ").upper(),
            over_number=ev.over_number,
            over_ball=ev.over_ball,
            start_ts=round(start_ts, 3),
            end_ts=round(end_ts, 3),
            duration_sec=round(dur, 3),
            file_path=str(out_path.resolve()),
            journey_order=journey_order,
            confidence=ev.confidence,
            needs_review=ev.needs_review,
        )
