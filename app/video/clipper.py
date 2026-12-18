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

_KEY_BATTER_EVENTS = {EventType.FOUR, EventType.SIX, EventType.MILESTONE}
_ALL_BATTER_EVENTS = {EventType.FOUR, EventType.SIX, EventType.RUNS, EventType.MILESTONE}
_BOWLER_HIGHLIGHT_EVENTS = {EventType.WICKET, EventType.MAIDEN_OVER, EventType.MILESTONE}


def slugify_name(name: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", name.strip()).strip("_").lower()
    return slug or "player"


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
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> list[ExtractedClip]:
        output_dir.mkdir(parents=True, exist_ok=True)
        selected_set = set(selected_player_ids or [])
        allowed_batter = (
            _ALL_BATTER_EVENTS
            if highlight_event_mode == HighlightEventMode.ALL_SCORING
            else _KEY_BATTER_EVENTS
        )

        tasks: list[tuple[CricketEvent, str, str, HighlightCategory]] = []
        for ev in events:
            if ev.event_type not in allowed_batter and ev.event_type not in _BOWLER_HIGHLIGHT_EVENTS:
                continue
            if (
                ev.category == HighlightCategory.BATTER
                and ev.event_type in allowed_batter
                and target_category in (HighlightCategory.BATTER, HighlightCategory.BOTH)
            ):
                if not selected_set or ev.primary_player_id in selected_set:
                    tasks.append((ev, ev.primary_player_id, ev.primary_player_name, HighlightCategory.BATTER))
            elif (
                ev.category == HighlightCategory.BOWLER
                and ev.event_type in _BOWLER_HIGHLIGHT_EVENTS
                and target_category in (HighlightCategory.BOWLER, HighlightCategory.BOTH)
            ):
                if not selected_set or ev.primary_player_id in selected_set:
                    tasks.append((ev, ev.primary_player_id, ev.primary_player_name, HighlightCategory.BOWLER))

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

        with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
            futures = [
                pool.submit(self._clip_with_retry, video, ev, pid, pname, role, output_dir, encoder)
                for ev, pid, pname, role in tasks
            ]
            for fut in as_completed(futures):
                clip = fut.result()
                clips.append(clip)
                done += 1
                if progress_cb:
                    progress_cb(done / total, f"Clipped {done}/{total} event segments")

        clips.sort(key=lambda c: (c.start_ts, c.end_ts))
        return clips

    def _clip_with_retry(
        self,
        video: VideoMetadata,
        ev: CricketEvent,
        player_id: str,
        player_name: str,
        role: HighlightCategory,
        output_dir: Path,
        encoder: str,
    ) -> ExtractedClip:
        attempts = 0
        max_attempts = 1 + self.worker_config.max_retries
        last_err: Optional[Exception] = None
        while attempts < max_attempts:
            try:
                return self._extract_single(video, ev, player_id, player_name, role, output_dir, encoder)
            except Exception as exc:
                last_err = exc
                attempts += 1
                # Fallback to software libx264 if hardware encoder errored
                encoder = "libx264"
        raise RuntimeError(f"Failed clipping event {ev.event_id}: {last_err}")

    @staticmethod
    def _extract_single(
        video: VideoMetadata,
        ev: CricketEvent,
        player_id: str,
        player_name: str,
        role: HighlightCategory,
        output_dir: Path,
        encoder: str,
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
            "-c:v",
            encoder,
        ]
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
        if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            raise RuntimeError(f"FFmpeg clip failed ({proc.returncode}): {proc.stderr.strip()}")

        return ExtractedClip(
            clip_id=clip_id,
            event_id=ev.event_id,
            player_id=player_id,
            player_name=player_name,
            role=role,
            event_type=ev.event_type,
            start_ts=round(start_ts, 3),
            end_ts=round(end_ts, 3),
            duration_sec=round(dur, 3),
            file_path=str(out_path.resolve()),
            confidence=ev.confidence,
            needs_review=ev.needs_review,
        )
