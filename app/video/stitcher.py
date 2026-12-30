"""Chronological player-specific highlight organizer and FFmpeg stitcher."""

from __future__ import annotations

import subprocess
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Sequence

from app.models import CricketEvent, EventType, ExtractedClip, HighlightCategory, HighlightReel
from app.video.clipper import slugify_name


def _is_highlight_clip(clip: ExtractedClip, events_by_id: dict[str, CricketEvent]) -> bool:
    ev = events_by_id.get(clip.event_id)
    if ev is not None:
        from app.events.detector import is_broadcast_highlight_event

        return is_broadcast_highlight_event(ev, clip.role)
    if clip.role == HighlightCategory.BOWLER:
        return clip.event_type == EventType.WICKET
    return clip.event_type in (
        EventType.PLAYER_ENTRY,
        EventType.FOUR,
        EventType.SIX,
        EventType.HALF_CENTURY,
        EventType.CENTURY,
        EventType.MILESTONE,
        EventType.WICKET,
        EventType.RUN_OUT,
    )


class HighlightStitcher:
    """Combines per-player clips chronologically without black frames or A/V desync."""

    def stitch_all(
        self,
        clips: Sequence[ExtractedClip],
        output_dir: Path,
        has_audio: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        generate_both_reels: bool = False,
        events: Optional[Sequence[CricketEvent]] = None,
    ) -> list[HighlightReel]:
        output_dir.mkdir(parents=True, exist_ok=True)
        grouped: dict[tuple[str, HighlightCategory], list[ExtractedClip]] = defaultdict(list)
        for c in clips:
            grouped[(c.player_id, c.role)].append(c)

        if not grouped:
            return []

        events_by_id = {e.event_id: e for e in (events or [])}
        reels: list[HighlightReel] = []
        total = len(grouped) * (2 if generate_both_reels else 1)
        done = 0
        for (player_id, role), group_clips in grouped.items():
            ordered = sorted(group_clips, key=lambda c: (c.journey_order, c.start_ts, c.end_ts))
            player_name = ordered[0].player_name
            if generate_both_reels:
                # 1. Complete Events reel (ALL balls: entry, 0s, 1s, 2s, 3s, 4s, 6s, wides, no-balls, byes, milestones, out)
                all_reel = self._stitch_player_reel(
                    player_id=player_id,
                    player_name=player_name,
                    role=role,
                    clips=ordered,
                    output_dir=output_dir,
                    has_audio=has_audio,
                    reel_kind="all_events",
                    title=f"{player_name} — Complete Events (All Balls)",
                )
                reels.append(all_reel)
                done += 1
                if progress_cb:
                    progress_cb(done / total, f"Stitched All-Events video for {player_name}")

                # 2. Highlights-Only reel (curated broadcast highlights: entry, 4s, 6s, 50/100/150/200, wickets, maidens, dismissal)
                hl_clips = [c for c in ordered if _is_highlight_clip(c, events_by_id)]
                if hl_clips:
                    hl_reel = self._stitch_player_reel(
                        player_id=player_id,
                        player_name=player_name,
                        role=role,
                        clips=hl_clips,
                        output_dir=output_dir,
                        has_audio=has_audio,
                        reel_kind="highlights_only",
                        title=f"{player_name} — Highlights Only",
                    )
                    reels.append(hl_reel)
                done += 1
                if progress_cb:
                    progress_cb(done / total, f"Stitched Highlights-Only video for {player_name}")
            else:
                reel = self._stitch_player_reel(
                    player_id=player_id,
                    player_name=player_name,
                    role=role,
                    clips=ordered,
                    output_dir=output_dir,
                    has_audio=has_audio,
                    reel_kind="highlights_only",
                    title=f"{player_name} — {role.value.title()} Highlights",
                )
                reels.append(reel)
                done += 1
                if progress_cb:
                    progress_cb(done / total, f"Stitched highlight reel for {player_name} ({role.value})")

        reels.sort(key=lambda r: (r.player_name, r.role.value, 0 if r.reel_kind == "highlights_only" else 1))
        return reels

    def _stitch_player_reel(
        self,
        player_id: str,
        player_name: str,
        role: HighlightCategory,
        clips: Sequence[ExtractedClip],
        output_dir: Path,
        has_audio: bool,
        reel_kind: str = "highlights_only",
        title: str = "",
    ) -> HighlightReel:
        reel_id = f"hl_{uuid.uuid4().hex[:10]}"
        safe_name = slugify_name(player_name)
        role_label = "Batter" if role == HighlightCategory.BATTER else "Bowler"
        suffix = "All_Events" if reel_kind == "all_events" else "Highlights"
        out_path = output_dir / f"{safe_name}_{role_label}_{suffix}.mp4"

        total_dur = round(sum(c.duration_sec for c in clips), 3)
        single_timeout = max(180, int(total_dur))
        copy_timeout = max(600, len(clips) * 8, int(total_dur * 0.8))

        if len(clips) == 1:
            # Single clip: fast stream copy into final highlight file
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                clips[0].file_path,
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(out_path),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=single_timeout)
            if proc.returncode != 0 or not out_path.exists():
                raise RuntimeError(f"FFmpeg single-clip copy failed: {proc.stderr.strip()}")
        else:
            list_file = output_dir / f".concat_{reel_id}.txt"
            lines = []
            for c in clips:
                escaped = c.file_path.replace("'", "'\\''")
                lines.append(f"file '{escaped}'")
            list_file.write_text("\n".join(lines), encoding="utf-8")

            try:
                # Primary: fast lossless concat demuxer (all clips were normalized by clipper)
                cmd = [
                    "ffmpeg",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-f",
                    "concat",
                    "-safe",
                    "0",
                    "-i",
                    str(list_file),
                    "-c",
                    "copy",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=copy_timeout)
                if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
                    # Fallback: filter_complex re-encode concat to guarantee seamless frames/audio
                    self._concat_reencode(clips, out_path, has_audio, total_dur=total_dur)
            finally:
                list_file.unlink(missing_ok=True)

        return HighlightReel(
            reel_id=reel_id,
            player_id=player_id,
            player_name=player_name,
            role=role,
            reel_kind=reel_kind,
            title=title or f"{player_name} — {role_label} {suffix.replace('_', ' ')}",
            clip_count=len(clips),
            total_duration_sec=total_dur,
            file_path=str(out_path.resolve()),
            clip_ids=[c.clip_id for c in clips],
        )

    @staticmethod
    def _concat_reencode(
        clips: Sequence[ExtractedClip],
        out_path: Path,
        has_audio: bool,
        total_dur: float = 0.0,
    ) -> None:
        cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
        for c in clips:
            cmd.extend(["-i", c.file_path])

        n = len(clips)
        if has_audio:
            inputs = "".join(f"[{i}:v:0][{i}:a:0]" for i in range(n))
            filter_expr = f"{inputs}concat=n={n}:v=1:a=1[outv][outa]"
            cmd.extend(
                [
                    "-filter_complex",
                    filter_expr,
                    "-map",
                    "[outv]",
                    "-map",
                    "[outa]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ]
            )
        else:
            inputs = "".join(f"[{i}:v:0]" for i in range(n))
            filter_expr = f"{inputs}concat=n={n}:v=1:a=0[outv]"
            cmd.extend(
                [
                    "-filter_complex",
                    filter_expr,
                    "-map",
                    "[outv]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "19",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(out_path),
                ]
            )
        reencode_timeout = max(900, int(total_dur * 3))
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=reencode_timeout)
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg reencode concat failed: {proc.stderr.strip()}")
