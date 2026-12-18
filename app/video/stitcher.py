"""Chronological player-specific highlight organizer and FFmpeg stitcher."""

from __future__ import annotations

import subprocess
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Callable, Optional, Sequence

from app.models import ExtractedClip, HighlightCategory, HighlightReel
from app.video.clipper import slugify_name


class HighlightStitcher:
    """Combines per-player clips chronologically without black frames or A/V desync."""

    def stitch_all(
        self,
        clips: Sequence[ExtractedClip],
        output_dir: Path,
        has_audio: bool = False,
        progress_cb: Optional[Callable[[float, str], None]] = None,
    ) -> list[HighlightReel]:
        output_dir.mkdir(parents=True, exist_ok=True)
        grouped: dict[tuple[str, HighlightCategory], list[ExtractedClip]] = defaultdict(list)
        for c in clips:
            grouped[(c.player_id, c.role)].append(c)

        if not grouped:
            return []

        reels: list[HighlightReel] = []
        total = len(grouped)
        for idx, ((player_id, role), group_clips) in enumerate(grouped.items(), start=1):
            ordered = sorted(group_clips, key=lambda c: (c.start_ts, c.end_ts))
            player_name = ordered[0].player_name
            reel = self._stitch_player_reel(
                player_id=player_id,
                player_name=player_name,
                role=role,
                clips=ordered,
                output_dir=output_dir,
                has_audio=has_audio,
            )
            reels.append(reel)
            if progress_cb:
                progress_cb(idx / total, f"Stitched highlight reel for {player_name} ({role.value})")

        reels.sort(key=lambda r: (r.player_name, r.role.value))
        return reels

    def _stitch_player_reel(
        self,
        player_id: str,
        player_name: str,
        role: HighlightCategory,
        clips: Sequence[ExtractedClip],
        output_dir: Path,
        has_audio: bool,
    ) -> HighlightReel:
        reel_id = f"hl_{uuid.uuid4().hex[:10]}"
        safe_name = slugify_name(player_name)
        role_label = "Batter" if role == HighlightCategory.BATTER else "Bowler"
        out_path = output_dir / f"{safe_name}_{role_label}_Highlights.mp4"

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
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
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
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=240)
                if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
                    # Fallback: filter_complex re-encode concat to guarantee seamless frames/audio
                    self._concat_reencode(clips, out_path, has_audio)
            finally:
                list_file.unlink(missing_ok=True)

        total_dur = round(sum(c.duration_sec for c in clips), 3)
        return HighlightReel(
            reel_id=reel_id,
            player_id=player_id,
            player_name=player_name,
            role=role,
            clip_count=len(clips),
            total_duration_sec=total_dur,
            file_path=str(out_path.resolve()),
            clip_ids=[c.clip_id for c in clips],
        )

    @staticmethod
    def _concat_reencode(clips: Sequence[ExtractedClip], out_path: Path, has_audio: bool) -> None:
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if proc.returncode != 0 or not out_path.exists():
            raise RuntimeError(f"FFmpeg reencode concat failed: {proc.stderr.strip()}")
