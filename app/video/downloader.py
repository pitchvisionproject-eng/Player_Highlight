"""Streaming upload writer and optional YouTube URL downloader."""

from __future__ import annotations

import re
import shutil
import subprocess
import threading
from pathlib import Path
from typing import Callable, Optional
from urllib.parse import urlparse

_PROGRESS_RE = re.compile(r"\[download\]\s+(\d+(?:\.\d+)?)%(.*)")


def is_supported_youtube_url(url: str) -> bool:
    try:
        parsed = urlparse(url.strip())
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").lower()
    return host in {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "youtu.be",
        "www.youtu.be",
    }


def build_yt_dlp_command(url: str, output_tpl: str, yt_dlp_bin: str = "yt-dlp") -> list[str]:
    """Build a resilient yt-dlp command preferring 720p<=30fps H.264 MP4 with IPv4, JS runtime & progress."""
    cmd = [
        yt_dlp_bin,
        "--no-playlist",
        "--newline",
        "--progress",
        "--force-ipv4",
        "--concurrent-fragments",
        "2",
        "--retries",
        "10",
        "--fragment-retries",
        "15",
        "--retry-sleep",
        "2",
        "--socket-timeout",
        "25",
    ]
    node_bin = shutil.which("node")
    if node_bin:
        cmd.extend(["--js-runtimes", f"node:{node_bin}"])
    elif shutil.which("deno"):
        cmd.extend(["--js-runtimes", "deno"])

    cmd.extend(
        [
            "-f",
            (
                "bv*[height<=720][fps<=30][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/"
                "bv*[height<=720][vcodec^=avc1][ext=mp4]+ba[ext=m4a]/"
                "bv*[height<=720][ext=mp4]+ba[ext=m4a]/"
                "b[height<=720][ext=mp4]/b"
            ),
            "--merge-output-format",
            "mp4",
            "-o",
            output_tpl,
            url,
        ]
    )
    return cmd


def download_youtube_video(
    url: str,
    dest_dir: Path,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_event: Optional[threading.Event] = None,
    proc_cb: Optional[Callable[[subprocess.Popen], None]] = None,
) -> Path:
    """Download a YouTube cricket match video using yt-dlp with live progress updates."""
    if not is_supported_youtube_url(url):
        raise ValueError(f"Unsupported or invalid YouTube URL: {url}")

    yt_dlp_bin = shutil.which("yt-dlp")
    if yt_dlp_bin is None:
        raise RuntimeError(
            "YouTube ingestion requires 'yt-dlp' to be installed on the host. "
            "Install it with `pip install yt-dlp` or upload a local video file instead."
        )

    dest_dir.mkdir(parents=True, exist_ok=True)
    output_tpl = str(dest_dir / "%(id)s.%(ext)s")
    cmd = build_yt_dlp_command(url, output_tpl, yt_dlp_bin=yt_dlp_bin)

    if progress_cb:
        progress_cb(0.02, "Starting YouTube download via yt-dlp...")

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        errors="replace",
    )
    if proc_cb:
        proc_cb(proc)

    tail_lines: list[str] = []
    last_reported = -1.0
    try:
        assert proc.stdout is not None
        for raw_line in proc.stdout:
            if cancel_event and cancel_event.is_set():
                proc.terminate()
                raise RuntimeError("YouTube download cancelled by admin.")
            line = raw_line.strip()
            if not line:
                continue
            tail_lines.append(line)
            if len(tail_lines) > 30:
                tail_lines.pop(0)

            m = _PROGRESS_RE.search(line)
            if m and progress_cb:
                pct = min(99.0, max(0.0, float(m.group(1))))
                if pct - last_reported >= 2.0 or pct >= 99.0:
                    last_reported = pct
                    detail = m.group(2).strip()
                    msg = f"Downloading YouTube video: {pct:.1f}% {detail}".strip()
                    progress_cb(pct / 100.0, msg)
            elif line.startswith("[Merger]") and progress_cb:
                progress_cb(0.99, "Merging video and audio streams...")

        rc = proc.wait(timeout=1800)
    except Exception:
        proc.kill()
        raise

    if rc != 0:
        err_msg = "\n".join(tail_lines[-8:]) or f"yt-dlp exited with code {rc}"
        raise RuntimeError(f"yt-dlp failed: {err_msg}")

    mp4_files = sorted(dest_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not mp4_files:
        any_files = sorted(
            [p for p in dest_dir.iterdir() if not p.name.endswith(".part")],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if not any_files:
            raise RuntimeError("yt-dlp completed but no output video file was produced")
        return any_files[0]

    if progress_cb:
        progress_cb(1.0, "YouTube download completed")
    return mp4_files[0]
