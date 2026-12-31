"""Video metadata probing and hardware encoder/resource discovery."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Optional

import cv2
import psutil

from app.models import VideoMetadata


def _parse_fps(rate_str: str) -> float:
    if not rate_str:
        return 25.0
    if "/" in rate_str:
        num, den = rate_str.split("/", 1)
        try:
            d = float(den)
            return float(num) / d if d != 0 else 25.0
        except ValueError:
            return 25.0
    try:
        return float(rate_str)
    except ValueError:
        return 25.0


def probe_video(video_path: str | Path) -> VideoMetadata:
    """Inspect video streams via ffprobe with OpenCV fallback."""
    path = Path(video_path)
    if not path.exists():
        raise FileNotFoundError(f"Video file not found: {path}")

    file_size = path.stat().st_size
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-print_format",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, check=True)
        info = json.loads(proc.stdout)
        streams = info.get("streams", [])
        fmt = info.get("format", {})
        vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
        astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if vstream is not None:
            duration = float(fmt.get("duration") or vstream.get("duration") or 0.0)
            fps = _parse_fps(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate") or "25/1")
            width = int(vstream.get("width") or 0)
            height = int(vstream.get("height") or 0)
            codec = str(vstream.get("codec_name") or "unknown")
            if duration > 0 and width > 0 and height > 0:
                return VideoMetadata(
                    file_path=str(path.resolve()),
                    filename=path.name,
                    duration_sec=duration,
                    fps=fps,
                    width=width,
                    height=height,
                    has_audio=astream is not None,
                    codec=codec,
                    file_size_bytes=file_size,
                )
    except Exception:
        pass

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video file: {path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        duration = frame_count / fps if fps > 0 else 0.0
        return VideoMetadata(
            file_path=str(path.resolve()),
            filename=path.name,
            duration_sec=duration,
            fps=fps if fps > 0 else 25.0,
            width=width,
            height=height,
            has_audio=False,
            codec="unknown",
            file_size_bytes=file_size,
        )
    finally:
        cap.release()


def detect_hardware_encoder() -> str:
    """Detect available hardware H.264 encoder in FFmpeg, defaulting to libx264."""
    try:
        proc = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        out = proc.stdout
        for candidate in ("h264_nvenc", "h264_qsv", "h264_amf"):
            if candidate in out:
                # Verify encoder actually initializes in this environment (e.g. GPU driver present)
                test = subprocess.run(
                    [
                        "ffmpeg",
                        "-hide_banner",
                        "-loglevel",
                        "error",
                        "-f",
                        "lavfi",
                        "-i",
                        "color=c=black:s=64x64:d=0.1",
                        "-c:v",
                        candidate,
                        "-f",
                        "null",
                        "-",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=8,
                )
                if test.returncode == 0:
                    return candidate
    except Exception:
        pass
    return "libx264"


def compute_torch_threads_per_worker(workers: int) -> int:
    """Divide CPU cores evenly across parallel EasyOCR processes to avoid thread thrashing."""
    cpu_count = os.cpu_count() or 2
    eff_workers = max(1, workers)
    return max(1, min(8, cpu_count // eff_workers))


def compute_optimal_workers(requested: int, max_ram_percent: float = 92.0, task_kind: str = "analysis") -> int:
    """Dynamically determine concurrent worker count from CPU, RAM, and GPU state."""
    cpu_count = os.cpu_count() or 2
    vm = psutil.virtual_memory()
    avail_gb = vm.available / (1024 ** 3)
    if requested > 0:
        if task_kind == "analysis" and vm.percent >= max_ram_percent:
            return 1
        return requested
    if vm.percent >= max_ram_percent:
        return 1

    if task_kind == "analysis":
        # On CPU-only / low-free-RAM machines (< 6 GB free), 1 OCR worker is significantly faster
        # than 2-3 competing workers (avoids RAM paging & H.264 disk seek thrashing on multi-GB videos).
        # Measured on 12-CPU / 16-GB CPU host: 1w=72.7m vs 2w=172.3m vs 3w=159.4m for identical 44-seg scan.
        if avail_gb < 6.0:
            return 1
        usable_gb = max(0.0, avail_gb - 2.0)
        ram_cap = max(1, int(usable_gb // 2.5))
        cpu_cap = max(1, min(cpu_count // 4 if cpu_count >= 8 else 1, 3))
        return max(1, min(ram_cap, cpu_cap))
    # FFmpeg clipping workers are lightweight I/O + subprocess bound
    ram_cap = max(1, int(avail_gb // 0.45))
    cpu_cap = max(1, min(cpu_count, 8))
    return max(1, min(ram_cap, cpu_cap))
