"""Persistent per-video raw OCR token cache for fast re-analysis with updated parsers."""

from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Optional, Sequence

from app.config import DATA_DIR
from app.models import BoundingBox, VideoMetadata
from app.scoreboard.ocr_engine import OCRToken

OCR_CACHE_DIR = DATA_DIR / "ocr_cache"


def _roi_key(roi: BoundingBox) -> str:
    return f"{roi.x}_{roi.y}_{roi.width}_{roi.height}"


def _serialize_tokens(tokens: Sequence[OCRToken]) -> list[list]:
    return [
        [t.text, round(float(t.confidence), 4), int(t.x1), int(t.y1), int(t.x2), int(t.y2)]
        for t in tokens
    ]


def _deserialize_tokens(raw: Sequence[Sequence]) -> list[OCRToken]:
    out: list[OCRToken] = []
    for item in raw:
        if len(item) >= 6:
            out.append(
                OCRToken(
                    text=str(item[0]),
                    confidence=float(item[1]),
                    x1=int(item[2]),
                    y1=int(item[3]),
                    x2=int(item[4]),
                    y2=int(item[5]),
                )
            )
    return out


def compute_video_fingerprint(video: VideoMetadata) -> str:
    """Compute a fast, content-anchored fingerprint without hashing multi-GB videos in full."""
    h = hashlib.sha256()
    h.update(f"{video.file_size_bytes}|{round(video.duration_sec, 1)}|{video.width}x{video.height}".encode("utf-8"))
    try:
        path = Path(video.file_path)
        if path.exists():
            chunk = 65536
            with path.open("rb") as f:
                h.update(f.read(chunk))
                if video.file_size_bytes > chunk:
                    f.seek(max(0, video.file_size_bytes - chunk))
                    h.update(f.read(chunk))
    except Exception:
        h.update(video.filename.encode("utf-8", errors="ignore"))
    return h.hexdigest()[:20]


class VideoOCRCache:
    """Thread-safe disk cache storing raw OCR tokens per (video, ROI, timestamp)."""

    def __init__(self, cache_path: Path) -> None:
        self.cache_path = cache_path
        self._lock = threading.Lock()
        self._entries: dict[str, dict[str, list[list]]] = {}
        self._buckets: dict[str, dict[int, tuple[float, str]]] = {}
        self._dirty = False
        self._load()

    @classmethod
    def for_video(cls, video: VideoMetadata, cache_dir: Optional[Path] = None) -> "VideoOCRCache":
        base = cache_dir or OCR_CACHE_DIR
        base.mkdir(parents=True, exist_ok=True)
        fp = compute_video_fingerprint(video)
        return cls(base / f"{fp}.json")

    def _load(self) -> None:
        if not self.cache_path.exists():
            return
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return
            entries = data.get("entries", {})
            if isinstance(entries, dict):
                self._entries = entries
                for rkey, ts_map in entries.items():
                    if not isinstance(ts_map, dict):
                        continue
                    bmap: dict[int, tuple[float, str]] = {}
                    for ts_str in ts_map:
                        try:
                            ts_val = float(ts_str)
                            bmap[int(round(ts_val * 10))] = (ts_val, ts_str)
                        except ValueError:
                            continue
                    self._buckets[rkey] = bmap
        except Exception:
            self._entries = {}
            self._buckets = {}

    def get_tokens(self, roi: Optional[BoundingBox], ts: float, tol_sec: float = 0.35) -> Optional[list[OCRToken]]:
        if roi is None:
            return None
        rkey = _roi_key(roi)
        with self._lock:
            ts_map = self._entries.get(rkey)
            bmap = self._buckets.get(rkey)
            if not ts_map or not bmap:
                return None
            center = int(round(ts * 10))
            max_off = max(0, int(round(tol_sec * 10)))
            best_diff = tol_sec + 1e-6
            best_raw = None
            for off in range(-max_off, max_off + 1):
                hit = bmap.get(center + off)
                if hit is None:
                    continue
                t_val, t_str = hit
                diff = abs(t_val - ts)
                if diff <= tol_sec and diff < best_diff:
                    best_diff = diff
                    best_raw = ts_map.get(t_str)
            if best_raw is None:
                return None
            return _deserialize_tokens(best_raw)

    def put_tokens(self, roi: Optional[BoundingBox], ts: float, tokens: Sequence[OCRToken]) -> None:
        if roi is None:
            return
        rkey = _roi_key(roi)
        t_val = round(float(ts), 2)
        t_str = f"{t_val:.2f}"
        raw = _serialize_tokens(tokens)
        with self._lock:
            ts_map = self._entries.setdefault(rkey, {})
            bmap = self._buckets.setdefault(rkey, {})
            ts_map[t_str] = raw
            bmap[int(round(t_val * 10))] = (t_val, t_str)
            self._dirty = True

    def merge_raw(self, raw_updates: Sequence[tuple[str, str, list[list]]]) -> None:
        if not raw_updates:
            return
        with self._lock:
            for rkey, t_str, raw_tokens in raw_updates:
                ts_map = self._entries.setdefault(rkey, {})
                bmap = self._buckets.setdefault(rkey, {})
                ts_map[t_str] = raw_tokens
                try:
                    t_val = float(t_str)
                    bmap[int(round(t_val * 10))] = (t_val, t_str)
                except ValueError:
                    pass
            self._dirty = True

    def save(self) -> None:
        with self._lock:
            if not self._dirty:
                return
            payload = json.dumps({"version": 1, "entries": self._entries}, separators=(",", ":"))
            self._dirty = False
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = self.cache_path.with_suffix(f".{os.getpid()}.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            os.replace(tmp_path, self.cache_path)
        except Exception:
            pass
