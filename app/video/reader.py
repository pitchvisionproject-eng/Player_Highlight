"""Memory-safe parallel video segment reader with adaptive sampling and ROI pixel caching."""

from __future__ import annotations

import math
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from app.config import AppConfig
from app.models import BoundingBox, ScoreboardReading, VideoMetadata
from app.scoreboard.detector import DynamicScoreboardDetector
from app.scoreboard.ocr_engine import OCREngine
from app.scoreboard.parser import ScoreboardParser
from app.video.probe import compute_optimal_workers


@dataclass(frozen=True)
class SegmentSpec:
    segment_index: int
    start_sec: float
    end_sec: float
    process_end_sec: float


@dataclass
class SegmentResult:
    segment_index: int
    readings: list[ScoreboardReading]
    frames_sampled: int
    ocr_calls_executed: int
    ocr_calls_skipped: int
    latest_roi: Optional[BoundingBox]


def build_video_segments(
    duration_sec: float,
    segment_duration_sec: float,
    overlap_sec: float,
) -> list[SegmentSpec]:
    """Partition video duration into overlapping segments preserving absolute timestamps."""
    if duration_sec <= 0:
        return []
    if duration_sec <= segment_duration_sec * 1.15:
        return [SegmentSpec(0, 0.0, duration_sec, duration_sec)]

    segments: list[SegmentSpec] = []
    idx = 0
    cursor = 0.0
    while cursor < duration_sec:
        end_sec = min(duration_sec, cursor + segment_duration_sec)
        process_end = min(duration_sec, end_sec + overlap_sec)
        segments.append(
            SegmentSpec(
                segment_index=idx,
                start_sec=cursor,
                end_sec=end_sec,
                process_end_sec=process_end,
            )
        )
        if end_sec >= duration_sec:
            break
        cursor = end_sec
        idx += 1
    return segments


def sample_probe_frames(video_path: str, duration_sec: float, count: int = 8) -> list[np.ndarray]:
    """Sample representative frames spread across early/mid match for initial scoreboard discovery."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    frames: list[np.ndarray] = []
    try:
        span = min(duration_sec, max(12.0, duration_sec * 0.35))
        if span <= 0.5:
            span = max(0.5, duration_sec)
        times = np.linspace(0.2, max(0.3, span - 0.2), num=max(2, count))
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, float(t) * 1000.0)
            ok, frame = cap.read()
            if ok and frame is not None:
                frames.append(frame)
    finally:
        cap.release()
    return frames


def _roi_signature(crop_bgr: np.ndarray) -> np.ndarray:
    """Compute interior grayscale signature trimming outer padding/grass edges."""
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape[:2]
    my, mx = max(0, int(h * 0.06)), max(0, int(w * 0.04))
    inner = gray[my : h - my, mx : w - mx] if (h > 24 and w > 40) else gray
    return cv2.resize(inner, (192, 64), interpolation=cv2.INTER_AREA)


def _roi_changed_score(sig_a: np.ndarray, sig_b: np.ndarray) -> float:
    """Compute max local-cell MAD across an 8x4 grid."""
    diff = np.abs(sig_a.astype(np.float32) - sig_b.astype(np.float32)) / 255.0
    # 64x192 -> 4 rows x 8 cols of 16x24 blocks
    blocks = diff.reshape(4, 16, 8, 24).mean(axis=(1, 3))
    return float(np.max(blocks))


class ParallelSegmentAnalyzer:
    """Processes video segments concurrently with adaptive sampling and ROI caching."""

    def __init__(
        self,
        ocr_engine: OCREngine,
        config: Optional[AppConfig] = None,
    ) -> None:
        self.ocr_engine = ocr_engine
        self.config = config or AppConfig()
        self.parser = ScoreboardParser()

    def analyze_video(
        self,
        video: VideoMetadata,
        initial_roi: Optional[BoundingBox],
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[ScoreboardReading], dict[str, int], Optional[BoundingBox]]:
        segments = build_video_segments(
            duration_sec=video.duration_sec,
            segment_duration_sec=self.config.sampling.segment_duration_sec,
            overlap_sec=self.config.sampling.segment_overlap_sec,
        )
        if not segments:
            return [], {
                "frames_sampled": 0,
                "ocr_calls_executed": 0,
                "ocr_calls_skipped": 0,
                "segments_processed": 0,
                "workers_used": 1,
            }, initial_roi

        workers = min(
            len(segments),
            compute_optimal_workers(
                self.config.workers.max_analysis_workers,
                max_ram_percent=self.config.workers.max_ram_percent,
                task_kind="analysis",
            ),
        )
        workers = max(1, workers)

        results: list[SegmentResult] = []
        completed = 0
        total = len(segments)
        seg_fracs = [0.0] * total
        prog_lock = threading.Lock()

        def on_inner_progress(seg_idx: int, frac: float) -> None:
            if not progress_cb:
                return
            with prog_lock:
                seg_fracs[seg_idx] = max(seg_fracs[seg_idx], min(1.0, frac))
                overall = sum(seg_fracs) / total
                progress_cb(
                    overall,
                    f"Analyzing segments ({completed}/{total} done, {workers} parallel worker(s))",
                )

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    self._process_segment_with_retry,
                    video,
                    seg,
                    initial_roi,
                    cancel_event,
                    on_inner_progress,
                ): seg
                for seg in segments
            }
            for fut in as_completed(futures):
                if cancel_event and cancel_event.is_set():
                    break
                res = fut.result()
                results.append(res)
                with prog_lock:
                    seg_fracs[res.segment_index] = 1.0
                    completed += 1
                    overall = sum(seg_fracs) / total
                if progress_cb:
                    progress_cb(
                        overall,
                        f"Analyzed segment {completed}/{total} ({workers} parallel worker(s))",
                    )

        results.sort(key=lambda r: r.segment_index)
        all_readings: list[ScoreboardReading] = []
        frames_sampled = 0
        ocr_executed = 0
        ocr_skipped = 0
        latest_roi = initial_roi

        for r in results:
            all_readings.extend(r.readings)
            frames_sampled += r.frames_sampled
            ocr_executed += r.ocr_calls_executed
            ocr_skipped += r.ocr_calls_skipped
            if r.latest_roi is not None:
                latest_roi = r.latest_roi

        stats = {
            "frames_sampled": frames_sampled,
            "ocr_calls_executed": ocr_executed,
            "ocr_calls_skipped": ocr_skipped,
            "segments_processed": len(results),
            "workers_used": workers,
        }
        return all_readings, stats, latest_roi

    def _process_segment_with_retry(
        self,
        video: VideoMetadata,
        seg: SegmentSpec,
        initial_roi: Optional[BoundingBox],
        cancel_event: Optional[threading.Event],
        inner_progress_cb: Optional[Callable[[int, float], None]] = None,
    ) -> SegmentResult:
        attempts = 0
        max_attempts = 1 + self.config.workers.max_retries
        last_err: Optional[Exception] = None
        while attempts < max_attempts:
            try:
                return self._process_segment(video, seg, initial_roi, cancel_event, inner_progress_cb)
            except Exception as exc:
                last_err = exc
                attempts += 1
        raise RuntimeError(f"Segment {seg.segment_index} failed after {attempts} attempts: {last_err}")

    def _process_segment(
        self,
        video: VideoMetadata,
        seg: SegmentSpec,
        initial_roi: Optional[BoundingBox],
        cancel_event: Optional[threading.Event],
        inner_progress_cb: Optional[Callable[[int, float], None]] = None,
    ) -> SegmentResult:
        cap = cv2.VideoCapture(video.file_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for segment {seg.segment_index}: {video.file_path}")

        detector = DynamicScoreboardDetector(self.ocr_engine, self.config.scoreboard)
        readings: list[ScoreboardReading] = []
        frames_sampled = 0
        ocr_executed = 0
        ocr_skipped = 0

        active_roi = initial_roi
        last_sig: Optional[np.ndarray] = None
        last_reading: Optional[ScoreboardReading] = None
        missing_streak = 0
        last_redetect_ts = seg.start_sec
        burst_until_ts = -1.0

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or video.fps or 25.0)
            start_frame = max(0, int(round(seg.start_sec * fps)))
            end_frame = max(start_frame, int(math.ceil(seg.process_end_sec * fps)))

            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            next_sample_ts = seg.start_sec
            current_frame_idx = start_frame

            while current_frame_idx <= end_frame:
                if cancel_event and cancel_event.is_set():
                    break

                target_frame = int(round(next_sample_ts * fps))
                if target_frame > current_frame_idx:
                    gap = target_frame - current_frame_idx
                    if gap <= int(fps * 4):
                        for _ in range(gap):
                            if not cap.grab():
                                break
                        current_frame_idx += gap
                    else:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
                        current_frame_idx = target_frame

                ok, frame = cap.read()
                if not ok or frame is None:
                    break

                actual_ts = current_frame_idx / fps
                current_frame_idx += 1
                frames_sampled += 1
                if inner_progress_cb and frames_sampled % 6 == 0:
                    span = max(0.1, seg.process_end_sec - seg.start_sec)
                    inner_progress_cb(seg.segment_index, (actual_ts - seg.start_sec) / span)

                # Dynamic scoreboard localization if missing or periodic re-check
                if active_roi is None:
                    det = detector.detect([frame])
                    if det.bbox is not None:
                        active_roi = det.bbox
                        last_redetect_ts = actual_ts
                        if det.tokens:
                            ocr_executed += 1
                            reading = self.parser.parse(det.tokens, actual_ts, current_frame_idx - 1, active_roi)
                            readings.append(reading)
                            last_reading = reading
                            crop = detector.crop_roi(frame, active_roi)
                            last_sig = _roi_signature(crop)
                            missing_streak = 0
                            next_sample_ts = actual_ts + self.config.sampling.base_sample_interval_sec
                            continue

                if active_roi is None:
                    readings.append(
                        ScoreboardReading(
                            timestamp_sec=round(actual_ts, 3),
                            frame_index=current_frame_idx - 1,
                            scoreboard_visible=False,
                        )
                    )
                    next_sample_ts = actual_ts + self.config.sampling.base_sample_interval_sec
                    continue

                crop = detector.crop_roi(frame, active_roi)
                vis = detector.is_roi_visually_present(crop)

                if not vis:
                    missing_streak += 1
                    last_sig = None
                    if missing_streak >= self.config.scoreboard.missing_frames_before_redetect:
                        # Scoreboard might have moved to a new screen position or changed layout!
                        det = detector.detect([frame])
                        last_redetect_ts = actual_ts
                        if det.bbox is not None:
                            active_roi = det.bbox
                            crop = detector.crop_roi(frame, active_roi)
                            vis = True
                            missing_streak = 0

                if not vis:
                    readings.append(
                        ScoreboardReading(
                            timestamp_sec=round(actual_ts, 3),
                            frame_index=current_frame_idx - 1,
                            scoreboard_visible=False,
                            roi=active_roi,
                        )
                    )
                    next_sample_ts = actual_ts + self.config.sampling.base_sample_interval_sec
                    continue

                missing_streak = 0

                # Periodic re-localization check in case scoreboard relocated while old ROI stayed noisy
                if actual_ts - last_redetect_ts >= self.config.scoreboard.redetect_interval_sec:
                    last_redetect_ts = actual_ts
                    # Only full re-detect if current reading looks non-cricket or low confidence
                    if last_reading is None or last_reading.confidence < self.config.scoreboard.min_confidence:
                        det = detector.detect([frame])
                        if det.bbox is not None:
                            active_roi = det.bbox
                            crop = detector.crop_roi(frame, active_roi)
                            last_sig = None

                sig = _roi_signature(crop)
                need_ocr = True
                if last_sig is not None and last_reading is not None:
                    mad = _roi_changed_score(sig, last_sig)
                    if mad < self.config.sampling.roi_diff_threshold:
                        need_ocr = False

                if not need_ocr and last_reading is not None:
                    ocr_skipped += 1
                    readings.append(
                        last_reading.model_copy(
                            update={
                                "timestamp_sec": round(actual_ts, 3),
                                "frame_index": current_frame_idx - 1,
                                "scoreboard_visible": True,
                            }
                        )
                    )
                else:
                    # ROI changed -> trigger burst sampling & run OCR
                    burst_until_ts = actual_ts + self.config.sampling.burst_duration_sec
                    tokens = self.ocr_engine.read_tokens(crop)
                    ocr_executed += 1
                    reading = self.parser.parse(tokens, round(actual_ts, 3), current_frame_idx - 1, active_roi)
                    readings.append(reading)
                    last_sig = sig
                    last_reading = reading

                interval = (
                    self.config.sampling.burst_sample_interval_sec
                    if actual_ts <= burst_until_ts
                    else self.config.sampling.base_sample_interval_sec
                )
                next_sample_ts = actual_ts + interval

        finally:
            cap.release()

        return SegmentResult(
            segment_index=seg.segment_index,
            readings=readings,
            frames_sampled=frames_sampled,
            ocr_calls_executed=ocr_executed,
            ocr_calls_skipped=ocr_skipped,
            latest_roi=active_roi,
        )
