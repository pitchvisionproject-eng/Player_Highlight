"""Memory-safe parallel video segment reader with adaptive sampling and ROI pixel caching."""

from __future__ import annotations

import math
import threading
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from app.config import AppConfig
from app.models import BoundingBox, HighlightCategory, ScoreboardReading, VideoMetadata
from app.scoreboard.cache import VideoOCRCache, _roi_key, _serialize_tokens
from app.scoreboard.detector import DynamicScoreboardDetector
from app.scoreboard.ocr_engine import EasyOCREngine, IncrementalOCRSession, OCREngine, RapidOCREngine, create_ocr_engine
from app.scoreboard.parser import ScoreboardParser, is_player_name_on_scoreboard, match_player_name, parse_dismissal_subtype
from app.video.probe import compute_optimal_workers, compute_torch_threads_per_worker

# Module-level cached OCR engine per OS worker process (avoids reloading OCR weights per segment)
_WORKER_OCR_ENGINE: Optional[OCREngine] = None
_WORKER_OCR_KEY: Optional[tuple[str, bool, int, int]] = None


def _run_segment_in_process(
    video_dict: dict,
    seg_index: int,
    start_sec: float,
    end_sec: float,
    process_end_sec: float,
    roi_dict: Optional[dict],
    config_dict: dict,
    torch_threads: int,
) -> dict:
    """Top-level picklable worker entry point for true multi-process OCR parallelism."""
    global _WORKER_OCR_ENGINE, _WORKER_OCR_KEY
    cfg = AppConfig.model_validate(config_dict)
    key = (cfg.workers.ocr_backend, cfg.workers.prefer_gpu, cfg.workers.ocr_canvas_size, torch_threads)
    if _WORKER_OCR_ENGINE is None or _WORKER_OCR_KEY != key:
        _WORKER_OCR_ENGINE = create_ocr_engine(
            backend=cfg.workers.ocr_backend,
            prefer_gpu=cfg.workers.prefer_gpu,
            max_canvas_size=cfg.workers.ocr_canvas_size,
            torch_threads=torch_threads,
        )
        _WORKER_OCR_KEY = key

    video = VideoMetadata.model_validate(video_dict)
    roi = BoundingBox.model_validate(roi_dict) if roi_dict else None
    seg = SegmentSpec(seg_index, start_sec, end_sec, process_end_sec)
    analyzer = ParallelSegmentAnalyzer(_WORKER_OCR_ENGINE, cfg)
    ocr_cache = VideoOCRCache.for_video(video)
    new_cache: list[tuple[str, str, list[list]]] = []
    res = analyzer._process_segment_with_retry(
        video,
        seg,
        roi,
        cancel_event=None,
        ocr_cache=ocr_cache,
        cache_collector=new_cache,
    )
    return {
        "segment_index": res.segment_index,
        "readings": [r.model_dump() for r in res.readings],
        "frames_sampled": res.frames_sampled,
        "ocr_calls_executed": res.ocr_calls_executed,
        "ocr_calls_skipped": res.ocr_calls_skipped,
        "latest_roi": res.latest_roi.model_dump() if res.latest_roi else None,
        "new_cache_entries": new_cache,
    }


class TargetPlayerLiveTracker:
    """Watches chronological scoreboard readings to detect entry and confirm dismissal for early stop."""

    def __init__(
        self,
        target_player_name: str,
        target_role: HighlightCategory,
        confirm_window_sec: float = 60.0,
        confirm_readings_required: int = 3,
    ) -> None:
        self.target_player_name = target_player_name.strip()
        self.target_role = target_role
        self.confirm_window_sec = confirm_window_sec
        self.confirm_readings_required = confirm_readings_required

        self.entered_ts: Optional[float] = None
        self.last_present_ts: Optional[float] = None
        self.last_present_team_wickets: Optional[int] = None
        self.last_present_team_runs: Optional[int] = None
        self.last_bowler_wickets: Optional[int] = None
        self.matched_name: Optional[str] = None

        self.pending_dismissal_ts: Optional[float] = None
        self.pending_dismissal_type: Optional[str] = None
        self.absent_readings_after_wicket: int = 0
        self.confirmed_dismissed: bool = False
        self.dismissed_ts: Optional[float] = None
        self.dismissal_type: Optional[str] = None
        self.stop_reason: Optional[str] = None

    def _matches(self, name: str) -> bool:
        return match_player_name(self.target_player_name, name) >= 0.84

    def feed(self, reading: ScoreboardReading) -> bool:
        """Process one chronological reading. Returns True when video processing should STOP."""
        if self.confirmed_dismissed or not reading.scoreboard_visible:
            return self.confirmed_dismissed
        if self.target_role != HighlightCategory.BATTER:
            return False

        ts = reading.timestamp_sec
        # ENTRY must strictly match a parsed batter (never an all-rounder bowling in Innings 1!).
        # AFTER entry, keep player alive if their name appears in batters OR non-bowler raw_text
        # so dropping their runs/balls on one frame NEVER falsely marks them OUT!
        in_batters = any(self._matches(b.name) for b in reading.batters)
        if self.entered_ts is None:
            target_present = in_batters
        else:
            target_present = in_batters or is_player_name_on_scoreboard(
                self.target_player_name, reading, exclude_bowler=True
            )

        # Innings switch after player already batted (2nd innings starts with team runs far below 1st)
        if (
            self.entered_ts is not None
            and not target_present
            and reading.team_runs is not None
            and self.last_present_team_runs is not None
            and reading.team_runs + 40 < self.last_present_team_runs
            and (reading.team_wickets is None or reading.team_wickets <= 2)
        ):
            self.confirmed_dismissed = True
            self.dismissed_ts = self.last_present_ts or ts
            self.stop_reason = "innings_ended"
            return True

        if target_present:
            if self.entered_ts is None:
                self.entered_ts = ts
                matched = next((b.name for b in reading.batters if self._matches(b.name)), self.target_player_name)
                self.matched_name = matched
            self.last_present_ts = ts
            if reading.team_wickets is not None:
                self.last_present_team_wickets = reading.team_wickets
            if reading.team_runs is not None:
                self.last_present_team_runs = reading.team_runs
            if reading.bowler is not None and reading.bowler.wickets is not None:
                self.last_bowler_wickets = reading.bowler.wickets
            # Player's name is STILL on the scoreboard -> cancel any pending dismissal candidate!
            self.pending_dismissal_ts = None
            self.pending_dismissal_type = None
            self.absent_readings_after_wicket = 0
            return False

        # Player not visible in this reading; only check dismissal if they already entered
        if self.entered_ts is None:
            return False

        # Require TWO replacement batters (neither matching target) so a 1-batter/partial OCR frame
        # NEVER falsely declares the player out!
        has_replacement_pair = len(reading.batters) >= 2
        wkt_rose = (
            reading.team_wickets is not None
            and self.last_present_team_wickets is not None
            and 1 <= (reading.team_wickets - self.last_present_team_wickets) <= 2
        )
        dis_sub = parse_dismissal_subtype(reading.dismissal_text)

        if wkt_rose and has_replacement_pair:
            if self.pending_dismissal_ts is None:
                self.pending_dismissal_ts = ts
                self.pending_dismissal_type = dis_sub or "wicket"
                self.absent_readings_after_wicket = 1
            else:
                self.absent_readings_after_wicket += 1
                if dis_sub and (not self.pending_dismissal_type or self.pending_dismissal_type == "wicket"):
                    self.pending_dismissal_type = dis_sub

            elapsed_confirm = ts - self.pending_dismissal_ts
            # Confirm ONLY after the player stayed completely removed from the scoreboard
            # for the FULL confirm_window_sec (default 10 minutes = 600s)!
            # If they reappear anytime in those 10 minutes, target_present above cancels this immediately.
            if (
                self.absent_readings_after_wicket >= self.confirm_readings_required
                and elapsed_confirm >= self.confirm_window_sec
            ):
                self.confirmed_dismissed = True
                self.dismissed_ts = self.pending_dismissal_ts
                self.dismissal_type = self.pending_dismissal_type or "wicket"
                self.stop_reason = f"dismissed_{self.dismissal_type}"
                return True
        elif self.pending_dismissal_ts is not None and not wkt_rose:
            # OCR spike reverted (wickets went back to previous count)
            self.pending_dismissal_ts = None
            self.pending_dismissal_type = None
            self.absent_readings_after_wicket = 0

        return False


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


def _merge_time_windows(windows: list[tuple[float, float]], merge_gap_sec: float = 15.0) -> list[tuple[float, float]]:
    if not windows:
        return []
    ordered = sorted(windows, key=lambda w: w[0])
    merged = [ordered[0]]
    for s, e in ordered[1:]:
        ps, pe = merged[-1]
        if s <= pe + merge_gap_sec:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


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
    """Sample representative frames spread across the match (skipping potential pre-match intros)."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return []
    frames: list[np.ndarray] = []
    try:
        if duration_sec <= 2.0:
            times = np.linspace(0.1, max(0.2, duration_sec - 0.1), num=max(2, count))
        elif duration_sec <= 120.0:
            times = np.linspace(0.5, max(0.6, duration_sec - 0.5), num=max(2, count))
        else:
            # Spread across 5%..75% of match duration so pre-match intros don't hide the scoreboard
            times = np.linspace(duration_sec * 0.05, duration_sec * 0.75, num=max(2, count))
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
    blocks = diff.reshape(4, 16, 8, 24).mean(axis=(1, 3))
    return float(np.max(blocks))


def _reading_stats_fingerprint(r: ScoreboardReading) -> tuple:
    return (
        r.team_runs,
        r.team_wickets,
        r.overs,
        tuple((b.name, b.runs, b.balls) for b in r.batters),
        (r.bowler.name, r.bowler.overs, r.bowler.runs_conceded, r.bowler.wickets) if r.bowler else None,
    )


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

    def _can_use_process_pool(self, workers: int) -> bool:
        return (
            workers > 1
            and bool(self.config.workers.use_process_pool)
            and isinstance(self.ocr_engine, (EasyOCREngine, RapidOCREngine))
        )

    def coarse_locate_player_windows(
        self,
        video: VideoMetadata,
        initial_roi: BoundingBox,
        target_player_name: str,
        target_role: HighlightCategory,
        stride_sec: float = 45.0,
        pad_before_sec: float = 180.0,
        pad_after_sec: float = 60.0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[tuple[float, float]], int, int]:
        """Fast keyframe-stride scan to locate active [start, end] windows for target player.

        Skips hours of video where the target player isn't on the scoreboard at all.
        - BATTER: stops coarse scan at FIRST sighting (since batter stays continuously until out)
          and returns [(max(0, first_hit - pad_before_sec), video.duration_sec)].
          Also tracks wicket-jump gaps before returning in case of a very brief innings (golden duck).
        - BOWLER: finds all over windows across the full match and merges adjacent hits into
          padded [start, end] spans so only overs bowled by this bowler are fine-scanned!
        """
        cap = cv2.VideoCapture(video.file_path)
        if not cap.isOpened():
            return [(0.0, video.duration_sec)], 0, 0

        detector = DynamicScoreboardDetector(self.ocr_engine, self.config.scoreboard)
        ocr_session = IncrementalOCRSession(self.ocr_engine)
        ocr_cache = VideoOCRCache.for_video(video)
        last_sig: Optional[np.ndarray] = None
        last_reading: Optional[ScoreboardReading] = None
        hit_times: list[float] = []
        wicket_gaps: list[tuple[float, float]] = []
        prev_wkts: Optional[int] = None
        prev_t = 0.0
        frames_checked = 0
        ocr_calls = 0
        cache_hits = 0

        dur = max(0.1, float(video.duration_sec))
        stride = max(5.0, float(stride_sec))
        total_steps = max(1, int(math.ceil(dur / stride)))

        try:
            step = 0
            t = 0.0
            while t < dur:
                if cancel_event and cancel_event.is_set():
                    break
                step += 1

                if progress_cb and (step == 1 or step % 3 == 0):
                    pct = max(0.01, min(0.45, (step / total_steps) * 0.45))
                    tag = f" ({cache_hits} cached)" if cache_hits > 0 else ""
                    progress_cb(
                        pct,
                        f"Fast coarse scan ({int(t // 60)}m/{int(dur // 60)}m, step {step}/{total_steps}){tag} locating {target_player_name}...",
                    )

                cached_tokens = ocr_cache.get_tokens(initial_roi, t, tol_sec=0.35) if initial_roi is not None else None
                if cached_tokens is not None:
                    frames_checked += 1
                    cache_hits += 1
                    reading = self.parser.parse(cached_tokens, round(t, 3), 0, initial_roi)
                    last_reading = reading
                else:
                    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    frames_checked += 1

                    crop = detector.crop_roi(frame, initial_roi)
                    if not detector.is_roi_visually_present(crop):
                        ocr_cache.put_tokens(initial_roi, t, [])
                        last_sig = None
                        ocr_session.reset()
                        prev_t = t
                        t += stride
                        continue

                    sig = _roi_signature(crop)
                    if last_sig is not None and last_reading is not None:
                        if _roi_changed_score(sig, last_sig) < self.config.sampling.roi_diff_threshold:
                            reading = last_reading
                        else:
                            if isinstance(self.ocr_engine, RapidOCREngine):
                                tokens = self.ocr_engine.read_tokens(crop, allow_invert=False)
                            else:
                                tokens = ocr_session.read(crop)
                            ocr_calls += 1
                            ocr_cache.put_tokens(initial_roi, t, tokens)
                            reading = self.parser.parse(tokens, round(t, 3), 0, initial_roi)
                            last_sig = sig
                            last_reading = reading
                    else:
                        if isinstance(self.ocr_engine, RapidOCREngine):
                            tokens = self.ocr_engine.read_tokens(crop, allow_invert=False)
                        else:
                            tokens = ocr_session.read(crop)
                        ocr_calls += 1
                        ocr_cache.put_tokens(initial_roi, t, tokens)
                        reading = self.parser.parse(tokens, round(t, 3), 0, initial_roi)
                        last_sig = sig
                        last_reading = reading

                if reading.scoreboard_visible:
                    if prev_wkts is not None and reading.team_wickets is not None and reading.team_wickets > prev_wkts:
                        wicket_gaps.append((max(0.0, prev_t - 10.0), min(dur, t + 20.0)))
                    if reading.team_wickets is not None:
                        prev_wkts = reading.team_wickets

                    if target_role == HighlightCategory.BATTER:
                        # Strictly match as a BATTER (parsed batter row) so all-rounders bowling
                        # in Innings 1 are NEVER mistaken for batting entry!
                        matched = any(match_player_name(target_player_name, b.name) >= 0.84 for b in reading.batters)
                        if matched:
                            # Batter found! Fine-scan from slightly before this hit until dismissed
                            win_start = max(0.0, t - pad_before_sec)
                            return [(win_start, dur)], frames_checked, ocr_calls
                    else:
                        if reading.bowler is not None and match_player_name(target_player_name, reading.bowler.name) >= 0.84:
                            hit_times.append(t)

                prev_t = t
                t += stride
        finally:
            cap.release()
            ocr_cache.save()

        if target_role == HighlightCategory.BATTER:
            # Never seen on coarse stride -> check wicket-gap windows in case of a very brief innings (golden duck!)
            if wicket_gaps:
                return _merge_time_windows(wicket_gaps), frames_checked, ocr_calls
            return [], frames_checked, ocr_calls

        if not hit_times:
            return [], frames_checked, ocr_calls

        raw_windows = [(max(0.0, ht - min(pad_before_sec, 60.0)), min(dur, ht + pad_after_sec)) for ht in hit_times]
        return _merge_time_windows(raw_windows), frames_checked, ocr_calls

    def analyze_video_windows(
        self,
        video: VideoMetadata,
        initial_roi: Optional[BoundingBox],
        windows: list[tuple[float, float]],
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[ScoreboardReading], dict[str, int], Optional[BoundingBox]]:
        """Fine-scan only the specified [start_sec, end_sec] time windows in parallel."""
        segments: list[SegmentSpec] = []
        idx = 0
        seg_len = max(15.0, float(self.config.sampling.segment_duration_sec))
        overlap = min(float(self.config.sampling.segment_overlap_sec), 10.0)
        for ws, we in windows:
            cursor = max(0.0, ws)
            w_end = min(video.duration_sec, we)
            while cursor < w_end:
                end_sec = min(w_end, cursor + seg_len)
                proc_end = min(video.duration_sec, end_sec + overlap)
                segments.append(SegmentSpec(idx, cursor, end_sec, proc_end))
                idx += 1
                if end_sec >= w_end:
                    break
                cursor = end_sec
        if not segments:
            return [], {
                "frames_sampled": 0,
                "ocr_calls_executed": 0,
                "ocr_calls_skipped": 0,
                "segments_processed": 0,
                "workers_used": 1,
            }, initial_roi

        workers = max(
            1,
            min(
                len(segments),
                compute_optimal_workers(
                    self.config.workers.max_analysis_workers,
                    max_ram_percent=self.config.workers.max_ram_percent,
                    task_kind="analysis",
                ),
            ),
        )
        completed = 0
        total = len(segments)
        prog_lock = threading.Lock()

        def on_seg_done(_res: SegmentResult) -> None:
            nonlocal completed
            with prog_lock:
                completed += 1
                pct = 0.45 + (completed / total) * 0.54
            if progress_cb and not (cancel_event and cancel_event.is_set()):
                progress_cb(pct, f"Fine-scanning active over window {completed}/{total} ({workers} worker(s))")

        results, _mode = self._run_segment_batch(
            video=video,
            batch=segments,
            initial_roi=initial_roi,
            workers=workers,
            cancel_event=cancel_event,
            on_segment_done=on_seg_done,
        )
        results.sort(key=lambda r: r.segment_index)
        all_readings: list[ScoreboardReading] = []
        frames_sampled = ocr_executed = ocr_skipped = 0
        latest_roi = initial_roi
        for r in results:
            all_readings.extend(r.readings)
            frames_sampled += r.frames_sampled
            ocr_executed += r.ocr_calls_executed
            ocr_skipped += r.ocr_calls_skipped
            if r.latest_roi is not None:
                latest_roi = r.latest_roi
        return all_readings, {
            "frames_sampled": frames_sampled,
            "ocr_calls_executed": ocr_executed,
            "ocr_calls_skipped": ocr_skipped,
            "segments_processed": len(results),
            "workers_used": workers,
        }, latest_roi

    def _run_segment_batch(
        self,
        video: VideoMetadata,
        batch: list[SegmentSpec],
        initial_roi: Optional[BoundingBox],
        workers: int,
        cancel_event: Optional[threading.Event] = None,
        on_segment_done: Optional[Callable[[SegmentResult], None]] = None,
        on_inner_progress: Optional[Callable[[int, float], None]] = None,
    ) -> tuple[list[SegmentResult], str]:
        """Run a batch of segments in parallel via ProcessPool (true multi-core EasyOCR) or ThreadPool fallback."""
        eff_workers = max(1, min(workers, len(batch)))
        results: list[SegmentResult] = []

        if self._can_use_process_pool(eff_workers):
            torch_threads = compute_torch_threads_per_worker(eff_workers)
            video_dict = video.model_dump()
            roi_dict = initial_roi.model_dump() if initial_roi else None
            cfg_dict = self.config.model_dump()
            parent_cache = VideoOCRCache.for_video(video)
            try:
                pool = ProcessPoolExecutor(max_workers=eff_workers)
                try:
                    futures = {
                        pool.submit(
                            _run_segment_in_process,
                            video_dict,
                            seg.segment_index,
                            seg.start_sec,
                            seg.end_sec,
                            seg.process_end_sec,
                            roi_dict,
                            cfg_dict,
                            torch_threads,
                        ): seg
                        for seg in batch
                    }
                    for fut in as_completed(futures):
                        if cancel_event and cancel_event.is_set():
                            for f in futures:
                                f.cancel()
                            break
                        payload = fut.result()
                        if payload.get("new_cache_entries"):
                            parent_cache.merge_raw(payload["new_cache_entries"])
                        res = SegmentResult(
                            segment_index=payload["segment_index"],
                            readings=[ScoreboardReading.model_validate(r) for r in payload["readings"]],
                            frames_sampled=payload["frames_sampled"],
                            ocr_calls_executed=payload["ocr_calls_executed"],
                            ocr_calls_skipped=payload["ocr_calls_skipped"],
                            latest_roi=BoundingBox.model_validate(payload["latest_roi"]) if payload["latest_roi"] else None,
                        )
                        results.append(res)
                        if on_segment_done:
                            on_segment_done(res)
                finally:
                    pool.shutdown(wait=not (cancel_event and cancel_event.is_set()), cancel_futures=bool(cancel_event and cancel_event.is_set()))
                    parent_cache.save()
                return results, f"process_pool({eff_workers}x{torch_threads}t)"
            except Exception:
                results.clear()

        parent_cache = VideoOCRCache.for_video(video)
        pool = ThreadPoolExecutor(max_workers=eff_workers)
        try:
            futures = {
                pool.submit(
                    self._process_segment_with_retry,
                    video,
                    seg,
                    initial_roi,
                    cancel_event,
                    on_inner_progress,
                    parent_cache,
                ): seg
                for seg in batch
            }
            for fut in as_completed(futures):
                if cancel_event and cancel_event.is_set():
                    for f in futures:
                        f.cancel()
                    pool.shutdown(wait=False, cancel_futures=True)
                    break
                res = fut.result()
                results.append(res)
                if on_segment_done:
                    on_segment_done(res)
        finally:
            if cancel_event and cancel_event.is_set():
                pool.shutdown(wait=False, cancel_futures=True)
            else:
                pool.shutdown(wait=True)
            parent_cache.save()
        return results, f"thread_pool({eff_workers})"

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

        completed = 0
        total = len(segments)
        seg_fracs = [0.0] * total
        prog_lock = threading.Lock()

        def on_inner_progress(seg_idx: int, frac: float) -> None:
            if not progress_cb or (cancel_event and cancel_event.is_set()):
                return
            with prog_lock:
                seg_fracs[seg_idx] = max(seg_fracs[seg_idx], min(1.0, frac))
                overall = sum(seg_fracs) / total
                progress_cb(
                    overall,
                    f"Analyzing segments ({completed}/{total} done, {workers} parallel worker(s))",
                )

        def on_seg_done(res: SegmentResult) -> None:
            nonlocal completed
            with prog_lock:
                seg_fracs[res.segment_index] = 1.0
                completed += 1
                overall = sum(seg_fracs) / total
            if progress_cb and not (cancel_event and cancel_event.is_set()):
                progress_cb(
                    overall,
                    f"Analyzed segment {completed}/{total} ({workers} parallel worker(s))",
                )

        results, _mode = self._run_segment_batch(
            video=video,
            batch=segments,
            initial_roi=initial_roi,
            workers=workers,
            cancel_event=cancel_event,
            on_segment_done=on_seg_done,
            on_inner_progress=on_inner_progress,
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
        ocr_cache: Optional[VideoOCRCache] = None,
        cache_collector: Optional[list[tuple[str, str, list[list]]]] = None,
    ) -> SegmentResult:
        attempts = 0
        max_attempts = 1 + self.config.workers.max_retries
        last_err: Optional[Exception] = None
        while attempts < max_attempts:
            try:
                return self._process_segment(
                    video,
                    seg,
                    initial_roi,
                    cancel_event,
                    inner_progress_cb,
                    ocr_cache=ocr_cache,
                    cache_collector=cache_collector,
                )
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
        ocr_cache: Optional[VideoOCRCache] = None,
        cache_collector: Optional[list[tuple[str, str, list[list]]]] = None,
    ) -> SegmentResult:
        return self._process_segment_opencv(
            video=video,
            seg=seg,
            initial_roi=initial_roi,
            cancel_event=cancel_event,
            inner_progress_cb=inner_progress_cb,
            ocr_cache=ocr_cache,
            cache_collector=cache_collector,
        )

    def analyze_video_until_dismissal(
        self,
        video: VideoMetadata,
        initial_roi: Optional[BoundingBox],
        target_player_name: str,
        target_role: HighlightCategory,
        start_offset_sec: float = 0.0,
        progress_cb: Optional[Callable[[float, str], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> tuple[list[ScoreboardReading], dict[str, int], Optional[BoundingBox], TargetPlayerLiveTracker]:
        """Wave-parallel chronological scan that STOPS immediately once target batter is confirmed out."""
        tracker = TargetPlayerLiveTracker(
            target_player_name=target_player_name,
            target_role=target_role,
            confirm_window_sec=self.config.events.dismissal_confirm_window_sec,
        )
        eff_start = max(0.0, min(float(start_offset_sec), max(0.0, video.duration_sec - 1.0)))
        rel_segments = build_video_segments(
            duration_sec=max(0.0, video.duration_sec - eff_start),
            segment_duration_sec=max(15.0, float(self.config.sampling.segment_duration_sec)),
            overlap_sec=min(float(self.config.sampling.segment_overlap_sec), 10.0),
        )
        segments = [
            SegmentSpec(
                segment_index=s.segment_index,
                start_sec=s.start_sec + eff_start,
                end_sec=s.end_sec + eff_start,
                process_end_sec=min(video.duration_sec, s.process_end_sec + eff_start),
            )
            for s in rel_segments
        ]
        if not segments:
            return [], {
                "frames_sampled": 0,
                "ocr_calls_executed": 0,
                "ocr_calls_skipped": 0,
                "segments_processed": 0,
                "workers_used": 1,
            }, initial_roi, tracker

        workers = min(
            len(segments),
            compute_optimal_workers(
                self.config.workers.max_analysis_workers,
                max_ram_percent=self.config.workers.max_ram_percent,
                task_kind="analysis",
            ),
        )
        workers = max(1, workers)

        all_readings: list[ScoreboardReading] = []
        frames_sampled = 0
        ocr_executed = 0
        ocr_skipped = 0
        segments_processed = 0
        latest_roi = initial_roi
        total = len(segments)

        # Single-worker fast path: instant mid-chunk early stop
        if workers == 1 or len(segments) == 1:
            stop_event = threading.Event()

            def on_reading(reading: ScoreboardReading) -> None:
                if tracker.feed(reading):
                    stop_event.set()

            def on_inner_progress(seg_idx: int, frac: float) -> None:
                if not progress_cb or (cancel_event and cancel_event.is_set()):
                    return
                overall = min(0.99, (seg_idx + frac) / total)
                status_tag = (
                    f"tracking {target_player_name} (entered @{int(tracker.entered_ts)}s)"
                    if tracker.entered_ts is not None
                    else f"searching for {target_player_name} entering field"
                )
                progress_cb(overall, f"Scanning chunk {seg_idx + 1}/{total} — {status_tag}")

            single_cache = VideoOCRCache.for_video(video)
            for seg in segments:
                if (cancel_event and cancel_event.is_set()) or stop_event.is_set():
                    break
                res = self._process_segment_opencv(
                    video=video,
                    seg=seg,
                    initial_roi=latest_roi,
                    cancel_event=cancel_event,
                    inner_progress_cb=on_inner_progress,
                    stop_event=stop_event,
                    on_reading_cb=on_reading,
                    ocr_cache=single_cache,
                )
                single_cache.save()
                all_readings.extend(res.readings)
                frames_sampled += res.frames_sampled
                ocr_executed += res.ocr_calls_executed
                ocr_skipped += res.ocr_calls_skipped
                segments_processed += 1
                if res.latest_roi is not None:
                    latest_roi = res.latest_roi
                if stop_event.is_set():
                    if progress_cb:
                        reason = (tracker.dismissal_type or "out").upper()
                        progress_cb(
                            1.0,
                            f"Stopped early: {target_player_name} confirmed {reason} — skipped remaining video!",
                        )
                    break

            return all_readings, {
                "frames_sampled": frames_sampled,
                "ocr_calls_executed": ocr_executed,
                "ocr_calls_skipped": ocr_skipped,
                "segments_processed": segments_processed,
                "workers_used": 1,
            }, latest_roi, tracker

        # Multi-worker rolling chronological waves: full multi-core parallelism + early stop between waves!
        for wave_start in range(0, total, workers):
            if cancel_event and cancel_event.is_set():
                break
            wave = segments[wave_start : wave_start + workers]
            if progress_cb:
                status_tag = (
                    f"tracking {target_player_name} (entered @{int(tracker.entered_ts)}s)"
                    if tracker.entered_ts is not None
                    else f"searching for {target_player_name}"
                )
                progress_cb(
                    min(0.99, wave_start / total),
                    f"Wave chunks {wave_start + 1}-{wave_start + len(wave)}/{total} ({workers} parallel worker(s)) — {status_tag}",
                )

            wave_results, _mode = self._run_segment_batch(
                video=video,
                batch=wave,
                initial_roi=latest_roi,
                workers=workers,
                cancel_event=cancel_event,
            )
            wave_results.sort(key=lambda r: r.segment_index)

            stopped_early = False
            for res in wave_results:
                frames_sampled += res.frames_sampled
                ocr_executed += res.ocr_calls_executed
                ocr_skipped += res.ocr_calls_skipped
                segments_processed += 1
                if res.latest_roi is not None:
                    latest_roi = res.latest_roi

                # Chronologically feed wave readings to confirm dismissal early
                for rd in sorted(res.readings, key=lambda r: r.timestamp_sec):
                    all_readings.append(rd)
                    if tracker.feed(rd):
                        stopped_early = True
                        break
                if stopped_early:
                    break

            if progress_cb and not (cancel_event and cancel_event.is_set()):
                if stopped_early:
                    reason = (tracker.dismissal_type or "out").upper()
                    progress_cb(
                        1.0,
                        f"Stopped early ({workers} parallel worker(s)): {target_player_name} confirmed {reason} — skipped remaining video!",
                    )
                else:
                    progress_cb(
                        min(0.99, (wave_start + len(wave)) / total),
                        f"Completed {min(total, wave_start + len(wave))}/{total} chunks ({workers} parallel worker(s))",
                    )
            if stopped_early:
                break

        stats = {
            "frames_sampled": frames_sampled,
            "ocr_calls_executed": ocr_executed,
            "ocr_calls_skipped": ocr_skipped,
            "segments_processed": segments_processed,
            "workers_used": workers,
        }
        return all_readings, stats, latest_roi, tracker

    def _process_segment_opencv(
        self,
        video: VideoMetadata,
        seg: SegmentSpec,
        initial_roi: Optional[BoundingBox],
        cancel_event: Optional[threading.Event],
        inner_progress_cb: Optional[Callable[[int, float], None]] = None,
        stop_event: Optional[threading.Event] = None,
        on_reading_cb: Optional[Callable[[ScoreboardReading], None]] = None,
        ocr_cache: Optional[VideoOCRCache] = None,
        cache_collector: Optional[list[tuple[str, str, list[list]]]] = None,
    ) -> SegmentResult:
        cap = cv2.VideoCapture(video.file_path)
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video for segment {seg.segment_index}: {video.file_path}")

        detector = DynamicScoreboardDetector(self.ocr_engine, self.config.scoreboard)
        ocr_session = IncrementalOCRSession(self.ocr_engine)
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
        unchanged_ocr_streak = 0

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or video.fps or 25.0)
            start_frame = max(0, int(round(seg.start_sec * fps)))
            end_frame = max(start_frame, int(math.ceil(seg.process_end_sec * fps)))

            if start_frame > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

            next_sample_ts = seg.start_sec
            current_frame_idx = start_frame

            while current_frame_idx <= end_frame:
                if (cancel_event and cancel_event.is_set()) or (stop_event and stop_event.is_set()):
                    break

                target_frame = int(round(next_sample_ts * fps))
                if target_frame > current_frame_idx:
                    gap = target_frame - current_frame_idx
                    if gap <= int(fps * 1.5):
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

                # Dynamic scoreboard localization if missing (throttled to avoid OCR storms on pre-match/ads)
                if active_roi is None and (actual_ts - last_redetect_ts >= 10.0 or frames_sampled == 1):
                    last_redetect_ts = actual_ts
                    det = detector.detect([frame], cancel_event=cancel_event)
                    if det.bbox is not None:
                        active_roi = det.bbox
                        ocr_session.reset()
                        if det.tokens:
                            ocr_executed += 1
                            reading = self.parser.parse(det.tokens, actual_ts, current_frame_idx - 1, active_roi)
                            readings.append(reading)
                            if on_reading_cb:
                                on_reading_cb(reading)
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
                    ocr_session.reset()
                    if (
                        missing_streak >= self.config.scoreboard.missing_frames_before_redetect
                        and actual_ts - last_redetect_ts >= 15.0
                    ):
                        # Scoreboard might have moved to a new screen position or changed layout!
                        det = detector.detect([frame], cancel_event=cancel_event)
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
                            ocr_session.reset()

                sig = _roi_signature(crop)
                need_ocr = True
                if last_sig is not None and last_reading is not None:
                    mad = _roi_changed_score(sig, last_sig)
                    if mad < self.config.sampling.roi_diff_threshold:
                        need_ocr = False

                if not need_ocr and last_reading is not None:
                    ocr_skipped += 1
                    unchanged_ocr_streak = 0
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
                    cached_tokens = ocr_cache.get_tokens(active_roi, actual_ts, tol_sec=0.35) if ocr_cache is not None else None
                    if cached_tokens is not None:
                        tokens = cached_tokens
                        ocr_skipped += 1
                    else:
                        tokens = ocr_session.read(crop)
                        ocr_executed += 1
                        if ocr_cache is not None:
                            ocr_cache.put_tokens(active_roi, actual_ts, tokens)
                        if cache_collector is not None and active_roi is not None:
                            cache_collector.append((_roi_key(active_roi), f"{round(float(actual_ts), 2):.2f}", _serialize_tokens(tokens)))
                    reading = self.parser.parse(tokens, round(actual_ts, 3), current_frame_idx - 1, active_roi)
                    # Only trigger burst mode if parsed scoreboard stats actually changed
                    if last_reading is not None and _reading_stats_fingerprint(reading) == _reading_stats_fingerprint(last_reading):
                        unchanged_ocr_streak += 1
                    else:
                        unchanged_ocr_streak = 0
                        burst_until_ts = actual_ts + self.config.sampling.burst_duration_sec

                    readings.append(reading)
                    if on_reading_cb:
                        on_reading_cb(reading)
                    last_sig = sig
                    last_reading = reading

                if unchanged_ocr_streak >= 3:
                    # Continuous decorative animation (glow/spinners) with identical stats: back off sampling slightly
                    interval = self.config.sampling.base_sample_interval_sec * 2.0
                elif actual_ts <= burst_until_ts:
                    interval = self.config.sampling.burst_sample_interval_sec
                else:
                    interval = self.config.sampling.base_sample_interval_sec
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
