"""Orchestrates dynamic scoreboard detection, parallel analysis, event detection, clipping, and stitching."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2

from app.config import AppConfig, JOBS_DIR
from app.events.detector import ScoreboardEventDetector
from app.events.state_tracker import MatchStateSynchronizer
from app.events.timestamp_locator import DeliveryTimestampLocator
from app.models import (
    BenchmarkStats,
    HighlightCategory,
    HighlightEventMode,
    HighlightJob,
    JobStage,
)
from app.scoreboard.detector import DynamicScoreboardDetector
from app.scoreboard.ocr_engine import EasyOCREngine, OCREngine
from app.scoreboard.parser import PlayerRegistry
from app.video.clipper import ParallelVideoClipper
from app.video.probe import probe_video
from app.video.reader import ParallelSegmentAnalyzer, sample_probe_frames
from app.video.stitcher import HighlightStitcher


class HighlightPipelineOrchestrator:
    """Runs the complete scoreboard-based cricket highlight generation pipeline."""

    def __init__(
        self,
        config: Optional[AppConfig] = None,
        ocr_engine: Optional[OCREngine] = None,
    ) -> None:
        self.config = config or AppConfig()
        self.ocr_engine = ocr_engine or EasyOCREngine(prefer_gpu=self.config.workers.prefer_gpu)

    def run_full_pipeline(
        self,
        job: HighlightJob,
        video_path: str | Path,
        save_cb: Optional[Callable[[HighlightJob], None]] = None,
        cancel_event: Optional[threading.Event] = None,
        analyze_only: bool = False,
    ) -> HighlightJob:
        t0 = time.perf_counter()
        job_dir = JOBS_DIR / job.job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        def persist() -> None:
            if save_cb:
                save_cb(job)

        try:
            # 1. Probe video
            job.stage = JobStage.PROBING
            job.progress.current_message = "Inspecting video metadata..."
            persist()

            video = probe_video(video_path)
            job.video = video
            persist()

            # 2. Dynamic scoreboard localization
            job.stage = JobStage.DETECTING_SCOREBOARD
            job.progress.scoreboard_status = "detecting"
            job.progress.current_message = "Dynamically locating scoreboard region..."
            persist()

            probe_frames = sample_probe_frames(
                video.file_path,
                video.duration_sec,
                count=self.config.scoreboard.initial_probe_frames,
            )
            detector = DynamicScoreboardDetector(self.ocr_engine, self.config.scoreboard)
            det = detector.detect(probe_frames)
            job.detected_roi = det.bbox
            if det.bbox is not None and probe_frames:
                job.progress.scoreboard_status = (
                    f"detected ({det.bbox.position_label}, {det.bbox.layout_orientation}, "
                    f"conf={det.confidence:.2f})"
                )
                preview_frame = probe_frames[len(probe_frames) // 2].copy()
                b = det.bbox
                cv2.rectangle(preview_frame, (b.x, b.y), (b.x + b.width, b.y + b.height), (0, 230, 118), 3)
                preview_path = job_dir / "roi_preview.jpg"
                cv2.imwrite(str(preview_path), preview_frame)
                job.roi_preview_path = str(preview_path.resolve())
            else:
                job.progress.scoreboard_status = "searching_in_segments"
            persist()

            # 3. Parallel segment analysis
            job.stage = JobStage.ANALYZING_SEGMENTS
            job.progress.player_identification_status = "identifying"
            job.progress.current_message = "Running parallel segment analysis & adaptive OCR..."
            persist()

            analyzer = ParallelSegmentAnalyzer(self.ocr_engine, self.config)

            def on_seg_progress(frac: float, msg: str) -> None:
                job.progress.analysis_progress = round(frac * 100.0, 1)
                job.progress.current_message = msg
                persist()

            raw_readings, seg_stats, latest_roi = analyzer.analyze_video(
                video=video,
                initial_roi=det.bbox,
                progress_cb=on_seg_progress,
                cancel_event=cancel_event,
            )
            if cancel_event and cancel_event.is_set():
                job.stage = JobStage.CANCELLED
                job.progress.current_message = "Cancelled by admin"
                persist()
                return job

            if job.detected_roi is None and latest_roi is not None:
                job.detected_roi = latest_roi
                job.progress.scoreboard_status = (
                    f"detected ({latest_roi.position_label}, {latest_roi.layout_orientation})"
                )

            # 4. Synchronize readings & detect events
            job.stage = JobStage.DETECTING_EVENTS
            job.progress.analysis_progress = 100.0
            job.progress.current_message = "Synchronizing match state and detecting cricket events..."
            persist()

            synced = MatchStateSynchronizer.merge_and_deduplicate(raw_readings)
            cleaned = MatchStateSynchronizer.filter_glitches(synced)

            registry = PlayerRegistry()
            ev_detector = ScoreboardEventDetector(registry=registry, config=self.config.events)
            events = ev_detector.detect_events(cleaned)

            # Refine delivery timestamps around scoreboard updates
            locator = DeliveryTimestampLocator(self.config.events)
            refined_events = locator.refine_events(
                video_path=video.file_path,
                events=events,
                video_duration_sec=video.duration_sec,
                roi=job.detected_roi,
            )

            protected = {e.primary_player_id for e in refined_events} | {
                e.secondary_player_id for e in refined_events if e.secondary_player_id
            }
            job.players = registry.get_all(prune_phantom=True, protected_ids=protected)
            job.events = refined_events
            job.progress.player_identification_status = f"identified {len(job.players)} player(s)"
            job.progress.event_detection_progress = 100.0
            persist()

            if analyze_only:
                elapsed = max(0.001, time.perf_counter() - t0)
                job.benchmark = self._build_benchmark(video.duration_sec, elapsed, seg_stats)
                job.stage = JobStage.COMPLETED
                job.progress.current_message = (
                    f"Analysis complete: {len(job.players)} player(s), {len(job.events)} event(s)"
                )
                persist()
                return job

            # 5 & 6. Clip and stitch highlights
            self.generate_highlights_from_events(
                job=job,
                category=job.highlight_category,
                selected_player_ids=job.selected_player_ids,
                highlight_event_mode=job.highlight_event_mode,
                save_cb=save_cb,
                cancel_event=cancel_event,
            )

            elapsed = max(0.001, time.perf_counter() - t0)
            job.benchmark = self._build_benchmark(video.duration_sec, elapsed, seg_stats)
            persist()
            return job

        except Exception as exc:
            job.stage = JobStage.FAILED
            job.error = str(exc)
            job.progress.current_message = f"Failed: {exc}"
            persist()
            raise

    def generate_highlights_from_events(
        self,
        job: HighlightJob,
        category: HighlightCategory,
        selected_player_ids: Optional[list[str]] = None,
        highlight_event_mode: Optional[HighlightEventMode] = None,
        save_cb: Optional[Callable[[HighlightJob], None]] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> HighlightJob:
        if job.video is None:
            raise RuntimeError("Video metadata missing; run analysis first.")

        job_dir = JOBS_DIR / job.job_id
        clips_dir = job_dir / "clips"
        highlights_dir = job_dir / "highlights"
        job.highlight_category = category
        if highlight_event_mode is not None:
            job.highlight_event_mode = highlight_event_mode
        job.selected_player_ids = list(selected_player_ids or [])

        def persist() -> None:
            if save_cb:
                save_cb(job)

        job.stage = JobStage.CLIPPING
        job.progress.clipping_progress = 0.0
        job.progress.stitching_progress = 0.0
        job.progress.current_message = "Extracting event video clips in parallel..."
        persist()

        clipper = ParallelVideoClipper(self.config.workers)

        def on_clip(frac: float, msg: str) -> None:
            job.progress.clipping_progress = round(frac * 100.0, 1)
            job.progress.current_message = msg
            persist()

        clips = clipper.extract_clips(
            video=job.video,
            events=job.events,
            output_dir=clips_dir,
            target_category=category,
            selected_player_ids=job.selected_player_ids,
            highlight_event_mode=job.highlight_event_mode,
            progress_cb=on_clip,
        )
        job.clips = clips
        job.progress.clipping_progress = 100.0

        if cancel_event and cancel_event.is_set():
            job.stage = JobStage.CANCELLED
            persist()
            return job

        job.stage = JobStage.STITCHING
        job.progress.current_message = "Stitching chronological player highlight reels..."
        persist()

        stitcher = HighlightStitcher()

        def on_stitch(frac: float, msg: str) -> None:
            job.progress.stitching_progress = round(frac * 100.0, 1)
            job.progress.current_message = msg
            persist()

        reels = stitcher.stitch_all(
            clips=clips,
            output_dir=highlights_dir,
            has_audio=job.video.has_audio,
            progress_cb=on_stitch,
        )
        job.highlights = reels
        job.progress.stitching_progress = 100.0
        job.stage = JobStage.COMPLETED
        job.progress.current_message = (
            f"Completed: {len(reels)} highlight reel(s) generated from {len(clips)} clip(s)"
        )
        persist()
        return job

    @staticmethod
    def _build_benchmark(duration_sec: float, elapsed_sec: float, seg_stats: dict[str, int]) -> BenchmarkStats:
        speedup = duration_sec / elapsed_sec if elapsed_sec > 0 else 0.0
        proj_1h_min = (3600.0 / speedup) / 60.0 if speedup > 0 else 0.0
        proj_6h_hr = (21600.0 / speedup) / 3600.0 if speedup > 0 else 0.0
        return BenchmarkStats(
            video_duration_sec=round(duration_sec, 2),
            total_elapsed_sec=round(elapsed_sec, 3),
            frames_sampled=seg_stats.get("frames_sampled", 0),
            ocr_calls_executed=seg_stats.get("ocr_calls_executed", 0),
            ocr_calls_skipped_by_cache=seg_stats.get("ocr_calls_skipped", 0),
            segments_processed=seg_stats.get("segments_processed", 0),
            workers_used=seg_stats.get("workers_used", 1),
            realtime_speedup=round(speedup, 2),
            projected_1h_minutes=round(proj_1h_min, 2),
            projected_6h_hours=round(proj_6h_hr, 2),
        )
