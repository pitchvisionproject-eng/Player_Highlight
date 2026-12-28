"""Orchestrates dynamic scoreboard detection, parallel analysis, event detection, clipping, and stitching."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Callable, Optional

import cv2

from app.config import AppConfig, JOBS_DIR
from app.events.detector import ScoreboardEventDetector, filter_events_for_target_player
from app.events.state_tracker import MatchStateSynchronizer
from app.events.timestamp_locator import DeliveryTimestampLocator
from app.models import (
    BenchmarkStats,
    CricketEvent,
    EventType,
    HighlightCategory,
    HighlightEventMode,
    HighlightJob,
    JobStage,
    PlayerRecord,
    PlayerRole,
)
from app.scoreboard.detector import DynamicScoreboardDetector
from app.scoreboard.ocr_engine import OCREngine, create_ocr_engine
from app.scoreboard.parser import PlayerRegistry, match_player_name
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
        self.ocr_engine = ocr_engine or create_ocr_engine(
            backend=self.config.workers.ocr_backend,
            prefer_gpu=self.config.workers.prefer_gpu,
            max_canvas_size=self.config.workers.ocr_canvas_size,
        )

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

        def persist(force: bool = False) -> None:
            if not save_cb:
                return
            if not force and cancel_event and cancel_event.is_set():
                return
            save_cb(job)

        def cancelled_exit() -> HighlightJob:
            job.stage = JobStage.CANCELLED
            job.progress.current_message = "Cancelled by admin"
            persist(force=True)
            return job

        try:
            if cancel_event and cancel_event.is_set():
                return cancelled_exit()

            # 1. Probe video
            job.stage = JobStage.PROBING
            job.progress.current_message = "Inspecting video metadata..."
            persist()

            video = probe_video(video_path)
            job.video = video
            persist()
            if cancel_event and cancel_event.is_set():
                return cancelled_exit()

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
            if cancel_event and cancel_event.is_set():
                return cancelled_exit()

            detector = DynamicScoreboardDetector(self.ocr_engine, self.config.scoreboard)
            det = detector.detect(probe_frames, cancel_event=cancel_event)
            if cancel_event and cancel_event.is_set():
                return cancelled_exit()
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

            # 3. Segment analysis (chronological early-stop when tracking a target batter with stop_when_out=True)
            job.stage = JobStage.ANALYZING_SEGMENTS
            job.progress.player_identification_status = "identifying"
            target_name = (job.requested_player_name or "").strip()
            effective_role = job.target_role or (
                job.highlight_category
                if job.highlight_category in (HighlightCategory.BATTER, HighlightCategory.BOWLER)
                else None
            )
            use_early_stop = bool(
                target_name
                and effective_role == HighlightCategory.BATTER
                and job.stop_when_out
            )
            if use_early_stop:
                job.progress.current_message = (
                    f"Tracking {target_name} (BATTER) from entry until out (early-stop enabled)..."
                )
            elif target_name and effective_role == HighlightCategory.BOWLER:
                job.progress.current_message = (
                    f"Analyzing video for {target_name} (BOWLER) — capturing every ball of each over bowled..."
                )
            else:
                job.progress.current_message = "Running parallel segment analysis & adaptive OCR..."
            persist()

            analyzer = ParallelSegmentAnalyzer(self.ocr_engine, self.config)

            def on_seg_progress(frac: float, msg: str) -> None:
                job.progress.analysis_progress = round(frac * 100.0, 1)
                job.progress.current_message = msg
                persist()

            live_tracker = None
            coarse_frames = 0
            coarse_ocr = 0
            can_coarse = bool(
                target_name
                and effective_role in (HighlightCategory.BATTER, HighlightCategory.BOWLER)
                and self.config.sampling.use_coarse_to_fine
                and video.duration_sec >= 300.0
                and det.bbox is not None
            )
            if use_early_stop:
                start_offset = 0.0
                if can_coarse:
                    windows, coarse_frames, coarse_ocr = analyzer.coarse_locate_player_windows(
                        video=video,
                        initial_roi=det.bbox,
                        target_player_name=target_name,
                        target_role=effective_role,
                        stride_sec=self.config.sampling.coarse_stride_sec,
                        progress_cb=on_seg_progress,
                        cancel_event=cancel_event,
                    )
                    if cancel_event and cancel_event.is_set():
                        return cancelled_exit()
                    if windows:
                        start_offset = windows[0][0]
                raw_readings, seg_stats, latest_roi, live_tracker = analyzer.analyze_video_until_dismissal(
                    video=video,
                    initial_roi=det.bbox,
                    target_player_name=target_name,
                    target_role=effective_role,
                    start_offset_sec=start_offset,
                    progress_cb=on_seg_progress,
                    cancel_event=cancel_event,
                )
            elif can_coarse and effective_role == HighlightCategory.BOWLER:
                windows, coarse_frames, coarse_ocr = analyzer.coarse_locate_player_windows(
                    video=video,
                    initial_roi=det.bbox,
                    target_player_name=target_name,
                    target_role=effective_role,
                    stride_sec=self.config.sampling.coarse_stride_sec,
                    progress_cb=on_seg_progress,
                    cancel_event=cancel_event,
                )
                if cancel_event and cancel_event.is_set():
                    return cancelled_exit()
                if windows:
                    raw_readings, seg_stats, latest_roi = analyzer.analyze_video_windows(
                        video=video,
                        initial_roi=det.bbox,
                        windows=windows,
                        progress_cb=on_seg_progress,
                        cancel_event=cancel_event,
                    )
                else:
                    raw_readings, seg_stats, latest_roi = [], {
                        "frames_sampled": 0,
                        "ocr_calls_executed": 0,
                        "ocr_calls_skipped": 0,
                        "segments_processed": 0,
                        "workers_used": 1,
                    }, det.bbox
            else:
                raw_readings, seg_stats, latest_roi = analyzer.analyze_video(
                    video=video,
                    initial_roi=det.bbox,
                    progress_cb=on_seg_progress,
                    cancel_event=cancel_event,
                )
            seg_stats["frames_sampled"] = seg_stats.get("frames_sampled", 0) + coarse_frames
            seg_stats["ocr_calls_executed"] = seg_stats.get("ocr_calls_executed", 0) + coarse_ocr
            if cancel_event and cancel_event.is_set():
                return cancelled_exit()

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

            protected = {e.primary_player_id for e in events} | {
                e.secondary_player_id for e in events if e.secondary_player_id
            }
            job.players = registry.get_all(prune_phantom=True, protected_ids=protected)
            events = self._ensure_player_entry_events(
                players=job.players,
                events=events,
                duration_sec=video.duration_sec,
            )

            # Match requested target player using full-name / initial-surname / alias matching
            matched_target_player: Optional[PlayerRecord] = None
            if target_name:
                best_score = 0.0
                for p in job.players:
                    score = match_player_name(target_name, p.canonical_name, p.aliases)
                    if score > best_score:
                        best_score = score
                        matched_target_player = p
                if best_score < 0.80:
                    matched_target_player = None

                if matched_target_player is not None:
                    job.target_player_id = matched_target_player.player_id
                    job.target_player_found = True
                    job.selected_player_ids = [matched_target_player.player_id]
                    role_to_use = effective_role or HighlightCategory.BATTER
                    targeted_events, dismissal_ev = filter_events_for_target_player(
                        events=events,
                        player_id=matched_target_player.player_id,
                        target_role=role_to_use,
                    )
                    events = targeted_events
                    job.tracking_started_ts = (
                        events[0].scoreboard_change_ts
                        if events
                        else (
                            matched_target_player.first_bowler_seen_sec
                            if role_to_use == HighlightCategory.BOWLER
                            else matched_target_player.first_batter_seen_sec
                        )
                    )
                    if role_to_use == HighlightCategory.BATTER:
                        if dismissal_ev is not None:
                            job.dismissal_type = dismissal_ev.dismissal_type or (
                                "run_out" if dismissal_ev.event_type == EventType.RUN_OUT else "wicket"
                            )
                            job.stop_reason = f"dismissed_{job.dismissal_type}"
                            job.tracking_stopped_ts = dismissal_ev.scoreboard_change_ts
                            job.skipped_video_sec = round(
                                max(0.0, video.duration_sec - dismissal_ev.scoreboard_change_ts), 1
                            )
                        elif live_tracker and live_tracker.stop_reason == "innings_ended":
                            job.stop_reason = "innings_ended"
                            job.tracking_stopped_ts = live_tracker.dismissed_ts or (
                                events[-1].scoreboard_change_ts if events else video.duration_sec
                            )
                            job.skipped_video_sec = round(
                                max(0.0, video.duration_sec - (job.tracking_stopped_ts or video.duration_sec)), 1
                            )
                        else:
                            job.stop_reason = "not_out"
                            job.tracking_stopped_ts = events[-1].scoreboard_change_ts if events else video.duration_sec
                            job.skipped_video_sec = 0.0
                    else:
                        distinct_overs = {e.over_number for e in events if e.over_number is not None}
                        job.active_spell_count = len(distinct_overs)
                        job.stop_reason = "end_of_video"
                        job.tracking_stopped_ts = events[-1].scoreboard_change_ts if events else video.duration_sec
                else:
                    job.target_player_found = False
                    job.stop_reason = "player_not_found"
                    events = []

            # Refine delivery timestamps around scoreboard updates (only on kept events -> much faster!)
            locator = DeliveryTimestampLocator(self.config.events)
            refined_events = locator.refine_events(
                video_path=video.file_path,
                events=events,
                video_duration_sec=video.duration_sec,
                roi=job.detected_roi,
                cancel_event=cancel_event,
            )
            if cancel_event and cancel_event.is_set():
                return cancelled_exit()

            job.events = refined_events
            if target_name and matched_target_player is not None:
                job.progress.player_identification_status = (
                    f"matched {matched_target_player.canonical_name} ({(effective_role or HighlightCategory.BATTER).value.upper()})"
                )
            elif target_name:
                job.progress.player_identification_status = f"'{target_name}' not found on scoreboard"
            else:
                job.progress.player_identification_status = f"identified {len(job.players)} player(s)"
            job.progress.event_detection_progress = 100.0
            persist()

            if analyze_only:
                elapsed = max(0.001, time.perf_counter() - t0)
                job.benchmark = self._build_benchmark(video.duration_sec, elapsed, seg_stats)
                job.stage = JobStage.AWAITING_REVIEW
                if target_name and not job.target_player_found:
                    job.progress.current_message = (
                        f"Player '{target_name}' was not detected on the scoreboard. "
                        f"Found {len(job.players)} player(s) instead."
                    )
                elif job.stop_reason and job.stop_reason.startswith("dismissed_"):
                    dis_lbl = (job.dismissal_type or "out").replace("_", " ").upper()
                    job.progress.current_message = (
                        f"Stopped early! {matched_target_player.canonical_name} is OUT ({dis_lbl}) — "
                        f"{len(job.events)} labeled clip(s) ready to review & edit Pre/Post timing "
                        f"(skipped {int(job.skipped_video_sec)}s of remaining video)."
                    )
                else:
                    who = matched_target_player.canonical_name if matched_target_player else f"{len(job.players)} player(s)"
                    job.progress.current_message = (
                        f"Analysis complete for {who}: {len(job.events)} labeled clip(s) ready. "
                        "Review & edit Pre/Post timing below, then click Combine All Clips."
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
            if cancel_event and cancel_event.is_set():
                return cancelled_exit()
            job.stage = JobStage.FAILED
            job.error = str(exc)
            job.progress.current_message = f"Failed: {exc}"
            persist(force=True)
            raise

    def generate_highlights_from_events(
        self,
        job: HighlightJob,
        category: HighlightCategory,
        selected_player_ids: Optional[list[str]] = None,
        highlight_event_mode: Optional[HighlightEventMode] = None,
        selected_event_types: Optional[list[EventType]] = None,
        selected_event_ids: Optional[list[str]] = None,
        include_player_journey: Optional[bool] = None,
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
        if selected_player_ids is not None:
            job.selected_player_ids = list(selected_player_ids)
        if selected_event_types is not None:
            job.selected_event_types = list(selected_event_types)
        if selected_event_ids is not None:
            job.selected_event_ids = list(selected_event_ids)
        if include_player_journey is not None:
            job.include_player_journey = include_player_journey

        def persist(force: bool = False) -> None:
            if not save_cb:
                return
            if not force and cancel_event and cancel_event.is_set():
                return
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
            selected_event_types=selected_event_types,
            selected_event_ids=selected_event_ids,
            include_player_journey=job.include_player_journey if (selected_event_ids is not None or selected_event_types is not None) else False,
            burn_labels=job.burn_labels,
            progress_cb=on_clip,
            cancel_event=cancel_event,
        )
        job.clips = clips
        job.progress.clipping_progress = 100.0

        if cancel_event and cancel_event.is_set():
            job.stage = JobStage.CANCELLED
            job.progress.current_message = "Cancelled by admin"
            persist(force=True)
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
            generate_both_reels=job.generate_both_reels,
            events=job.events,
        )
        job.highlights = reels
        job.progress.stitching_progress = 100.0
        job.stage = JobStage.COMPLETED
        job.progress.current_message = (
            f"Completed: {len(reels)} highlight reel(s) generated from {len(clips)} clip(s)"
        )
        persist()
        return job

    def _ensure_player_entry_events(
        self,
        players: list[PlayerRecord],
        events: list[CricketEvent],
        duration_sec: float,
    ) -> list[CricketEvent]:
        """Ensure every batter AND bowler has an opening clip at their earliest scoreboard appearance."""
        import uuid

        existing_batter_entries = {
            ev.primary_player_id
            for ev in events
            if ev.event_type == EventType.PLAYER_ENTRY and ev.category == HighlightCategory.BATTER
        }
        existing_bowler_entries = {
            ev.primary_player_id
            for ev in events
            if ev.event_type == EventType.PLAYER_ENTRY and ev.category == HighlightCategory.BOWLER
        }
        batter_events_by_pid: dict[str, list[CricketEvent]] = {}
        bowler_events_by_pid: dict[str, list[CricketEvent]] = {}
        for ev in events:
            if ev.category == HighlightCategory.BATTER:
                batter_events_by_pid.setdefault(ev.primary_player_id, []).append(ev)
            elif ev.category == HighlightCategory.BOWLER:
                bowler_events_by_pid.setdefault(ev.primary_player_id, []).append(ev)
            if ev.secondary_player_id:
                bowler_events_by_pid.setdefault(ev.secondary_player_id, []).append(ev)

        pre_sec = self.config.events.pre_event_sec
        post_sec = self.config.events.post_event_sec
        added: list[CricketEvent] = []
        for p in players:
            is_batter = (
                p.first_batter_seen_sec is not None
                or p.latest_balls > 0
                or p.latest_runs > 0
                or p.player_id in batter_events_by_pid
            )
            if is_batter and p.player_id not in existing_batter_entries:
                entry_ts = p.first_batter_seen_sec if p.first_batter_seen_sec is not None else p.first_seen_sec
                anchor = max(0.0, min(duration_sec, entry_ts))
                start_ts = max(0.0, anchor - pre_sec)
                end_ts = min(duration_sec, max(start_ts + 1.0, anchor + post_sec))
                first_ev = min(batter_events_by_pid.get(p.player_id, []), key=lambda e: e.scoreboard_change_ts, default=None)
                added.append(
                    CricketEvent(
                        event_id=f"ev_{uuid.uuid4().hex[:10]}",
                        event_type=EventType.PLAYER_ENTRY,
                        category=HighlightCategory.BATTER,
                        primary_player_id=p.player_id,
                        primary_player_name=p.canonical_name,
                        involved_players=[p.canonical_name],
                        scoreboard_change_ts=round(anchor, 3),
                        delivery_start_ts=round(start_ts, 3),
                        delivery_end_ts=round(end_ts, 3),
                        action_anchor_ts=round(anchor, 3),
                        pre_event_sec=pre_sec,
                        post_event_sec=post_sec,
                        over_number=first_ev.over_number if first_ev else None,
                        over_ball=first_ev.over_ball if first_ev else None,
                        event_subtype="player_entry",
                        label="OPENING / ENTRY",
                        description=f"{p.canonical_name} enters / opens innings on scoreboard",
                        confidence=round(max(0.75, p.confidence), 4),
                    )
                )

            is_bowler = (
                p.first_bowler_seen_sec is not None
                or p.latest_overs > 0
                or p.latest_wickets > 0
                or p.latest_runs_conceded > 0
                or p.player_id in bowler_events_by_pid
            )
            if is_bowler and p.player_id not in existing_bowler_entries:
                entry_ts = p.first_bowler_seen_sec if p.first_bowler_seen_sec is not None else p.first_seen_sec
                anchor = max(0.0, min(duration_sec, entry_ts))
                start_ts = max(0.0, anchor - pre_sec)
                end_ts = min(duration_sec, max(start_ts + 1.0, anchor + post_sec))
                first_bev = min(bowler_events_by_pid.get(p.player_id, []), key=lambda e: e.scoreboard_change_ts, default=None)
                added.append(
                    CricketEvent(
                        event_id=f"ev_{uuid.uuid4().hex[:10]}",
                        event_type=EventType.PLAYER_ENTRY,
                        category=HighlightCategory.BOWLER,
                        primary_player_id=p.player_id,
                        primary_player_name=p.canonical_name,
                        involved_players=[p.canonical_name],
                        scoreboard_change_ts=round(anchor, 3),
                        delivery_start_ts=round(start_ts, 3),
                        delivery_end_ts=round(end_ts, 3),
                        action_anchor_ts=round(anchor, 3),
                        pre_event_sec=pre_sec,
                        post_event_sec=post_sec,
                        over_number=first_bev.over_number if first_bev else None,
                        over_ball=first_bev.over_ball if first_bev else None,
                        event_subtype="spell_start",
                        label="SPELL START",
                        description=f"{p.canonical_name} starts bowling spell on scoreboard",
                        confidence=round(max(0.75, p.confidence), 4),
                    )
                )
        if not added:
            return events
        combined = list(events) + added
        combined.sort(key=lambda e: (e.scoreboard_change_ts, 0 if e.event_type == EventType.PLAYER_ENTRY else 1))
        return combined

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
