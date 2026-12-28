"""Delivery timestamp localization around scoreboard update timestamps."""

from __future__ import annotations

from typing import Optional, Sequence

import cv2
import numpy as np

from app.config import EventDetectionConfig
from app.models import BoundingBox, CricketEvent


class DeliveryTimestampLocator:
    """Refines [delivery_start_ts, delivery_end_ts] using temporal motion and scene-cut cues."""

    def __init__(self, config: Optional[EventDetectionConfig] = None) -> None:
        self.config = config or EventDetectionConfig()

    def refine_events(
        self,
        video_path: str,
        events: Sequence[CricketEvent],
        video_duration_sec: float,
        roi: Optional[BoundingBox] = None,
        cancel_event=None,
    ) -> list[CricketEvent]:
        """Refine delivery windows in a single pass over needed event windows."""
        if not events:
            return []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return [self._fallback_clamp(ev, video_duration_sec) for ev in events]

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
            refined: list[CricketEvent] = []
            for ev in events:
                if cancel_event and cancel_event.is_set():
                    break
                refined.append(self._refine_single(cap, fps, ev, video_duration_sec, roi))
            return refined
        finally:
            cap.release()

    def _refine_single(
        self,
        cap: cv2.VideoCapture,
        fps: float,
        ev: CricketEvent,
        duration_sec: float,
        roi: Optional[BoundingBox],
    ) -> CricketEvent:
        change_ts = ev.scoreboard_change_ts
        win_start = max(0.0, change_ts - self.config.lookback_window_sec)
        win_end = min(duration_sec, change_ts + self.config.lookahead_window_sec)

        # Seek ONCE to win_start and step forward with grab() to avoid costly H.264 keyframe re-seeks
        sample_step = 0.35
        step_frames = max(1, int(round(sample_step * fps)))
        start_frame = max(0, int(round(win_start * fps)))
        end_frame = max(start_frame, int(round(win_end * fps)))

        timestamps: list[float] = []
        motion_scores: list[float] = []
        scene_cuts: list[float] = []

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        prev_gray: Optional[np.ndarray] = None
        prev_hist: Optional[np.ndarray] = None

        cur_frame = start_frame
        while cur_frame <= end_frame:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            t = cur_frame / fps

            small = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
            # Mask out the scoreboard ROI so scoreboard animations don't masquerade as ball/player motion
            if roi is not None and roi.frame_width > 0 and roi.frame_height > 0:
                sx1 = int(roi.x / roi.frame_width * 160)
                sy1 = int(roi.y / roi.frame_height * 90)
                sx2 = int((roi.x + roi.width) / roi.frame_width * 160)
                sy2 = int((roi.y + roi.height) / roi.frame_height * 90)
                small[max(0, sy1) : min(90, sy2), max(0, sx1) : min(160, sx2)] = 0

            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
            cv2.normalize(hist, hist)

            if prev_gray is not None and prev_hist is not None:
                diff = float(np.mean(cv2.absdiff(gray, prev_gray))) / 255.0
                corr = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_CORREL))
                timestamps.append(t)
                motion_scores.append(diff)
                if corr < 0.72:
                    scene_cuts.append(t)

            prev_gray = gray
            prev_hist = hist

            cur_frame += 1
            for _ in range(step_frames - 1):
                if cur_frame > end_frame or not cap.grab():
                    break
                cur_frame += 1

        anchor_ts = self._estimate_action_anchor(
            change_ts=change_ts,
            timestamps=timestamps,
            motion_scores=motion_scores,
            scene_cuts=scene_cuts,
        )

        start_ts = max(0.0, anchor_ts - self.config.pre_event_sec)
        end_ts = min(duration_sec, max(anchor_ts + self.config.post_event_sec, change_ts + 2.0))
        if end_ts - start_ts < 2.0:
            end_ts = min(duration_sec, start_ts + 4.0)

        return ev.model_copy(
            update={
                "delivery_start_ts": round(start_ts, 3),
                "delivery_end_ts": round(end_ts, 3),
                "action_anchor_ts": round(anchor_ts, 3),
                "pre_event_sec": self.config.pre_event_sec,
                "post_event_sec": self.config.post_event_sec,
            }
        )

    @staticmethod
    def _estimate_action_anchor(
        change_ts: float,
        timestamps: Sequence[float],
        motion_scores: Sequence[float],
        scene_cuts: Sequence[float],
    ) -> float:
        """Estimate when the live delivery/shot occurred prior to scoreboard update."""
        if not timestamps:
            return max(0.0, change_ts - 4.0)

        # Look for peak live-action motion 1.5s to 12.0s before the scoreboard update
        # (Scoreboard typically updates 2-8s after the delivery outcome)
        candidate_pairs = [
            (ts, sc)
            for ts, sc in zip(timestamps, motion_scores)
            if (change_ts - 12.0) <= ts <= (change_ts - 1.0)
        ]

        # Avoid anchoring inside a late replay cut right before scoreboard update
        late_cuts = [c for c in scene_cuts if (change_ts - 3.5) <= c <= change_ts]
        if late_cuts:
            earliest_late_cut = min(late_cuts)
            pre_cut_pairs = [p for p in candidate_pairs if p[0] < earliest_late_cut]
            if pre_cut_pairs:
                candidate_pairs = pre_cut_pairs

        if candidate_pairs:
            # Find peak motion instant
            peak_ts, peak_val = max(candidate_pairs, key=lambda p: p[1])
            if peak_val > 0.02:
                return peak_ts

        # Default broadcast update lag assumption (~4s before scoreboard updates)
        return max(0.0, change_ts - 4.0)

    def _fallback_clamp(self, ev: CricketEvent, duration_sec: float) -> CricketEvent:
        anchor = max(0.0, ev.scoreboard_change_ts - 4.0)
        start_ts = max(0.0, anchor - self.config.pre_event_sec)
        end_ts = min(duration_sec, max(anchor + self.config.post_event_sec, ev.scoreboard_change_ts + 2.0))
        return ev.model_copy(
            update={
                "delivery_start_ts": round(start_ts, 3),
                "delivery_end_ts": round(end_ts, 3),
                "action_anchor_ts": round(anchor, 3),
                "pre_event_sec": self.config.pre_event_sec,
                "post_event_sec": self.config.post_event_sec,
            }
        )
