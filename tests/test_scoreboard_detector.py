"""Tests for dynamic, position-agnostic scoreboard localization using real EasyOCR."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import ScoreboardDetectionConfig
from app.scoreboard.detector import DynamicScoreboardDetector
from app.scoreboard.ocr_engine import EasyOCREngine
from tests.conftest import draw_scoreboard_card


@pytest.fixture(scope="module")
def real_ocr() -> EasyOCREngine:
    return EasyOCREngine(prefer_gpu=False)


def _make_broadcast_frames(position: str, with_ad: bool = False) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    frames: list[np.ndarray] = []
    gt_box = (0, 0, 0, 0)
    lines = [
        "IND 142/3 (16.4)",
        "KOHLI* 45 (32) | GILL 28 (19)",
        "STARC 3.4-0-18-1",
    ]
    for idx in range(4):
        frame = np.zeros((720, 1280, 3), dtype=np.uint8)
        frame[:, :] = (40, 105, 42)
        # Moving ball/players so background changes across frames while scoreboard persists
        cx = 250 + idx * 140
        cy = 340 + (idx % 2) * 40
        cv_color = (245, 245, 245)
        import cv2
        cv2.circle(frame, (cx, cy), 22, cv_color, -1)

        if with_ad:
            # Place competing promo box at opposite side
            ad_y = 20 if position == "bottom" else 630
            cv2.rectangle(frame, (920, ad_y), (1250, ad_y + 60), (20, 20, 20), -1)
            cv2.putText(frame, "SPONSOR OFFER BUY NOW", (935, ad_y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (235, 235, 235), 1)

        gt_box = draw_scoreboard_card(frame, position, lines)
        frames.append(frame)
    return frames, gt_box


@pytest.mark.parametrize("position", ["bottom", "top", "left", "right", "top-right"])
def test_dynamic_scoreboard_detection_all_positions(real_ocr: EasyOCREngine, position: str) -> None:
    detector = DynamicScoreboardDetector(real_ocr, ScoreboardDetectionConfig(min_confidence=0.30))
    frames, gt = _make_broadcast_frames(position, with_ad=(position == "bottom"))

    result = detector.detect(frames)
    assert result.bbox is not None, f"Failed to detect scoreboard at position={position}"

    # Verify detected ROI significantly overlaps the rendered scoreboard
    gx, gy, gw, gh = gt
    bx, by, bw, bh = result.bbox.as_tuple()
    ix1 = max(gx, bx)
    iy1 = max(gy, by)
    ix2 = min(gx + gw, bx + bw)
    iy2 = min(gy + gh, by + bh)
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    assert inter > 0.35 * (gw * gh), f"Detected box {result.bbox} did not cover GT {gt} at {position}"

    if position in ("top", "bottom", "left", "right"):
        assert position in result.bbox.position_label


def test_missing_scoreboard_visibility_check() -> None:
    blank_field = np.full((120, 400, 3), (45, 110, 45), dtype=np.uint8)
    assert DynamicScoreboardDetector.is_roi_visually_present(blank_field) is False

    frames, gt = _make_broadcast_frames("bottom")
    gx, gy, gw, gh = gt
    crop = frames[0][gy : gy + gh, gx : gx + gw]
    assert DynamicScoreboardDetector.is_roi_visually_present(crop) is True
