"""Dynamic, position-agnostic cricket scoreboard localization and tracking."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np

from app.config import ScoreboardDetectionConfig
from app.models import BoundingBox
from app.scoreboard.ocr_engine import OCREngine, OCRToken

_SCORE_RE = re.compile(r"\b\d{1,3}\s*[/\-]\s*\d{1,2}\b")
_OVERS_RE = re.compile(r"\b(?:ov(?:ers?)?|o)\s*[:.]?\s*\d{1,2}(?:\.[0-5])?\b|\b\d{1,2}\.[0-5]\b", re.I)
_BALLS_PAREN_RE = re.compile(r"\b\d{1,3}\s*\(\s*\d{1,3}\s*\)")
_CRICKET_WORDS_RE = re.compile(
    r"\b(?:ov|overs?|crr|rrr|rr|target|vs|bat|batter|bowl|bowler|wickets?|runs?|extras?|econ|sr|4s|6s|ind|aus|eng|pak|nz|sa|sl|wi|ban|afg|csk|mi|rcb|kkr|rr|dc|pbks|srh|gt|lsg)\b",
    re.I,
)
_BOWLER_WR_RE = re.compile(r"(?<![0-9])\d{1,2}\s*-\s*\d{1,3}\b")
_PROMO_WORDS_RE = re.compile(
    r"\b(?:subscribe|sponsor|sponsored|download|offer|sale|advertisement|promo|watch\s+live|app\s+store)\b",
    re.I,
)


def classify_position_label(x: int, y: int, w: int, h: int, frame_w: int, frame_h: int) -> tuple[str, str]:
    """Classify scoreboard placement and layout orientation dynamically."""
    if frame_w <= 0 or frame_h <= 0:
        return "unknown", "horizontal"

    cx = (x + w / 2.0) / frame_w
    cy = (y + h / 2.0) / frame_h
    w_ratio = w / frame_w
    h_ratio = h / frame_h

    if h > w * 1.15 or (h_ratio > 0.25 and w_ratio < 0.35):
        orientation = "vertical"
    elif w_ratio >= 0.45 and h_ratio <= 0.26:
        orientation = "horizontal"
    else:
        orientation = "compact"

    if w_ratio >= 0.45:
        if cy < 0.32:
            pos = "top"
        elif cy > 0.68:
            pos = "bottom"
        else:
            pos = "center"
    elif h_ratio >= 0.32 and w_ratio < 0.42:
        if cx < 0.35:
            pos = "left"
        elif cx > 0.65:
            pos = "right"
        else:
            pos = "center"
    else:
        v_part = "top" if cy < 0.40 else ("bottom" if cy > 0.60 else "middle")
        h_part = "left" if cx < 0.40 else ("right" if cx > 0.60 else "center")
        if v_part == "middle" and h_part in ("left", "right"):
            pos = h_part
        elif h_part == "center" and v_part in ("top", "bottom"):
            pos = v_part
        elif v_part == "middle" and h_part == "center":
            pos = "center"
        else:
            pos = f"{v_part}-{h_part}"

    return pos, orientation


def score_cricket_tokens(tokens: Sequence[OCRToken]) -> tuple[float, dict[str, float]]:
    """Score OCR tokens for cricket scoreboard likelihood vs generic banners/ads."""
    if not tokens:
        return 0.0, {"score_matches": 0, "overs_matches": 0, "digits": 0, "words": 0, "player_signals": 0, "raw_score": 0.0}

    joined = " ".join(t.text for t in tokens)
    avg_conf = sum(t.confidence for t in tokens) / len(tokens)

    score_matches = len(_SCORE_RE.findall(joined))
    overs_matches = len(_OVERS_RE.findall(joined))
    # Exclude partnership labels like P'SHIP 27(23) / 'SHIP 27(23) from player-stats signal count
    joined_no_pship = re.sub(r"(?:\bP['’]?|['’])?SHIP\s*\d+\s*\(\s*\d+\s*\)", "", joined, flags=re.I)
    balls_paren_matches = len(_BALLS_PAREN_RE.findall(joined_no_pship))
    bowler_wr_matches = len(_BOWLER_WR_RE.findall(joined))
    cricket_words = len(_CRICKET_WORDS_RE.findall(joined))
    promo_words = len(_PROMO_WORDS_RE.findall(joined))

    digit_tokens = sum(1 for t in tokens if any(c.isdigit() for c in t.text))
    alpha_tokens = sum(1 for t in tokens if sum(c.isalpha() for c in t.text) >= 2)
    star_markers = sum(1 for t in tokens if "*" in t.text or ">" in t.text)

    score = 0.0
    score += min(score_matches, 2) * 0.24
    score += min(overs_matches, 2) * 0.14
    score += min(balls_paren_matches, 3) * 0.22
    score += min(bowler_wr_matches, 2) * 0.18
    score += min(cricket_words, 4) * 0.08
    score += min(digit_tokens, 6) * 0.045
    score += min(alpha_tokens, 5) * 0.045
    score += min(star_markers, 2) * 0.05
    score += avg_conf * 0.15
    score -= promo_words * 0.30

    # Require both letters (names/teams) and numbers (scores/overs) for strong confidence
    if digit_tokens == 0 or alpha_tokens == 0:
        score *= 0.45

    player_signals = balls_paren_matches + bowler_wr_matches
    clamped = max(0.0, min(1.0, score))
    return clamped, {
        "score_matches": score_matches,
        "overs_matches": overs_matches,
        "digits": digit_tokens,
        "words": alpha_tokens,
        "player_signals": player_signals,
        "raw_score": max(0.0, score),
    }


def _iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter <= 0:
        return 0.0
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _merge_boxes(boxes: list[tuple[int, int, int, int, float]], iou_thresh: float = 0.42) -> list[tuple[int, int, int, int, float]]:
    if not boxes:
        return []
    ordered = sorted(boxes, key=lambda b: b[4], reverse=True)
    kept: list[tuple[int, int, int, int, float]] = []
    for box in ordered:
        bx, by, bw, bh, bscore = box
        if any(_iou((bx, by, bw, bh), (kx, ky, kw, kh)) >= iou_thresh for kx, ky, kw, kh, _ in kept):
            continue
        kept.append(box)
    return kept


def _merge_horizontal_bands(
    boxes: list[tuple[int, int, int, int, float]],
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int, float]]:
    """Merge horizontally aligned sub-boxes (e.g. left batter block + right bowler block in a ticker)."""
    if len(boxes) <= 1:
        return boxes
    merged = list(boxes)
    changed = True
    max_gap = max(40, int(frame_w * 0.22))
    while changed:
        changed = False
        next_list: list[tuple[int, int, int, int, float]] = []
        used = [False] * len(merged)
        for i in range(len(merged)):
            if used[i]:
                continue
            ax, ay, aw, ah, ascore = merged[i]
            for j in range(i + 1, len(merged)):
                if used[j]:
                    continue
                bx, by, bw, bh, bscore = merged[j]
                y_overlap = max(0, min(ay + ah, by + bh) - max(ay, by))
                min_h = min(ah, bh)
                x_gap = max(0, max(ax, bx) - min(ax + aw, bx + bw))
                # Only merge horizontal strips (not tall sidebars)
                if min_h > 0 and (y_overlap / min_h) >= 0.55 and x_gap <= max_gap:
                    nx1 = min(ax, bx)
                    ny1 = min(ay, by)
                    nx2 = max(ax + aw, bx + bw)
                    ny2 = max(ay + ah, by + bh)
                    nw, nh = nx2 - nx1, ny2 - ny1
                    if nh <= frame_h * 0.28 and nw <= frame_w * 0.98:
                        ax, ay, aw, ah = nx1, ny1, nw, nh
                        ascore = max(ascore, bscore) + 0.05
                        used[j] = True
                        changed = True
            used[i] = True
            next_list.append((ax, ay, aw, ah, ascore))
        merged = next_list
    return merged


def _extract_contour_candidates(
    edge_or_text_map: np.ndarray,
    frame_w: int,
    frame_h: int,
    padding: int,
    base_weight: float,
) -> list[tuple[int, int, int, int, float]]:
    """Group high-contrast text/panel regions into bounding boxes anywhere on screen."""
    candidates: list[tuple[int, int, int, int, float]] = []
    frame_area = frame_w * frame_h

    # Two morphological kernels: wide horizontal ticker + compact/vertical panel
    kw_h = max(15, int(frame_w * 0.032))
    kh_h = max(5, int(frame_h * 0.015))
    kw_v = max(11, int(frame_w * 0.018))
    kh_v = max(11, int(frame_h * 0.028))

    kernels = [
        cv2.getStructuringElement(cv2.MORPH_RECT, (kw_h, kh_h)),
        cv2.getStructuringElement(cv2.MORPH_RECT, (kw_v, kh_v)),
    ]

    for kernel in kernels:
        closed = cv2.morphologyEx(edge_or_text_map, cv2.MORPH_CLOSE, kernel)
        closed = cv2.dilate(closed, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, w, h = cv2.boundingRect(cnt)
            area = w * h
            if w < max(50, int(frame_w * 0.08)) or h < max(18, int(frame_h * 0.03)):
                continue
            if area > frame_area * 0.45:
                continue
            if w > frame_w * 0.98 and h > frame_h * 0.38:
                continue

            px = max(0, x - padding)
            py = max(0, y - padding)
            pw = min(frame_w - px, w + 2 * padding)
            ph = min(frame_h - py, h + 2 * padding)

            # Density of active edges/text inside the box
            roi_mask = edge_or_text_map[py : py + ph, px : px + pw]
            density = float(np.count_nonzero(roi_mask)) / max(1, pw * ph)
            if density < 0.025:
                continue

            # Slight preference for moderate-size UI overlays over huge noisy patches
            size_penalty = 1.0 if (pw * ph) < frame_area * 0.25 else 0.75
            struct_score = min(1.0, (density * 2.2) * size_penalty * base_weight)
            candidates.append((px, py, pw, ph, struct_score))

    return candidates


def propose_candidate_regions(
    frames: Sequence[np.ndarray],
    padding: int = 8,
    max_candidates: int = 10,
) -> list[tuple[int, int, int, int, float]]:
    """Discover candidate scoreboard ROIs anywhere in the video frame without fixed coordinates."""
    if not frames:
        return []

    h, w = frames[0].shape[:2]
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames if f is not None and f.size > 0]
    if not grays:
        return []

    all_candidates: list[tuple[int, int, int, int, float]] = []

    # 1. Temporal edge persistence across sampled frames (highlights persistent broadcast HUDs)
    edge_maps: list[np.ndarray] = []
    for g in grays:
        grad_x = cv2.Sobel(g, cv2.CV_16S, 1, 0, ksize=3)
        abs_x = cv2.convertScaleAbs(grad_x)
        _, bin_x = cv2.threshold(abs_x, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        edge_maps.append(bin_x)

    if len(edge_maps) >= 2:
        stack = np.stack([e.astype(np.float32) / 255.0 for e in edge_maps], axis=0)
        persistence = np.mean(stack, axis=0)
        # Pixels that consistently hold sharp text/UI edges across frames
        persistent_mask = ((persistence >= 0.55) * 255).astype(np.uint8)
        all_candidates.extend(_extract_contour_candidates(persistent_mask, w, h, padding, base_weight=1.15))

    # 2. Single-frame UI text/gradient map on representative frames (handles static frames or newly moved HUDs)
    sample_indices = sorted({0, len(edge_maps) // 2, len(edge_maps) - 1})
    for idx in sample_indices:
        all_candidates.extend(_extract_contour_candidates(edge_maps[idx], w, h, padding, base_weight=0.95))

        # Also check uniform-background high-contrast overlay panels via morphological TopHat+BlackHat
        g = grays[idx]
        rect_k = cv2.getStructuringElement(cv2.MORPH_RECT, (13, 5))
        tophat = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, rect_k)
        blackhat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, rect_k)
        text_contrast = cv2.max(tophat, blackhat)
        _, text_bin = cv2.threshold(text_contrast, 35, 255, cv2.THRESH_BINARY)
        all_candidates.extend(_extract_contour_candidates(text_bin, w, h, padding, base_weight=1.0))

    # 3. Persistent panel-border boxes (captures full scoreboard card width even if text is left-aligned)
    if len(grays) >= 2:
        canny_maps = [cv2.Canny(g, 60, 160) for g in grays]
        c_stack = np.stack([c.astype(np.float32) / 255.0 for c in canny_maps], axis=0)
        pers_canny = ((np.mean(c_stack, axis=0) >= 0.55) * 255).astype(np.uint8)
        closed_panel = cv2.dilate(pers_canny, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)), iterations=1)
        p_contours, _ = cv2.findContours(closed_panel, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        frame_area = w * h
        for cnt in p_contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            if cw >= int(w * 0.12) and ch >= int(h * 0.04) and (cw * ch) <= frame_area * 0.42:
                px = max(0, x - padding)
                py = max(0, y - padding)
                pw = min(w - px, cw + 2 * padding)
                ph = min(h - py, ch + 2 * padding)
                all_candidates.append((px, py, pw, ph, 1.05))

    band_merged = _merge_horizontal_bands(_merge_boxes(all_candidates, iou_thresh=0.55), w, h)
    # Keep both merged full-bar candidates and original candidates so best OCR score wins
    combined = _merge_boxes(band_merged + all_candidates, iou_thresh=0.65)
    return combined[:max_candidates]


@dataclass
class DetectionResult:
    bbox: Optional[BoundingBox]
    tokens: list[OCRToken]
    confidence: float
    candidates_evaluated: int = 0


class DynamicScoreboardDetector:
    """Finds and tracks cricket scoreboards across arbitrary screen positions & layouts."""

    def __init__(
        self,
        ocr_engine: OCREngine,
        config: Optional[ScoreboardDetectionConfig] = None,
    ) -> None:
        self.ocr_engine = ocr_engine
        self.config = config or ScoreboardDetectionConfig()

    def detect(
        self,
        frames: Sequence[np.ndarray],
        cancel_event=None,
    ) -> DetectionResult:
        """Analyze frames to dynamically locate the scoreboard ROI."""
        valid_frames = [f for f in frames if f is not None and f.size > 0]
        if not valid_frames:
            return DetectionResult(bbox=None, tokens=[], confidence=0.0, candidates_evaluated=0)

        candidates = propose_candidate_regions(
            valid_frames,
            padding=self.config.candidate_padding_px,
            max_candidates=6,
        )

        # Try middle probe frame first; if that frame is a replay/transition without a scoreboard,
        # also check representative early/late probe frames before giving up.
        probe_indices = [len(valid_frames) // 2]
        if len(valid_frames) > 1:
            for alt_idx in (0, len(valid_frames) - 1):
                if alt_idx not in probe_indices:
                    probe_indices.append(alt_idx)

        evaluated = 0
        for p_idx in probe_indices:
            if cancel_event and cancel_event.is_set():
                return DetectionResult(bbox=None, tokens=[], confidence=0.0, candidates_evaluated=evaluated)
            ref_frame = valid_frames[p_idx]
            frame_h, frame_w = ref_frame.shape[:2]

            best_bbox: Optional[BoundingBox] = None
            best_tokens: list[OCRToken] = []
            best_total_score = 0.0
            best_rank_key: tuple[int, float] = (-1, 0.0)

            frame_candidates = candidates if p_idx == probe_indices[0] else propose_candidate_regions(
                [ref_frame],
                padding=self.config.candidate_padding_px,
                max_candidates=4,
            )

            for x, y, w, h, struct_score in frame_candidates:
                if cancel_event and cancel_event.is_set():
                    return DetectionResult(bbox=None, tokens=[], confidence=0.0, candidates_evaluated=evaluated)
                crop = ref_frame[y : y + h, x : x + w]
                tokens = self.ocr_engine.read_tokens(crop)
                evaluated += 1
                cricket_score, metrics = score_cricket_tokens(tokens)

                raw_combined = metrics["raw_score"] * 0.80 + min(1.0, struct_score) * 0.20
                if metrics["score_matches"] > 0 and metrics["words"] > 0:
                    raw_combined += 0.12
                combined = min(1.0, raw_combined)
                rank_key = (1 if metrics["player_signals"] > 0 else 0, raw_combined)

                if rank_key > best_rank_key and combined >= self.config.min_confidence:
                    best_rank_key = rank_key
                    best_total_score = combined
                    best_tokens = tokens
                    pos_label, layout = classify_position_label(x, y, w, h, frame_w, frame_h)
                    best_bbox = BoundingBox(
                        x=x,
                        y=y,
                        width=w,
                        height=h,
                        frame_width=frame_w,
                        frame_height=frame_h,
                        position_label=pos_label,
                        layout_orientation=layout,
                        confidence=round(combined, 4),
                    )
                    if combined >= 0.86 and metrics["player_signals"] > 0 and metrics["words"] >= 2:
                        break

            if best_bbox is not None and best_total_score >= self.config.min_confidence:
                tight_bbox = self._tighten_vertical_excess(best_bbox, best_tokens, frame_w, frame_h)
                return DetectionResult(
                    bbox=tight_bbox,
                    tokens=best_tokens,
                    confidence=round(best_total_score, 4),
                    candidates_evaluated=evaluated,
                )

            if len(valid_frames) == 1:
                break

        ref_frame = valid_frames[len(valid_frames) // 2]
        frame_h, frame_w = ref_frame.shape[:2]
        # Fallback: scan dynamic grid strips only if contour proposals yielded nothing valid
        strip_boxes = self._generate_fallback_strips(frame_w, frame_h)
        for x, y, w, h in strip_boxes:
            crop = ref_frame[y : y + h, x : x + w]
            tokens = self.ocr_engine.read_tokens(crop)
            evaluated += 1
            cricket_score, _ = score_cricket_tokens(tokens)
            if cricket_score > best_total_score:
                best_total_score = cricket_score
                best_tokens = tokens
                pos_label, layout = classify_position_label(x, y, w, h, frame_w, frame_h)
                best_bbox = BoundingBox(
                    x=x,
                    y=y,
                    width=w,
                    height=h,
                    frame_width=frame_w,
                    frame_height=frame_h,
                    position_label=pos_label,
                    layout_orientation=layout,
                    confidence=round(cricket_score, 4),
                )

        if best_bbox is not None and best_total_score >= self.config.min_confidence:
            tight_bbox = self._tighten_vertical_excess(best_bbox, best_tokens, frame_w, frame_h)
            return DetectionResult(
                bbox=tight_bbox,
                tokens=best_tokens,
                confidence=round(best_total_score, 4),
                candidates_evaluated=evaluated,
            )

        return DetectionResult(bbox=None, tokens=[], confidence=0.0, candidates_evaluated=evaluated)

    @staticmethod
    def _tighten_vertical_excess(
        bbox: BoundingBox,
        tokens: Sequence[OCRToken],
        frame_w: int,
        frame_h: int,
    ) -> BoundingBox:
        """Trim large empty/grass margins above or below OCR text tokens."""
        reliable = [t for t in tokens if t.confidence >= 0.35 and any(c.isalnum() for c in t.text)]
        if not reliable:
            return bbox
        min_y = min(t.y1 for t in reliable)
        max_y = max(t.y2 for t in reliable)
        text_h = max(1, max_y - min_y)
        pad_y = max(14, int(round(text_h * 0.22)))

        new_top_local = max(0, min_y - pad_y) if min_y > max(24, int(bbox.height * 0.22)) else 0
        bottom_gap = bbox.height - max_y
        new_bot_local = (
            min(bbox.height, max_y + pad_y)
            if bottom_gap > max(24, int(bbox.height * 0.22))
            else bbox.height
        )

        new_y = bbox.y + new_top_local
        new_h = max(24, new_bot_local - new_top_local)
        if new_h >= bbox.height * 0.92:
            return bbox

        pos_label, layout = classify_position_label(bbox.x, new_y, bbox.width, new_h, frame_w, frame_h)
        return BoundingBox(
            x=bbox.x,
            y=new_y,
            width=bbox.width,
            height=new_h,
            frame_width=frame_w,
            frame_height=frame_h,
            position_label=pos_label,
            layout_orientation=layout,
            confidence=bbox.confidence,
        )

    @staticmethod
    def _generate_fallback_strips(w: int, h: int) -> list[tuple[int, int, int, int]]:
        return [
            (0, int(h * 0.78), w, int(h * 0.22)),  # bottom strip
            (0, 0, w, int(h * 0.20)),              # top strip
            (0, 0, int(w * 0.28), h),              # left sidebar
            (int(w * 0.72), 0, int(w * 0.28), h),  # right sidebar
        ]

    @staticmethod
    def crop_roi(frame: np.ndarray, bbox: BoundingBox) -> np.ndarray:
        fh, fw = frame.shape[:2]
        clamped = bbox.clamp(fw, fh)
        return frame[clamped.y : clamped.y + clamped.height, clamped.x : clamped.x + clamped.width]

    @staticmethod
    def is_roi_visually_present(crop: np.ndarray) -> bool:
        """Fast heuristic check (~0.5ms) whether an overlay UI is present in the ROI crop."""
        if crop is None or crop.size == 0:
            return False
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        std_dev = float(np.std(gray))
        if std_dev < 8.0:
            return False
        edges = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=3)
        edge_ratio = float(np.count_nonzero(np.abs(edges) > 45)) / max(1, gray.size)
        return edge_ratio >= 0.015
