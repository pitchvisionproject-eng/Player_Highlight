"""Pluggable OCR backend with broadcast-overlay preprocessing."""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(slots=True)
class OCRToken:
    text: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def height(self) -> int:
        return max(1, self.y2 - self.y1)


class OCREngine(Protocol):
    """Protocol implemented by OCR engines."""

    def read_tokens(self, crop_bgr: np.ndarray) -> list[OCRToken]:
        ...


def preprocess_scoreboard_crop(crop_bgr: np.ndarray, invert: bool = False) -> tuple[np.ndarray, float]:
    """Upscale and enhance contrast of a scoreboard crop for reliable OCR."""
    if crop_bgr is None or crop_bgr.size == 0:
        return crop_bgr, 1.0

    h, w = crop_bgr.shape[:2]
    scale = 1.0
    if h < 110:
        scale = min(3.0, max(1.5, 140.0 / max(1, h)))
    elif w < 320:
        scale = 2.0

    if scale > 1.05:
        resized = cv2.resize(
            crop_bgr,
            (int(round(w * scale)), int(round(h * scale))),
            interpolation=cv2.INTER_CUBIC,
        )
    else:
        resized = crop_bgr

    lab = cv2.cvtColor(resized, cv2.COLOR_BGR2LAB)
    l_chan, a_chan, b_chan = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 4))
    l_eq = clahe.apply(l_chan)
    enhanced = cv2.cvtColor(cv2.merge([l_eq, a_chan, b_chan]), cv2.COLOR_LAB2BGR)

    # Mild unsharp mask to crisp up broadcast fonts
    blur = cv2.GaussianBlur(enhanced, (0, 0), 1.0)
    sharpened = cv2.addWeighted(enhanced, 1.35, blur, -0.35, 0)

    if invert:
        sharpened = cv2.bitwise_not(sharpened)

    # Add small border padding so edge characters aren't clipped by detector
    padded = cv2.copyMakeBorder(sharpened, 8, 8, 8, 8, cv2.BORDER_REPLICATE)
    return padded, scale


class EasyOCREngine:
    """Thread-safe EasyOCR wrapper using offline-cached weights when available."""

    _shared_readers: dict[bool, object] = {}
    _init_lock = threading.Lock()

    def __init__(self, prefer_gpu: bool = True) -> None:
        self.prefer_gpu = prefer_gpu
        self._infer_lock = threading.Lock()

    def _get_reader(self):
        import torch
        import easyocr

        use_gpu = bool(self.prefer_gpu and torch.cuda.is_available())
        with self._init_lock:
            reader = self._shared_readers.get(use_gpu)
            if reader is None:
                try:
                    reader = easyocr.Reader(
                        ["en"],
                        gpu=use_gpu,
                        download_enabled=False,
                        verbose=False,
                    )
                except Exception:
                    logger.info("Cached EasyOCR weights missing; attempting standard init")
                    reader = easyocr.Reader(["en"], gpu=use_gpu, verbose=False)
                self._shared_readers[use_gpu] = reader
            return reader

    def _run_easyocr(self, img: np.ndarray, scale: float) -> list[OCRToken]:
        reader = self._get_reader()
        h, w = img.shape[:2]
        canvas_sz = min(1280, max(640, max(w, h)))
        with self._infer_lock:
            results = reader.readtext(
                img,
                detail=1,
                paragraph=False,
                width_ths=0.30,
                ycenter_ths=0.5,
                mag_ratio=1.0,
                canvas_size=canvas_sz,
            )
        tokens: list[OCRToken] = []
        for box, text, conf in results:
            cleaned = str(text).strip()
            if not cleaned:
                continue
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
            # Remove 8px border offset and rescale back to crop coordinates
            x1 = max(0, int(round((min(xs) - 8) / scale)))
            y1 = max(0, int(round((min(ys) - 8) / scale)))
            x2 = max(x1 + 1, int(round((max(xs) - 8) / scale)))
            y2 = max(y1 + 1, int(round((max(ys) - 8) / scale)))
            tokens.append(
                OCRToken(
                    text=cleaned,
                    confidence=float(conf),
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                )
            )
        return tokens

    def read_tokens(self, crop_bgr: np.ndarray) -> list[OCRToken]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []

        prep, scale = preprocess_scoreboard_crop(crop_bgr, invert=False)
        tokens = self._run_easyocr(prep, scale)
        avg_conf = sum(t.confidence for t in tokens) / len(tokens) if tokens else 0.0
        has_alnum = any(any(c.isdigit() for c in t.text) for t in tokens)

        # Fallback contrast inversion only if first pass is empty/weak
        if not tokens or (avg_conf < 0.52 and not has_alnum):
            prep_inv, scale_inv = preprocess_scoreboard_crop(crop_bgr, invert=True)
            inv_tokens = self._run_easyocr(prep_inv, scale_inv)
            inv_conf = sum(t.confidence for t in inv_tokens) / len(inv_tokens) if inv_tokens else 0.0
            if len(inv_tokens) > len(tokens) or (inv_tokens and inv_conf > avg_conf + 0.08):
                return inv_tokens

        return tokens
