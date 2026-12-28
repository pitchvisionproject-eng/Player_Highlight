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

    def __init__(
        self,
        prefer_gpu: bool = True,
        max_canvas_size: int = 960,
        torch_threads: int = 0,
    ) -> None:
        self.prefer_gpu = prefer_gpu
        self.max_canvas_size = max(480, int(max_canvas_size))
        self.torch_threads = max(0, int(torch_threads))
        self._infer_lock = threading.Lock()

    def _get_reader(self):
        import torch
        import easyocr

        if self.torch_threads > 0:
            try:
                torch.set_num_threads(self.torch_threads)
            except Exception:
                pass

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
        canvas_sz = min(self.max_canvas_size, max(640, max(w, h)))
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

    def recognize_boxes(
        self,
        crop_bgr: np.ndarray,
        boxes: list[tuple[int, int, int, int]],
    ) -> list[OCRToken]:
        """Run CRNN recognition only on known bounding boxes (skips CRAFT detector)."""
        if crop_bgr is None or crop_bgr.size == 0 or not boxes:
            return []
        prep, scale = preprocess_scoreboard_crop(crop_bgr, invert=False)
        ph, pw = prep.shape[:2]
        h_list: list[list[int]] = []
        for x1, y1, x2, y2 in boxes:
            sx1 = max(0, min(pw - 2, int(round(x1 * scale + 8))))
            sx2 = max(sx1 + 2, min(pw, int(round(x2 * scale + 8))))
            sy1 = max(0, min(ph - 2, int(round(y1 * scale + 8))))
            sy2 = max(sy1 + 2, min(ph, int(round(y2 * scale + 8))))
            h_list.append([sx1, sx2, sy1, sy2])

        reader = self._get_reader()
        with self._infer_lock:
            results = reader.recognize(prep, horizontal_list=h_list, free_list=[])

        tokens: list[OCRToken] = []
        for box, text, conf in results:
            cleaned = str(text).strip()
            if not cleaned:
                continue
            xs = [pt[0] for pt in box]
            ys = [pt[1] for pt in box]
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

        # Fallback contrast inversion only if first pass is empty or genuinely unreadable
        if not tokens or (avg_conf < 0.45 and not has_alnum):
            prep_inv, scale_inv = preprocess_scoreboard_crop(crop_bgr, invert=True)
            inv_tokens = self._run_easyocr(prep_inv, scale_inv)
            inv_conf = sum(t.confidence for t in inv_tokens) / len(inv_tokens) if inv_tokens else 0.0
            if len(inv_tokens) > len(tokens) or (inv_tokens and inv_conf > avg_conf + 0.08):
                return inv_tokens

        return tokens


class RapidOCREngine:
    """Fast CPU-optimized ONNXRuntime PP-OCR wrapper (10-25x faster than PyTorch EasyOCR on CPU)."""

    _shared_engines: dict[int, object] = {}
    _init_lock = threading.Lock()

    def __init__(self, intra_threads: int = 4) -> None:
        self.intra_threads = max(1, int(intra_threads))
        self._infer_lock = threading.Lock()

    @staticmethod
    def is_available() -> bool:
        try:
            import rapidocr_onnxruntime  # noqa: F401
            return True
        except Exception:
            pass
        try:
            import rapidocr  # noqa: F401
            return True
        except Exception:
            return False

    def _get_engine(self):
        with self._init_lock:
            eng = self._shared_engines.get(self.intra_threads)
            if eng is None:
                try:
                    from rapidocr_onnxruntime import RapidOCR

                    # rapidocr_onnxruntime rejects partial kwargs (KeyError: 'model_path'),
                    # so initialize cleanly with defaults and pass runtime options on __call__.
                    eng = RapidOCR()
                except ImportError:
                    from rapidocr import RapidOCR

                    eng = RapidOCR()
                self._shared_engines[self.intra_threads] = eng
            return eng

    @staticmethod
    def _prepare_rapid_crop(crop_bgr: np.ndarray, invert: bool = False) -> tuple[np.ndarray, int, int]:
        """Pad ultra-wide broadcast strips vertically so DBNet preserves text height."""
        img = cv2.bitwise_not(crop_bgr) if invert else crop_bgr
        h, w = img.shape[:2]
        pad_y = max(24, int(h * 0.40)) if (w > h * 3.5) else 12
        pad_x = 16
        # Match border color roughly to scoreboard edge so DBNet sees clean margins
        border_bgr = tuple(int(v) for v in np.median(img[0:min(4, h), :], axis=(0, 1)))
        padded = cv2.copyMakeBorder(img, pad_y, pad_y, pad_x, pad_x, cv2.BORDER_CONSTANT, value=border_bgr)
        return padded, pad_x, pad_y

    def _run_rapidocr(self, img: np.ndarray, pad_x: int, pad_y: int) -> list[OCRToken]:
        eng = self._get_engine()
        with self._infer_lock:
            try:
                out = eng(img, use_cls=False, box_thresh=0.35, unclip_ratio=1.6)
            except TypeError:
                out = eng(img)

        tokens: list[OCRToken] = []
        # API variant A: rapidocr_onnxruntime -> (list[[box, text, score]], elapse)
        if isinstance(out, tuple):
            results = out[0] or []
            for item in results:
                if not item or len(item) < 3:
                    continue
                box, text, conf = item[0], item[1], item[2]
                cleaned = str(text).strip()
                if not cleaned:
                    continue
                xs = [float(pt[0]) for pt in box]
                ys = [float(pt[1]) for pt in box]
                x1 = max(0, int(round(min(xs) - pad_x)))
                y1 = max(0, int(round(min(ys) - pad_y)))
                x2 = max(x1 + 1, int(round(max(xs) - pad_x)))
                y2 = max(y1 + 1, int(round(max(ys) - pad_y)))
                tokens.append(OCRToken(text=cleaned, confidence=float(conf), x1=x1, y1=y1, x2=x2, y2=y2))
            return tokens

        # API variant B: rapidocr >= 2.0 -> RapidOCROutput(boxes, txts, scores)
        boxes = getattr(out, "boxes", None)
        txts = getattr(out, "txts", None)
        scores = getattr(out, "scores", None)
        if boxes is not None and txts is not None and scores is not None:
            for box, text, conf in zip(boxes, txts, scores):
                cleaned = str(text).strip()
                if not cleaned:
                    continue
                xs = [float(pt[0]) for pt in box]
                ys = [float(pt[1]) for pt in box]
                x1 = max(0, int(round(min(xs) - pad_x)))
                y1 = max(0, int(round(min(ys) - pad_y)))
                x2 = max(x1 + 1, int(round(max(xs) - pad_x)))
                y2 = max(y1 + 1, int(round(max(ys) - pad_y)))
                tokens.append(OCRToken(text=cleaned, confidence=float(conf), x1=x1, y1=y1, x2=x2, y2=y2))
        return tokens

    def read_tokens(self, crop_bgr: np.ndarray, allow_invert: bool = True) -> list[OCRToken]:
        if crop_bgr is None or crop_bgr.size == 0:
            return []
        prep, pad_x, pad_y = self._prepare_rapid_crop(crop_bgr, invert=False)
        tokens = self._run_rapidocr(prep, pad_x, pad_y)
        if not allow_invert:
            return tokens
        avg_conf = sum(t.confidence for t in tokens) / len(tokens) if tokens else 0.0
        has_alnum = any(any(c.isdigit() for c in t.text) for t in tokens)
        if not tokens or (avg_conf < 0.45 and not has_alnum):
            prep_inv, px_inv, py_inv = self._prepare_rapid_crop(crop_bgr, invert=True)
            inv_tokens = self._run_rapidocr(prep_inv, px_inv, py_inv)
            inv_conf = sum(t.confidence for t in inv_tokens) / len(inv_tokens) if inv_tokens else 0.0
            if len(inv_tokens) > len(tokens) or (inv_tokens and inv_conf > avg_conf + 0.08):
                return inv_tokens
        return tokens


def create_ocr_engine(
    backend: str = "auto",
    prefer_gpu: bool = True,
    max_canvas_size: int = 960,
    torch_threads: int = 0,
) -> OCREngine:
    """Create the fastest available OCR backend ('rapidocr' preferred in 'auto' mode)."""
    req = (backend or "auto").strip().lower()
    if req in ("auto", "rapidocr"):
        if RapidOCREngine.is_available():
            logger.info("Using RapidOCR (ONNXRuntime) backend for fast CPU scoreboard OCR")
            return RapidOCREngine(intra_threads=max(1, torch_threads or 4))
        if req == "rapidocr":
            logger.warning("RapidOCR not installed; falling back to EasyOCR")
    return EasyOCREngine(
        prefer_gpu=prefer_gpu,
        max_canvas_size=max_canvas_size,
        torch_threads=torch_threads,
    )


class IncrementalOCRSession:
    """Per-segment OCR cache that re-recognizes only changed text boxes via CRNN."""

    def __init__(self, engine: OCREngine, refresh_interval: int = 20) -> None:
        self.engine = engine
        self.refresh_interval = refresh_interval
        self.prev_crop: np.ndarray | None = None
        self.prev_tokens: list[OCRToken] = []
        self.calls_since_refresh = 0

    def reset(self) -> None:
        self.prev_crop = None
        self.prev_tokens = []
        self.calls_since_refresh = 0

    def read(self, crop_bgr: np.ndarray) -> list[OCRToken]:
        recognize_fn = getattr(self.engine, "recognize_boxes", None)
        if (
            recognize_fn is not None
            and self.prev_crop is not None
            and self.prev_tokens
            and self.prev_crop.shape == crop_bgr.shape
            and self.calls_since_refresh < self.refresh_interval
        ):
            ch, cw = crop_bgr.shape[:2]
            pad_x = max(10, int(cw * 0.012))
            pad_y = 4
            kept_tokens: list[OCRToken] = []
            changed_boxes: list[tuple[int, int, int, int]] = []

            for tok in self.prev_tokens:
                bx1 = max(0, tok.x1 - pad_x)
                by1 = max(0, tok.y1 - pad_y)
                bx2 = min(cw, tok.x2 + pad_x)
                by2 = min(ch, tok.y2 + pad_y)
                if bx2 <= bx1 + 2 or by2 <= by1 + 2:
                    continue
                cur_patch = crop_bgr[by1:by2, bx1:bx2]
                prev_patch = self.prev_crop[by1:by2, bx1:bx2]
                mad = float(np.mean(cv2.absdiff(cur_patch, prev_patch))) / 255.0
                if mad < 0.015:
                    kept_tokens.append(tok)
                else:
                    changed_boxes.append((bx1, by1, bx2, by2))

            if not changed_boxes:
                return list(self.prev_tokens)

            # Only use incremental recognize when a small subset of boxes changed and all read with high confidence
            if len(changed_boxes) <= min(4, max(1, int(len(self.prev_tokens) * 0.5))):
                rec_tokens = recognize_fn(crop_bgr, changed_boxes)
                if len(rec_tokens) >= len(changed_boxes) and all(t.confidence >= 0.55 for t in rec_tokens):
                    merged = kept_tokens + rec_tokens
                    self.prev_crop = crop_bgr.copy()
                    self.prev_tokens = merged
                    self.calls_since_refresh += 1
                    return merged

        tokens = self.engine.read_tokens(crop_bgr)
        self.prev_crop = crop_bgr.copy()
        self.prev_tokens = list(tokens)
        self.calls_since_refresh = 0
        return tokens
