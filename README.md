# Automatic Cricket Player Highlight Generation Using Scoreboard-Based Event Detection

A scalable, end-to-end cricket highlight generation system that dynamically localizes broadcast scoreboards (top, bottom, left, right, corners, horizontal or vertical layouts), extracts player names and match statistics via OCR, detects batting and bowling events from statistical deltas, estimates delivery start/end timestamps, extracts clips in parallel with FFmpeg, and stitches chronological player-specific highlight reels.

## Architecture

- **`app/scoreboard/detector.py`**: Dynamic, position-agnostic scoreboard localization using multi-frame temporal edge persistence, morphological text-cluster proposals, and cricket-semantic candidate scoring. Automatically handles scoreboard disappearance, relocation, and non-scoreboard overlays (ads/captions).
- **`app/scoreboard/ocr_engine.py`**: Pluggable OCR backend (`EasyOCREngine` offline-capable with upscaling, CLAHE contrast enhancement, unsharp masking, and inversion fallback).
- **`app/scoreboard/parser.py`**: Layout-agnostic row/column token grouping parser supporting horizontal tickers, compact corner cards, and vertical sidebars, paired with `PlayerRegistry` for disambiguated fuzzy name matching (e.g. `R SHARMA` vs `I SHARMA` stay distinct).
- **`app/events/state_tracker.py` & `app/events/detector.py`**: Centralized parallel-segment reading synchronization, glitch filtering, batter event detection (`FOUR`, `SIX`, `RUNS`, `BALL_FACED`, `EXTRAS`), and bowler event detection (`WICKET` vs `RUN_OUT`, `MAIDEN_OVER`, `OVER_COMPLETED`, `MILESTONE`) with confidence scores and `needs_review` flags.
- **`app/events/timestamp_locator.py`**: Temporal lookback window with scene-cut and motion analysis to anchor clips around the live delivery rather than the delayed scoreboard update frame.
- **`app/video/reader.py`**: Overlapping time-based parallel video segment processing with sequential frame grabbing, adaptive burst sampling, and ROI pixel-difference caching to skip unchanged OCR frames.
- **`app/video/clipper.py` & `app/video/stitcher.py`**: Parallel FFmpeg clipping with hardware encoder auto-detection (`h264_nvenc`/`h264_qsv`/`h264_amf` -> `libx264` fallback) and chronological lossless/normalized stitching.
- **`app/api/routes.py` & `app/web/`**: FastAPI backend (streaming multi-GB uploads, YouTube URL via optional `yt-dlp`, local file mode, SQLite persistence) and Admin Dashboard.

## Quick Start

```bash
python run_server.py
```

Open `http://127.0.0.1:8000` in your browser.

## Running Tests

```bash
pytest
```
