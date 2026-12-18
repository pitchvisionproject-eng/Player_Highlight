"""Synthetic cricket broadcast video & OCR fixtures for automated testing."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np
import pytest

from app.models import ScoreboardReading
from app.scoreboard.ocr_engine import OCRToken


def draw_scoreboard_card(
    frame: np.ndarray,
    position: str,
    lines: Sequence[str],
    bg_color: tuple[int, int, int] = (20, 30, 62),
    text_color: tuple[int, int, int] = (245, 248, 255),
) -> tuple[int, int, int, int]:
    """Render a realistic crisp broadcast scoreboard overlay at an arbitrary screen position."""
    fh, fw = frame.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62
    thickness = 2

    if position in ("bottom", "top"):
        box_w = int(fw * 0.84)
        box_h = 46 * len(lines) + 20
        x = (fw - box_w) // 2
        y = fh - box_h - 18 if position == "bottom" else 18
    elif position in ("left", "right"):
        box_w = 340
        box_h = 48 * len(lines) + 24
        x = 18 if position == "left" else fw - box_w - 18
        y = (fh - box_h) // 2
    elif position == "top-right":
        box_w = 410
        box_h = 44 * len(lines) + 20
        x = fw - box_w - 20
        y = 20
    elif position == "bottom-left":
        box_w = 410
        box_h = 44 * len(lines) + 20
        x = 20
        y = fh - box_h - 20
    else:  # top-left
        box_w = 410
        box_h = 44 * len(lines) + 20
        x = 20
        y = 20

    cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), bg_color, -1)
    cv2.rectangle(frame, (x, y), (x + box_w, y + box_h), (40, 200, 140), 2)

    for idx, line in enumerate(lines):
        ty = y + 34 + idx * 42
        cv2.putText(frame, line, (x + 14, ty), font, scale, text_color, thickness, cv2.LINE_AA)

    return (x, y, box_w, box_h)


def make_synthetic_broadcast_video(
    out_path: Path,
    duration_sec: float = 24.0,
    fps: int = 10,
    width: int = 1280,
    height: int = 720,
    position_fn: Callable[[float], str] | None = None,
    scoreboard_fn: Callable[[float], list[str] | None] | None = None,
    with_ad_banner: bool = False,
    with_audio: bool = True,
) -> Path:
    """Create a real MP4 broadcast test video with animated pitch, ball motion, and scoreboard."""
    raw_video = out_path.with_suffix(".silent.mp4") if with_audio else out_path
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(raw_video), fourcc, float(fps), (width, height))

    total_frames = int(round(duration_sec * fps))
    for i in range(total_frames):
        t = i / fps
        # Green pitch/outfield background with moving ball/player circle so temporal background differs from HUD
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        frame[:, :] = (46, 108, 44)
        cv2.rectangle(frame, (width // 2 - 70, 120), (width // 2 + 70, height - 140), (160, 175, 190), -1)

        ball_x = int(width * 0.2 + ((t * 170) % (width * 0.6)))
        ball_y = int(height * 0.45 + 60 * np.sin(t * 2.5))
        cv2.circle(frame, (ball_x, ball_y), 16, (255, 255, 255), -1)

        if with_ad_banner:
            cv2.rectangle(frame, (width - 270, height - 65), (width - 15, height - 15), (30, 30, 30), -1)
            cv2.putText(
                frame,
                "SPONSOR OFFER BUY NOW",
                (width - 260, height - 33),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (230, 230, 230),
                1,
                cv2.LINE_AA,
            )

        lines = scoreboard_fn(t) if scoreboard_fn else [
            "IND 142/3 (16.2)",
            "KOHLI* 45 (32) | GILL 28 (19)",
            "STARC 3.2-0-18-1",
        ]
        if lines:
            pos = position_fn(t) if position_fn else "bottom"
            draw_scoreboard_card(frame, pos, lines)

        writer.write(frame)

    writer.release()

    if with_audio:
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(raw_video),
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration_sec}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out_path),
        ]
        subprocess.run(cmd, check=True, capture_output=True)
        raw_video.unlink(missing_ok=True)
    return out_path


class FakeScriptedOCR:
    """Fast deterministic OCR engine for testing pipeline logic without slow CPU EasyOCR per-frame runs."""

    def __init__(self, mapper: Callable[[np.ndarray], list[OCRToken]]) -> None:
        self.mapper = mapper

    def read_tokens(self, crop_bgr: np.ndarray) -> list[OCRToken]:
        return self.mapper(crop_bgr)


def make_tokens_from_lines(lines: Sequence[str], conf: float = 0.94) -> list[OCRToken]:
    tokens: list[OCRToken] = []
    for idx, line in enumerate(lines):
        y1 = 10 + idx * 36
        tokens.append(OCRToken(text=line, confidence=conf, x1=10, y1=y1, x2=600, y2=y1 + 26))
    return tokens


def make_reading(
    ts: float,
    team_runs: int | None = None,
    team_wickets: int | None = None,
    overs: float | None = None,
    batters: list[tuple] | None = None,
    bowler: tuple | None = None,
    visible: bool = True,
    conf: float = 0.92,
) -> ScoreboardReading:
    from app.models import BatterStats, BowlerStats
    from app.scoreboard.parser import overs_to_balls

    b_list = []
    for item in batters or []:
        if len(item) == 3:
            name, runs, balls = item
            fours, sixes = None, None
        else:
            name, runs, balls, fours, sixes = item
        b_list.append(BatterStats(name=name, runs=runs, balls=balls, fours=fours, sixes=sixes, confidence=conf))

    bow = None
    if bowler is not None:
        bname, bov, brun, bwkt = bowler[:4]
        bmaid = bowler[4] if len(bowler) > 4 else None
        bow = BowlerStats(
            name=bname,
            overs=bov,
            overs_balls=overs_to_balls(bov),
            runs_conceded=brun,
            wickets=bwkt,
            maidens=bmaid,
            confidence=conf,
        )

    return ScoreboardReading(
        timestamp_sec=ts,
        scoreboard_visible=visible,
        team_name="IND",
        team_runs=team_runs,
        team_wickets=team_wickets,
        overs=overs,
        overs_balls=overs_to_balls(overs),
        batters=b_list,
        bowler=bow,
        confidence=conf,
    )
