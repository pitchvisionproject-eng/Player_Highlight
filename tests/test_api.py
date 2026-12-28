"""FastAPI backend integration tests (streaming upload, local job, player selection, downloads)."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from app.config import AppConfig
from app.main import create_app
from tests.conftest import FakeScriptedOCR, draw_scoreboard_card, make_tokens_from_lines


def _make_api_video(out_path: Path) -> Path:
    import cv2

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = 8
    duration_sec = 14.0
    writer = cv2.VideoWriter(str(out_path), fourcc, float(fps), (1280, 720))
    for i in range(int(duration_sec * fps)):
        t = i / fps
        frame = np.full((720, 1280, 3), (46, 108, 44), dtype=np.uint8)
        cv2.circle(frame, (200 + (i * 15) % 800, 320), 18, (255, 255, 255), -1)
        if t < 7.0:
            draw_scoreboard_card(
                frame,
                "bottom",
                ["IND 100/1 (10.0)", "KOHLI* 40 (25) | GILL 20 (15)", "STARC 2.0-0-12-0"],
                bg_color=(20, 30, 62),
            )
        else:
            draw_scoreboard_card(
                frame,
                "bottom",
                ["IND 104/2 (10.1)", "KOHLI* 44 (26) | GILL 20 (15)", "STARC 2.1-0-16-1"],
                bg_color=(20, 80, 120),
            )
        writer.write(frame)
    writer.release()
    return out_path


def test_api_streaming_upload_and_player_regeneration(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("app.pipeline.orchestrator.JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr("app.api.routes.JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr("app.api.routes.UPLOAD_DIR", tmp_path / "uploads")

    video_path = _make_api_video(tmp_path / "api_sample.mp4")

    def fake_ocr(crop: np.ndarray):
        green_mean = float(np.mean(crop[:, :, 1]))
        if green_mean < 55.0:
            return make_tokens_from_lines(
                ["IND 100/1 (10.0)", "KOHLI* 40 (25) | GILL 20 (15)", "STARC 2.0-0-12-0"]
            )
        return make_tokens_from_lines(
            ["IND 104/2 (10.1)", "KOHLI* 44 (26) | GILL 20 (15)", "STARC 2.1-0-16-1"]
        )

    cfg = AppConfig()
    cfg.sampling.base_sample_interval_sec = 2.0
    cfg.events.pre_event_sec = 2.0
    cfg.events.post_event_sec = 2.0

    app = create_app(
        db_path=tmp_path / "test.db",
        ocr_engine=FakeScriptedOCR(fake_ocr),
        config=cfg,
    )

    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        dashboard = client.get("/")
        assert dashboard.status_code == 200
        assert "Cricket Player Highlight Studio" in dashboard.text

        raw_bytes = video_path.read_bytes()
        resp = client.post(
            "/api/jobs/upload?filename=api_sample.mp4&highlight_category=batter&analyze_only=false&pre_event_sec=2&post_event_sec=2&sample_interval_sec=2",
            content=raw_bytes,
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        job_data = None
        for _ in range(240):
            r = client.get(f"/api/jobs/{job_id}")
            assert r.status_code == 200
            job_data = r.json()
            if job_data["stage"] in ("completed", "failed"):
                break
            time.sleep(0.25)

        assert job_data is not None
        assert job_data["stage"] == "completed", job_data.get("error")
        assert len(job_data["players"]) >= 3
        assert {r["reel_kind"] for r in job_data["highlights"]} == {"all_events", "highlights_only"}
        assert all(r["role"] == "batter" for r in job_data["highlights"])

        roi_resp = client.get(f"/api/jobs/{job_id}/roi-preview")
        assert roi_resp.status_code == 200

        reel_id = next(r for r in job_data["highlights"] if r["reel_kind"] == "highlights_only")["reel_id"]
        dl = client.get(f"/api/jobs/{job_id}/highlights/{reel_id}/download?download=true")
        assert dl.status_code == 200
        assert len(dl.content) > 1000

        # Regenerate selecting only bowler highlights for Starc
        starc = next(p for p in job_data["players"] if p["canonical_name"] == "STARC")
        regen = client.post(
            f"/api/jobs/{job_id}/generate",
            json={
                "highlight_category": "bowler",
                "selected_player_ids": [starc["player_id"]],
                "generate_both_reels": False,
            },
        )
        assert regen.status_code == 200

        regen_data = None
        for _ in range(240):
            r = client.get(f"/api/jobs/{job_id}")
            regen_data = r.json()
            if regen_data["stage"] in ("completed", "failed") and (
                regen_data["highlights"] and regen_data["highlights"][0]["role"] == "bowler"
            ):
                break
            time.sleep(0.25)

        assert regen_data is not None
        assert regen_data["stage"] == "completed"
        assert len(regen_data["highlights"]) == 1
        assert regen_data["highlights"][0]["player_name"] == "STARC"
        assert regen_data["highlights"][0]["role"] == "bowler"


def test_yt_dlp_command_prefers_720p_h264_and_js_runtime() -> None:
    from app.video.downloader import build_yt_dlp_command

    cmd = build_yt_dlp_command("https://www.youtube.com/watch?v=oekrflLc4h4", "%(id)s.%(ext)s")
    joined = " ".join(cmd)
    assert "--newline" in cmd
    assert "--concurrent-fragments" in cmd
    assert "height<=720" in joined
    assert "vcodec^=avc1" in joined


def test_cancel_job_marks_cancelled_immediately(tmp_path: Path) -> None:
    from app.main import create_app

    app = create_app(db_path=tmp_path / "cancel_test.db")
    with TestClient(app) as client:
        mgr = app.state.job_manager
        job = mgr.create_job(source_type="youtube", source_url="https://www.youtube.com/watch?v=test")
        resp = client.post(f"/api/jobs/{job.job_id}/cancel")
        assert resp.status_code == 200
        assert resp.json()["cancellation_requested"] is True
        after = client.get(f"/api/jobs/{job.job_id}")
        assert after.status_code == 200
        assert after.json()["stage"] == "cancelled"


def test_two_step_analyze_review_and_custom_pre_post_generate(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("app.pipeline.orchestrator.JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr("app.api.routes.JOBS_DIR", tmp_path / "jobs")
    monkeypatch.setattr("app.api.routes.UPLOAD_DIR", tmp_path / "uploads")

    video_path = _make_api_video(tmp_path / "review_sample.mp4")

    def fake_ocr(crop: np.ndarray):
        green_mean = float(np.mean(crop[:, :, 1]))
        if green_mean < 55.0:
            return make_tokens_from_lines(
                ["IND 100/1 (10.0)", "KOHLI* 40 (25) | GILL 20 (15)", "STARC 2.0-0-12-0"]
            )
        return make_tokens_from_lines(
            ["IND 104/2 (10.1)", "KOHLI* 44 (26) | GILL 20 (15)", "STARC 2.1-0-16-1"]
        )

    cfg = AppConfig()
    cfg.sampling.base_sample_interval_sec = 2.0
    cfg.events.pre_event_sec = 2.0
    cfg.events.post_event_sec = 2.0

    app = create_app(
        db_path=tmp_path / "review_test.db",
        ocr_engine=FakeScriptedOCR(fake_ocr),
        config=cfg,
    )

    with TestClient(app) as client:
        resp = client.post(
            "/api/jobs/local",
            json={
                "file_path": str(video_path),
                "highlight_category": "batter",
                "requested_player_name": "Kohli",
                "analyze_only": True,
                "pre_event_sec": 2.0,
                "post_event_sec": 2.0,
                "sample_interval_sec": 2.0,
            },
        )
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        analyzed = None
        for _ in range(240):
            r = client.get(f"/api/jobs/{job_id}")
            analyzed = r.json()
            if analyzed["stage"] in ("awaiting_review", "completed", "failed"):
                break
            time.sleep(0.25)

        assert analyzed is not None
        assert analyzed["stage"] == "awaiting_review", analyzed.get("error")
        assert analyzed["highlights"] == []
        assert len(analyzed["selected_player_ids"]) == 1

        # Verify source-video endpoint works for piece previewing
        src_resp = client.get(f"/api/jobs/{job_id}/source-video")
        assert src_resp.status_code == 200

        kohli_four = next(
            e for e in analyzed["events"] if e["event_type"] == "four" and e["primary_player_name"] == "KOHLI"
        )
        assert kohli_four["over_number"] == 11

        # User edits Pre/Post timestamps for that specific piece and triggers generate
        gen = client.post(
            f"/api/jobs/{job_id}/generate",
            json={
                "highlight_category": "batter",
                "selected_player_ids": analyzed["selected_player_ids"],
                "selected_event_ids": [kohli_four["event_id"]],
                "event_overrides": [
                    {"event_id": kohli_four["event_id"], "pre_event_sec": 3.5, "post_event_sec": 1.5}
                ],
                "include_player_journey": True,
            },
        )
        assert gen.status_code == 200

        final_job = None
        for _ in range(240):
            r = client.get(f"/api/jobs/{job_id}")
            final_job = r.json()
            if final_job["stage"] in ("completed", "failed"):
                break
            time.sleep(0.25)

        assert final_job is not None
        assert final_job["stage"] == "completed", final_job.get("error")
        assert {r["reel_kind"] for r in final_job["highlights"]} == {"all_events", "highlights_only"}
        assert final_job["clips"][0]["duration_sec"] == 5.0
