"""FastAPI entrypoint serving API routes and the Admin Dashboard."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.api.routes import router as api_router
from app.config import AppConfig, ensure_directories
from app.database import JobRepository
from app.pipeline.job_manager import JobManager
from app.scoreboard.ocr_engine import OCREngine

WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(
    db_path: Optional[Path] = None,
    ocr_engine: Optional[OCREngine] = None,
    config: Optional[AppConfig] = None,
) -> FastAPI:
    ensure_directories()
    repo = JobRepository(db_path=db_path)
    job_manager = JobManager(repo=repo, config=config, ocr_engine=ocr_engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            job_manager.shutdown()

    app = FastAPI(
        title="Cricket Player Highlight Studio",
        version="2.0.0",
        lifespan=lifespan,
    )
    app.state.job_manager = job_manager

    app.mount("/static", StaticFiles(directory=str(WEB_DIR / "static")), name="static")
    templates = Jinja2Templates(directory=str(WEB_DIR / "templates"))

    @app.middleware("http")
    async def _no_cache_ui(request: Request, call_next):
        response = await call_next(request)
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store, must-revalidate"
        return response

    @app.get("/", response_class=HTMLResponse)
    def dashboard(request: Request):
        return templates.TemplateResponse(request, "index.html", {})

    app.include_router(api_router)
    return app


app = create_app()
