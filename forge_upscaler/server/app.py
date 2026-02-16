"""FastAPI application factory for Forge Upscaler web server.

Creates and configures the FastAPI application with CORS, static file
serving, API routes, and WebSocket endpoints.

Usage::

    # Programmatic
    from forge_upscaler.server.app import create_app
    app = create_app()

    # CLI
    forge-upscale serve --host 0.0.0.0 --port 8420
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from forge_upscaler import __version__
from forge_upscaler.server.routes import router as api_router
from forge_upscaler.server.websocket import router as ws_router
from forge_upscaler.server.tasks import TaskManager

logger = logging.getLogger("forge_upscaler.server")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

STATIC_DIR: Path = Path(__file__).parent / "static"
DEFAULT_UPLOAD_DIR: Path = Path.home() / ".cache" / "forge-upscaler" / "uploads"
DEFAULT_OUTPUT_DIR: Path = Path.home() / ".cache" / "forge-upscaler" / "outputs"
DEFAULT_JOBS_FILE: Path = Path.home() / ".cache" / "forge-upscaler" / "jobs.json"
DEFAULT_MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024 * 1024  # 10 GB
DEFAULT_JOB_RETENTION_HOURS: int = 72


# ---------------------------------------------------------------------------
# Application factory
# ---------------------------------------------------------------------------


def create_app(
    upload_dir: Optional[Path] = None,
    output_dir: Optional[Path] = None,
    jobs_file: Optional[Path] = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
    job_retention_hours: int = DEFAULT_JOB_RETENTION_HOURS,
) -> FastAPI:
    """Create and configure the FastAPI application.

    Args:
        upload_dir: Directory for uploaded video files.
        output_dir: Directory for upscaled output files.
        jobs_file: Path to the JSON job persistence file.
        max_upload_bytes: Maximum upload file size in bytes.
        job_retention_hours: Hours to retain completed jobs before cleanup.

    Returns:
        Configured FastAPI application instance.
    """
    resolved_upload_dir = upload_dir or DEFAULT_UPLOAD_DIR
    resolved_output_dir = output_dir or DEFAULT_OUTPUT_DIR
    resolved_jobs_file = jobs_file or DEFAULT_JOBS_FILE

    # Ensure directories exist
    resolved_upload_dir.mkdir(parents=True, exist_ok=True)
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    resolved_jobs_file.parent.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="⚒️ Forge Upscaler",
        description="AI video super-resolution for multi-GPU forge servers.",
        version=__version__,
        docs_url="/api/docs",
        redoc_url=None,
    )

    # -- CORS -----------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -- Task manager (singleton) --------------------------------------------
    task_manager = TaskManager(
        upload_dir=resolved_upload_dir,
        output_dir=resolved_output_dir,
        jobs_file=resolved_jobs_file,
        max_upload_bytes=max_upload_bytes,
        job_retention_hours=job_retention_hours,
    )
    app.state.task_manager = task_manager

    # -- Routes ---------------------------------------------------------------
    app.include_router(api_router, prefix="/api")
    app.include_router(ws_router)

    # -- Static files ---------------------------------------------------------
    # Mount at /static to avoid catching WebSocket connections
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    # Serve index.html for the root path and any non-API/non-WS path
    from fastapi.responses import HTMLResponse

    @app.get("/", response_class=HTMLResponse)
    async def _index() -> HTMLResponse:
        """Serve the main UI page."""
        index_path = STATIC_DIR / "index.html"
        return HTMLResponse(content=index_path.read_text(encoding="utf-8"))

    # -- Lifecycle events ----------------------------------------------------
    @app.on_event("startup")
    async def _startup() -> None:
        """Load persisted jobs and start cleanup scheduler."""
        task_manager.load_jobs()
        logger.info(
            "Forge Upscaler server v%s started — uploads: %s, outputs: %s",
            __version__,
            resolved_upload_dir,
            resolved_output_dir,
        )

    @app.on_event("shutdown")
    async def _shutdown() -> None:
        """Persist jobs and cancel running tasks."""
        await task_manager.shutdown()
        logger.info("Forge Upscaler server shut down cleanly.")

    return app
