"""API route definitions for Forge Upscaler server.

All REST endpoints are defined here and mounted under ``/api``.

Endpoints:
    POST   /api/upload           — Upload a video file
    POST   /api/upscale          — Start an upscaling job
    GET    /api/jobs              — List all jobs
    GET    /api/jobs/{id}         — Get job status
    GET    /api/jobs/{id}/download — Download result
    DELETE /api/jobs/{id}         — Cancel/delete job
    GET    /api/gpu-status        — GPU utilization
    GET    /api/health            — Health check
"""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from forge_upscaler.server.tasks import JobStatus, TaskManager

logger = logging.getLogger("forge_upscaler.server.routes")

router = APIRouter()


# ---------------------------------------------------------------------------
# Request / response models
# ---------------------------------------------------------------------------


class UpscaleRequest(BaseModel):
    """Request body for starting an upscale job."""

    input_path: str = Field(..., description="Path to the uploaded input file (from /api/upload response).")
    model: str = Field(default="seedvr2", description="Model tier: seedvr2, flashvsr, realesrgan.")
    scale: int = Field(default=2, ge=2, le=4, description="Upscale factor (2 or 4).")
    gpu_ids: list[int] = Field(default=[0], description="GPU indices to use.")
    denoise: bool = Field(default=False, description="Enable denoising pre-processing.")
    output_format: str = Field(default="mp4", description="Output format: mp4 or mkv.")
    quality: str = Field(default="high", description="Encoding preset: high, balanced, fast, archive.")


class UploadResponse(BaseModel):
    """Response from file upload."""

    filename: str
    path: str
    size_bytes: int
    message: str


class JobResponse(BaseModel):
    """Serialized job record for API responses."""

    job_id: str
    status: str
    created_at: str
    updated_at: str
    input_filename: str
    model: str
    scale: int
    denoise: bool
    output_format: str
    quality: str
    progress: dict[str, Any]
    error_message: str
    file_size_bytes: int
    output_size_bytes: int
    duration_seconds: float
    input_resolution: str
    output_resolution: str
    video_duration: float


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------


def _get_task_manager(request: Request) -> TaskManager:
    """Extract the TaskManager from the app state."""
    return request.app.state.task_manager


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.get("/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint."""
    from forge_upscaler import __version__
    return {"status": "ok", "version": __version__}


@router.post("/upload", response_model=UploadResponse)
async def upload_video(
    request: Request,
    file: UploadFile = File(...),
) -> UploadResponse:
    """Upload a video file for upscaling.

    Accepts video files up to the configured max size (default 10 GB).
    Files are saved to the upload directory with a unique prefix to
    avoid collisions.

    Args:
        request: FastAPI request object.
        file: The uploaded video file.

    Returns:
        Upload confirmation with the server-side file path.
    """
    tm = _get_task_manager(request)

    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided.")

    # Validate file extension
    valid_extensions = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv", ".wmv", ".m4v"}
    suffix = Path(file.filename).suffix.lower()
    if suffix not in valid_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Supported: {', '.join(sorted(valid_extensions))}",
        )

    # Generate unique filename
    import uuid
    unique_prefix = str(uuid.uuid4())[:8]
    safe_name = f"{unique_prefix}_{file.filename}"
    dest_path = tm.upload_dir / safe_name

    # Stream upload to disk
    total_bytes = 0
    try:
        with dest_path.open("wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)  # 1 MB chunks
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > tm.max_upload_bytes:
                    dest_path.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum size ({tm.max_upload_bytes // (1024**3)} GB).",
                    )
                out.write(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        dest_path.unlink(missing_ok=True)
        logger.exception("Upload failed for %s", file.filename)
        raise HTTPException(status_code=500, detail=f"Upload failed: {exc}") from exc

    logger.info("Uploaded %s (%d bytes) → %s", file.filename, total_bytes, dest_path)

    return UploadResponse(
        filename=file.filename,
        path=str(dest_path),
        size_bytes=total_bytes,
        message=f"Uploaded successfully ({total_bytes / (1024 * 1024):.1f} MB)",
    )


@router.post("/upscale")
async def start_upscale(
    request: Request,
    body: UpscaleRequest,
) -> dict[str, Any]:
    """Start an upscaling job with the specified options.

    The job is created immediately and processing begins in the
    background. Use the WebSocket endpoint or GET /api/jobs/{id}
    to monitor progress.

    Args:
        request: FastAPI request object.
        body: Upscale configuration.

    Returns:
        Job ID and initial status.
    """
    tm = _get_task_manager(request)

    input_path = Path(body.input_path)
    if not input_path.exists():
        raise HTTPException(status_code=404, detail=f"Input file not found: {body.input_path}")

    # Validate model
    valid_models = {"seedvr2", "flashvsr", "realesrgan"}
    if body.model not in valid_models:
        raise HTTPException(status_code=400, detail=f"Invalid model. Choose from: {', '.join(valid_models)}")

    # Validate scale
    if body.scale not in (2, 4):
        raise HTTPException(status_code=400, detail="Scale must be 2 or 4.")

    # Validate quality
    valid_qualities = {"high", "balanced", "fast", "archive"}
    if body.quality not in valid_qualities:
        raise HTTPException(status_code=400, detail=f"Invalid quality. Choose from: {', '.join(valid_qualities)}")

    # Validate format
    valid_formats = {"mp4", "mkv"}
    if body.output_format not in valid_formats:
        raise HTTPException(status_code=400, detail=f"Invalid format. Choose from: {', '.join(valid_formats)}")

    record = tm.create_job(
        input_filename=input_path.name,
        input_path=input_path,
        model=body.model,
        scale=body.scale,
        gpu_ids=body.gpu_ids,
        denoise=body.denoise,
        output_format=body.output_format,
        quality=body.quality,
        file_size_bytes=input_path.stat().st_size,
    )

    # Start processing
    await tm.start_job(record.job_id)

    return {
        "job_id": record.job_id,
        "status": record.status,
        "message": f"Job {record.job_id} started — {body.model} {body.scale}x upscale",
    }


@router.get("/jobs")
async def list_jobs(request: Request) -> dict[str, Any]:
    """List all jobs with their current status.

    Returns:
        Dictionary with 'jobs' list and summary counts.
    """
    tm = _get_task_manager(request)
    jobs = tm.get_all_jobs()

    # Build summary counts
    counts: dict[str, int] = {}
    for status in JobStatus:
        counts[status.value] = sum(1 for j in jobs if j.status == status.value)

    job_dicts: list[dict[str, Any]] = []
    for job in jobs:
        jd = job.to_dict()
        # Inject live progress
        progress = tm.get_progress(job.job_id)
        if progress is not None:
            jd["progress"] = {
                "current_frame": progress.current_frame,
                "total_frames": progress.total_frames,
                "fps": progress.fps,
                "eta_seconds": progress.eta_seconds,
                "percent": progress.percent,
                "stage": progress.stage,
                "gpu_utilization": progress.gpu_utilization,
            }
        job_dicts.append(jd)

    return {
        "jobs": job_dicts,
        "counts": counts,
        "total": len(jobs),
    }


@router.get("/jobs/{job_id}")
async def get_job(request: Request, job_id: str) -> dict[str, Any]:
    """Get detailed status for a specific job.

    Args:
        request: FastAPI request object.
        job_id: The job identifier.

    Returns:
        Full job record with live progress data.
    """
    tm = _get_task_manager(request)
    record = tm.get_job(job_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    result = record.to_dict()

    # Inject live progress
    progress = tm.get_progress(job_id)
    if progress is not None:
        result["progress"] = {
            "current_frame": progress.current_frame,
            "total_frames": progress.total_frames,
            "fps": progress.fps,
            "eta_seconds": progress.eta_seconds,
            "percent": progress.percent,
            "stage": progress.stage,
            "gpu_utilization": progress.gpu_utilization,
        }

    return result


@router.get("/jobs/{job_id}/download")
async def download_result(request: Request, job_id: str) -> FileResponse:
    """Download the upscaled output video.

    Args:
        request: FastAPI request object.
        job_id: The job identifier.

    Returns:
        Streaming file download response.

    Raises:
        HTTPException: If job not found, not completed, or file missing.
    """
    tm = _get_task_manager(request)
    record = tm.get_job(job_id)

    if record is None:
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    if record.status != JobStatus.COMPLETED.value:
        raise HTTPException(status_code=400, detail=f"Job is not completed (status: {record.status}).")

    output_path = Path(record.output_path)
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Output file not found on disk.")

    # Determine content type
    content_type_map = {
        ".mp4": "video/mp4",
        ".mkv": "video/x-matroska",
        ".webm": "video/webm",
    }
    content_type = content_type_map.get(output_path.suffix.lower(), "application/octet-stream")

    return FileResponse(
        path=str(output_path),
        filename=output_path.name,
        media_type=content_type,
    )


@router.delete("/jobs/{job_id}")
async def delete_job(request: Request, job_id: str) -> dict[str, str]:
    """Cancel and delete a job, removing all associated files.

    Args:
        request: FastAPI request object.
        job_id: The job identifier.

    Returns:
        Confirmation message.
    """
    tm = _get_task_manager(request)

    if not tm.delete_job(job_id):
        raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

    return {"message": f"Job {job_id} deleted.", "job_id": job_id}


@router.get("/gpu-status")
async def gpu_status(request: Request) -> dict[str, Any]:
    """Get current GPU utilization from nvidia-smi.

    Returns:
        List of GPU info objects.
    """
    gpus = TaskManager.get_gpu_status()
    return {
        "gpus": gpus,
        "count": len(gpus),
    }
