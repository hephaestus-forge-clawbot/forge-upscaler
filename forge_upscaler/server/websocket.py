"""WebSocket endpoints for real-time progress streaming.

Provides a WebSocket connection per job that streams progress updates
(frame count, FPS, ETA, GPU utilization) to the frontend.

Usage::

    ws = new WebSocket("ws://host:port/ws/progress/JOB_ID");
    ws.onmessage = (event) => {
        const data = JSON.parse(event.data);
        updateProgressBar(data.percent);
    };
"""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from forge_upscaler.server.tasks import JobStatus, TaskManager

logger = logging.getLogger("forge_upscaler.server.websocket")

router = APIRouter()

# Update interval in seconds
PROGRESS_INTERVAL: float = 0.5


@router.websocket("/ws/progress/{job_id}")
async def progress_websocket(websocket: WebSocket, job_id: str) -> None:
    """Stream real-time progress updates for a specific job.

    Sends JSON messages every 500ms with progress data including:
    - current_frame, total_frames
    - fps, eta_seconds, percent
    - stage (waiting/processing/encoding/complete/failed)
    - gpu_utilization

    The connection is kept alive until the job completes, fails,
    or the client disconnects.

    Args:
        websocket: The WebSocket connection.
        job_id: The job to monitor.
    """
    await websocket.accept()
    logger.info("WebSocket connected for job %s", job_id)

    tm: TaskManager = websocket.app.state.task_manager

    try:
        while True:
            record = tm.get_job(job_id)
            if record is None:
                await websocket.send_json({
                    "error": f"Job {job_id} not found",
                    "stage": "error",
                })
                break

            progress = tm.get_progress(job_id)

            # Build progress message
            message: dict[str, Any] = {
                "job_id": job_id,
                "status": record.status,
                "current_frame": progress.current_frame if progress else 0,
                "total_frames": progress.total_frames if progress else 0,
                "fps": progress.fps if progress else 0.0,
                "eta_seconds": progress.eta_seconds if progress else 0.0,
                "percent": progress.percent if progress else 0.0,
                "stage": progress.stage if progress else "waiting",
                "gpu_utilization": progress.gpu_utilization if progress else 0.0,
                "duration_seconds": record.duration_seconds,
                "input_resolution": record.input_resolution,
                "output_resolution": record.output_resolution,
            }

            # Add GPU stats periodically
            gpus = TaskManager.get_gpu_status()
            if gpus:
                message["gpus"] = gpus
                # Update the progress GPU utilization with actual data
                relevant_gpus = [g for g in gpus if g["index"] in record.gpu_ids]
                if relevant_gpus and progress:
                    progress.gpu_utilization = sum(
                        g["utilization"] for g in relevant_gpus
                    ) / len(relevant_gpus)
                    message["gpu_utilization"] = progress.gpu_utilization

            await websocket.send_json(message)

            # Check if job is in a terminal state
            if record.status in (
                JobStatus.COMPLETED.value,
                JobStatus.FAILED.value,
                JobStatus.CANCELLED.value,
            ):
                # Send one final update and close
                message["stage"] = record.status
                if record.status == JobStatus.COMPLETED.value:
                    message["percent"] = 100.0
                    message["output_size_bytes"] = record.output_size_bytes
                elif record.status == JobStatus.FAILED.value:
                    message["error_message"] = record.error_message
                await websocket.send_json(message)
                break

            await asyncio.sleep(PROGRESS_INTERVAL)

    except WebSocketDisconnect:
        logger.info("WebSocket disconnected for job %s", job_id)
    except Exception as exc:
        logger.exception("WebSocket error for job %s: %s", job_id, exc)
        try:
            await websocket.send_json({"error": str(exc), "stage": "error"})
        except Exception:
            pass
    finally:
        try:
            await websocket.close()
        except Exception:
            pass
