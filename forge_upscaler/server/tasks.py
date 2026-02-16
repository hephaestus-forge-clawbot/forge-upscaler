"""Background task management for upscaling jobs.

Handles job creation, persistence, progress tracking, and lifecycle.
Jobs are persisted to a JSON file so they survive server restarts.
"""

from __future__ import annotations

import asyncio
import enum
import json
import logging
import os
import signal
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("forge_upscaler.server.tasks")


# ---------------------------------------------------------------------------
# Constants & enums
# ---------------------------------------------------------------------------


class JobStatus(str, enum.Enum):
    """Lifecycle states for an upscaling job."""

    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ModelTier(str, enum.Enum):
    """User-facing model tier labels."""

    SEEDVR2 = "seedvr2"
    FLASHVSR = "flashvsr"
    REALESRGAN = "realesrgan"


# Mapping from tier to CLI model argument
MODEL_TIER_TO_CLI: dict[str, str] = {
    ModelTier.SEEDVR2.value: "seedvr2",
    ModelTier.FLASHVSR.value: "flashvsr",
    ModelTier.REALESRGAN.value: "realesrgan",
}


# ---------------------------------------------------------------------------
# Job data model
# ---------------------------------------------------------------------------


@dataclass
class JobProgress:
    """Real-time progress information for a running job."""

    current_frame: int = 0
    total_frames: int = 0
    fps: float = 0.0
    eta_seconds: float = 0.0
    percent: float = 0.0
    stage: str = "waiting"
    gpu_utilization: float = 0.0


@dataclass
class JobRecord:
    """Persistent record of an upscaling job.

    Attributes:
        job_id: Unique identifier (UUID4).
        status: Current lifecycle state.
        created_at: ISO 8601 creation timestamp.
        updated_at: ISO 8601 last-update timestamp.
        input_filename: Original uploaded filename.
        input_path: Absolute path to uploaded file.
        output_path: Absolute path to output file (when complete).
        model: Selected model tier.
        scale: Scale factor (2 or 4).
        gpu_ids: GPU indices to use.
        denoise: Whether denoising is enabled.
        output_format: Output container format (mp4/mkv).
        quality: Encoding quality preset.
        progress: Real-time progress data.
        error_message: Error details if job failed.
        file_size_bytes: Size of the uploaded input file.
        output_size_bytes: Size of the output file (when complete).
        duration_seconds: Processing wall-clock time.
        input_resolution: Source resolution string (e.g. "1920x1080").
        output_resolution: Output resolution string.
        video_duration: Source video duration in seconds.
    """

    job_id: str = ""
    status: str = JobStatus.QUEUED.value
    created_at: str = ""
    updated_at: str = ""
    input_filename: str = ""
    input_path: str = ""
    output_path: str = ""
    model: str = ModelTier.SEEDVR2.value
    scale: int = 2
    gpu_ids: list[int] = field(default_factory=lambda: [0])
    denoise: bool = False
    output_format: str = "mp4"
    quality: str = "high"
    progress: dict[str, Any] = field(default_factory=dict)
    error_message: str = ""
    file_size_bytes: int = 0
    output_size_bytes: int = 0
    duration_seconds: float = 0.0
    input_resolution: str = ""
    output_resolution: str = ""
    video_duration: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "JobRecord":
        """Deserialize from a dictionary."""
        # Handle missing fields gracefully
        known_fields = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known_fields}
        return cls(**filtered)


# ---------------------------------------------------------------------------
# Task manager
# ---------------------------------------------------------------------------


class TaskManager:
    """Manages the lifecycle of upscaling jobs.

    Responsibilities:
        - Job CRUD operations
        - Persistence to/from JSON file
        - Background subprocess management for forge-upscale CLI
        - Progress tracking via log file parsing
        - Automatic cleanup of old jobs

    Attributes:
        upload_dir: Directory for uploaded video files.
        output_dir: Directory for upscaled output files.
        jobs_file: Path to the JSON persistence file.
        max_upload_bytes: Maximum upload file size.
        job_retention_hours: Hours before completed jobs are cleaned up.
    """

    def __init__(
        self,
        upload_dir: Path,
        output_dir: Path,
        jobs_file: Path,
        max_upload_bytes: int,
        job_retention_hours: int,
    ) -> None:
        self.upload_dir = upload_dir
        self.output_dir = output_dir
        self.jobs_file = jobs_file
        self.max_upload_bytes = max_upload_bytes
        self.job_retention_hours = job_retention_hours

        self._jobs: dict[str, JobRecord] = {}
        self._processes: dict[str, subprocess.Popen[bytes]] = {}
        self._progress: dict[str, JobProgress] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._lock = asyncio.Lock()

    # -- Persistence ----------------------------------------------------------

    def load_jobs(self) -> None:
        """Load jobs from the JSON persistence file."""
        if not self.jobs_file.exists():
            logger.info("No existing jobs file found at %s", self.jobs_file)
            return

        try:
            data = json.loads(self.jobs_file.read_text(encoding="utf-8"))
            for job_data in data.get("jobs", []):
                record = JobRecord.from_dict(job_data)
                # Reset any 'processing' jobs to 'failed' on reload
                if record.status == JobStatus.PROCESSING.value:
                    record.status = JobStatus.FAILED.value
                    record.error_message = "Server restarted during processing."
                self._jobs[record.job_id] = record
            logger.info("Loaded %d jobs from %s", len(self._jobs), self.jobs_file)
        except (json.JSONDecodeError, KeyError) as exc:
            logger.warning("Failed to load jobs file: %s", exc)

    def save_jobs(self) -> None:
        """Persist all jobs to the JSON file."""
        payload = {
            "version": 1,
            "saved_at": datetime.now(timezone.utc).isoformat(),
            "jobs": [job.to_dict() for job in self._jobs.values()],
        }
        tmp_path = self.jobs_file.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
        tmp_path.rename(self.jobs_file)

    # -- Job CRUD -------------------------------------------------------------

    def create_job(
        self,
        input_filename: str,
        input_path: Path,
        model: str,
        scale: int,
        gpu_ids: list[int],
        denoise: bool,
        output_format: str,
        quality: str,
        file_size_bytes: int,
    ) -> JobRecord:
        """Create a new upscaling job.

        Args:
            input_filename: Original filename of the uploaded video.
            input_path: Absolute path to the uploaded file.
            model: Model tier identifier.
            scale: Upscale factor (2 or 4).
            gpu_ids: GPU indices to use.
            denoise: Enable denoising.
            output_format: Output container format.
            quality: Encoding quality preset.
            file_size_bytes: Size of the uploaded file.

        Returns:
            The created JobRecord.
        """
        now = datetime.now(timezone.utc).isoformat()
        job_id = str(uuid.uuid4())[:8]

        output_stem = f"{input_path.stem}_upscaled_{job_id}"
        output_path = self.output_dir / f"{output_stem}.{output_format}"

        record = JobRecord(
            job_id=job_id,
            status=JobStatus.QUEUED.value,
            created_at=now,
            updated_at=now,
            input_filename=input_filename,
            input_path=str(input_path),
            output_path=str(output_path),
            model=model,
            scale=scale,
            gpu_ids=gpu_ids,
            denoise=denoise,
            output_format=output_format,
            quality=quality,
            file_size_bytes=file_size_bytes,
        )

        self._jobs[job_id] = record
        self._progress[job_id] = JobProgress()
        self.save_jobs()
        logger.info("Created job %s: %s → %s (%s, %dx)", job_id, input_filename, output_path, model, scale)
        return record

    def get_job(self, job_id: str) -> Optional[JobRecord]:
        """Get a job by its ID."""
        return self._jobs.get(job_id)

    def get_all_jobs(self) -> list[JobRecord]:
        """Get all jobs, sorted by creation time (newest first)."""
        return sorted(
            self._jobs.values(),
            key=lambda j: j.created_at,
            reverse=True,
        )

    def get_progress(self, job_id: str) -> Optional[JobProgress]:
        """Get real-time progress for a job."""
        return self._progress.get(job_id)

    def delete_job(self, job_id: str) -> bool:
        """Cancel and delete a job, removing associated files.

        Returns:
            True if the job existed and was deleted.
        """
        record = self._jobs.get(job_id)
        if record is None:
            return False

        # Cancel if running
        self._cancel_process(job_id)

        # Clean up files
        for path_str in (record.input_path, record.output_path):
            path = Path(path_str)
            if path.exists():
                try:
                    path.unlink()
                    logger.info("Deleted file: %s", path)
                except OSError as exc:
                    logger.warning("Failed to delete %s: %s", path, exc)

        del self._jobs[job_id]
        self._progress.pop(job_id, None)
        self._tasks.pop(job_id, None)
        self.save_jobs()
        logger.info("Deleted job %s", job_id)
        return True

    # -- Process management ---------------------------------------------------

    async def start_job(self, job_id: str) -> None:
        """Start processing an upscaling job in the background.

        Launches the forge-upscale CLI as a subprocess and monitors
        its output for progress information.

        Args:
            job_id: The job to start.
        """
        record = self._jobs.get(job_id)
        if record is None:
            logger.error("Cannot start unknown job: %s", job_id)
            return

        if record.status != JobStatus.QUEUED.value:
            logger.warning("Job %s is not queued (status: %s)", job_id, record.status)
            return

        record.status = JobStatus.PROCESSING.value
        record.updated_at = datetime.now(timezone.utc).isoformat()
        self.save_jobs()

        # Launch in a background asyncio task
        task = asyncio.create_task(self._run_upscale(job_id))
        self._tasks[job_id] = task

    async def _run_upscale(self, job_id: str) -> None:
        """Execute the upscale CLI subprocess and track progress.

        This runs in a background asyncio task. It launches the
        forge-upscale CLI and parses its stdout/stderr for progress
        information which is stored in self._progress.
        """
        record = self._jobs.get(job_id)
        if record is None:
            return

        progress = self._progress.setdefault(job_id, JobProgress())
        progress.stage = "starting"
        start_time = time.monotonic()

        # Probe video for metadata first
        try:
            from forge_upscaler.pipeline.video import probe_video

            info = probe_video(Path(record.input_path))
            record.input_resolution = f"{info.width}x{info.height}"
            record.video_duration = info.duration_seconds
            progress.total_frames = info.total_frames

            out_w = info.width * record.scale
            out_h = info.height * record.scale
            record.output_resolution = f"{out_w}x{out_h}"
            self.save_jobs()
        except Exception as exc:
            logger.warning("Failed to probe video: %s", exc)

        # Build CLI command
        model_cli = MODEL_TIER_TO_CLI.get(record.model, record.model)
        gpu_str = ",".join(str(g) for g in record.gpu_ids)

        # Resolve the forge-upscale binary from the same Python env
        import sys
        forge_bin = Path(sys.executable).parent / "forge-upscale"
        if not forge_bin.exists():
            forge_bin = Path("forge-upscale")  # fallback to PATH

        cmd = [
            str(forge_bin), "upscale",
            str(record.input_path),
            "-o", str(record.output_path),
            "--model", model_cli,
            "--scale", str(record.scale),
            "--gpu", gpu_str,
            "--quality", record.quality,
            "--format", record.output_format,
            "--verbose",
        ]

        if record.denoise:
            cmd.append("--denoise")

        logger.info("Starting upscale subprocess: %s", " ".join(cmd))
        progress.stage = "processing"

        # Ensure conda env bin dirs are on PATH for subprocess (ffmpeg etc.)
        sub_env = {**os.environ, "PYTHONUNBUFFERED": "1"}
        conda_bin = str(Path(sys.executable).parent)
        if conda_bin not in sub_env.get("PATH", ""):
            sub_env["PATH"] = f"{conda_bin}:{sub_env.get('PATH', '')}"

        try:
            process = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=sub_env,
            )

            # Read stderr for progress (Rich outputs there)
            async def _read_stream(
                stream: asyncio.StreamReader,
                is_stderr: bool = False,
            ) -> str:
                """Read subprocess stream and parse progress."""
                lines: list[str] = []
                while True:
                    line_bytes = await stream.readline()
                    if not line_bytes:
                        break
                    line = line_bytes.decode("utf-8", errors="replace").strip()
                    lines.append(line)

                    # Parse progress from output
                    self._parse_progress_line(job_id, line, start_time)

                return "\n".join(lines)

            stdout_task = asyncio.create_task(_read_stream(process.stdout, is_stderr=False))
            stderr_task = asyncio.create_task(_read_stream(process.stderr, is_stderr=True))

            returncode = await process.wait()
            stdout_text = await stdout_task
            stderr_text = await stderr_task

            elapsed = time.monotonic() - start_time
            record.duration_seconds = elapsed
            record.updated_at = datetime.now(timezone.utc).isoformat()

            if returncode == 0:
                record.status = JobStatus.COMPLETED.value
                progress.percent = 100.0
                progress.stage = "complete"

                output_path = Path(record.output_path)
                if output_path.exists():
                    record.output_size_bytes = output_path.stat().st_size

                logger.info(
                    "Job %s completed in %.1fs — output: %s",
                    job_id, elapsed, record.output_path,
                )
            else:
                record.status = JobStatus.FAILED.value
                record.error_message = stderr_text[-1000:] if stderr_text else f"Exit code {returncode}"
                progress.stage = "failed"
                logger.error("Job %s failed (exit %d): %s", job_id, returncode, record.error_message[:200])

        except asyncio.CancelledError:
            record.status = JobStatus.CANCELLED.value
            progress.stage = "cancelled"
            logger.info("Job %s was cancelled", job_id)
        except Exception as exc:
            record.status = JobStatus.FAILED.value
            record.error_message = str(exc)
            progress.stage = "failed"
            logger.exception("Job %s failed with exception", job_id)
        finally:
            record.updated_at = datetime.now(timezone.utc).isoformat()
            self.save_jobs()
            self._tasks.pop(job_id, None)

    def _parse_progress_line(self, job_id: str, line: str, start_time: float) -> None:
        """Parse a log line for progress information.

        Looks for patterns like:
        - "chunk X/Y" → update percent
        - "frame X/Y" → update frame count
        - "FPS: X" → update fps
        """
        progress = self._progress.get(job_id)
        if progress is None:
            return

        line_lower = line.lower()

        # Try to extract chunk progress: "chunk 3/10" or "Chunk 3 of 10"
        if "chunk" in line_lower:
            import re
            match = re.search(r"chunk\s+(\d+)\s*[/of]+\s*(\d+)", line_lower)
            if match:
                current = int(match.group(1))
                total = int(match.group(2))
                if total > 0:
                    progress.percent = min((current / total) * 100, 99.9)
                    elapsed = time.monotonic() - start_time
                    if current > 0:
                        progress.eta_seconds = (elapsed / current) * (total - current)

        # Try to extract frame count
        if "frame" in line_lower:
            import re
            match = re.search(r"(\d+)\s*frames?", line_lower)
            if match:
                progress.current_frame = int(match.group(1))

        # Try to extract FPS
        if "fps" in line_lower:
            import re
            match = re.search(r"([\d.]+)\s*fps", line_lower)
            if match:
                progress.fps = float(match.group(1))

        # Encoding stage detection
        if "encoding" in line_lower or "muxing" in line_lower:
            progress.stage = "encoding"

    def _cancel_process(self, job_id: str) -> None:
        """Cancel a running subprocess for a job."""
        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
            logger.info("Cancelled task for job %s", job_id)

        proc = self._processes.get(job_id)
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGTERM)
                proc.wait(timeout=5)
            except (subprocess.TimeoutExpired, OSError):
                proc.kill()
            logger.info("Killed process for job %s", job_id)

    # -- GPU status -----------------------------------------------------------

    @staticmethod
    def get_gpu_status() -> list[dict[str, Any]]:
        """Query GPU utilization via nvidia-smi.

        Returns:
            List of GPU info dicts with keys: index, name, utilization,
            memory_used_mb, memory_total_mb, temperature.
        """
        try:
            result = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=index,name,utilization.gpu,memory.used,memory.total,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                timeout=10,
            )

            if result.returncode != 0:
                return []

            gpus: list[dict[str, Any]] = []
            for line in result.stdout.strip().split("\n"):
                if not line.strip():
                    continue
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 6:
                    gpus.append({
                        "index": int(parts[0]),
                        "name": parts[1],
                        "utilization": float(parts[2]),
                        "memory_used_mb": float(parts[3]),
                        "memory_total_mb": float(parts[4]),
                        "temperature": float(parts[5]),
                    })
            return gpus
        except (FileNotFoundError, subprocess.TimeoutExpired, Exception) as exc:
            logger.debug("nvidia-smi query failed: %s", exc)
            return []

    # -- Cleanup --------------------------------------------------------------

    async def cleanup_old_jobs(self) -> int:
        """Remove jobs older than the retention period.

        Returns:
            Number of jobs cleaned up.
        """
        cutoff = datetime.now(timezone.utc).timestamp() - (self.job_retention_hours * 3600)
        to_remove: list[str] = []

        for job_id, record in self._jobs.items():
            if record.status in (JobStatus.COMPLETED.value, JobStatus.FAILED.value, JobStatus.CANCELLED.value):
                try:
                    created = datetime.fromisoformat(record.created_at).timestamp()
                    if created < cutoff:
                        to_remove.append(job_id)
                except (ValueError, TypeError):
                    continue

        for job_id in to_remove:
            self.delete_job(job_id)

        if to_remove:
            logger.info("Cleaned up %d old jobs", len(to_remove))

        return len(to_remove)

    # -- Shutdown -------------------------------------------------------------

    async def shutdown(self) -> None:
        """Gracefully shut down: cancel all running tasks and save state."""
        for job_id in list(self._tasks.keys()):
            self._cancel_process(job_id)

        # Wait briefly for tasks to finish
        tasks = [t for t in self._tasks.values() if not t.done()]
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

        self.save_jobs()
        logger.info("Task manager shut down — %d jobs persisted", len(self._jobs))
