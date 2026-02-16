"""Rich-powered progress display and terminal output.

Provides a unified :class:`UpscaleProgress` context-manager that shows:
    * A main progress bar (chunks or frames completed).
    * A live panel with GPU VRAM utilisation.
    * ETA and throughput stats.
    * Styled console logging for key events.

Usage::

    with UpscaleProgress(total_chunks=plan.total_chunks) as progress:
        for chunk in plan.chunks:
            progress.update_gpu_stats(gpu_ids)
            ...
            progress.advance()
"""

from __future__ import annotations

import logging
import time
from typing import Optional

from rich.console import Console
from rich.live import Live
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    SpinnerColumn,
    TaskID,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)
from rich.table import Table
from rich.text import Text

logger = logging.getLogger(__name__)

# Shared console instance
console = Console()


# ---------------------------------------------------------------------------
# Styled printing helpers
# ---------------------------------------------------------------------------


def print_banner() -> None:
    """Print the Forge Upscaler banner."""
    banner = Text()
    banner.append("⚒️  Forge Upscaler", style="bold magenta")
    banner.append("  — AI Video Super-Resolution", style="dim")
    console.print(Panel(banner, border_style="magenta"))


def print_video_info(
    path: str,
    resolution: str,
    fps: float,
    duration: float,
    total_frames: int,
    codec: str,
    has_audio: bool,
) -> None:
    """Print a styled summary of the input video."""
    table = Table(title="📹 Input Video", show_header=False, border_style="cyan")
    table.add_column("Property", style="bold")
    table.add_column("Value")

    table.add_row("File", str(path))
    table.add_row("Resolution", resolution)
    table.add_row("FPS", f"{fps:.2f}")
    table.add_row("Duration", f"{duration:.1f}s ({duration / 60:.1f} min)")
    table.add_row("Frames", f"{total_frames:,}")
    table.add_row("Codec", codec)
    table.add_row("Audio", "✅ Yes" if has_audio else "❌ No")

    console.print(table)


def print_job_config(
    model_name: str,
    scale: int,
    gpu_names: list[str],
    chunk_frames: int,
    encoding_preset: str,
    denoise: bool,
) -> None:
    """Print a styled summary of the upscale job configuration."""
    table = Table(
        title="⚙️  Job Configuration", show_header=False, border_style="green"
    )
    table.add_column("Setting", style="bold")
    table.add_column("Value")

    table.add_row("Model", model_name)
    table.add_row("Scale", f"{scale}×")
    table.add_row("GPU(s)", ", ".join(gpu_names))
    table.add_row("Chunk size", f"{chunk_frames} frames")
    table.add_row("Encoding", encoding_preset)
    table.add_row("Denoise", "✅ Enabled" if denoise else "❌ Disabled")

    console.print(table)


def print_gpu_table(
    snapshots: list[dict[str, object]],
) -> None:
    """Print a styled GPU VRAM usage table.

    Args:
        snapshots: List of dicts with keys ``index``, ``name``,
            ``allocated_mb``, ``total_mb``, ``utilisation_pct``.
    """
    table = Table(title="🖥️  GPU Status", border_style="yellow")
    table.add_column("GPU", style="bold")
    table.add_column("Name")
    table.add_column("VRAM Used", justify="right")
    table.add_column("VRAM Total", justify="right")
    table.add_column("Utilisation", justify="right")

    for snap in snapshots:
        pct = float(snap.get("utilisation_pct", 0))
        style = "green" if pct < 70 else "yellow" if pct < 90 else "red"
        table.add_row(
            str(snap["index"]),
            str(snap.get("name", "—")),
            f"{snap['allocated_mb']:.0f} MiB",
            f"{snap['total_mb']:.0f} MiB",
            Text(f"{pct:.1f}%", style=style),
        )

    console.print(table)


def print_complete(
    output_path: str,
    elapsed_seconds: float,
    total_frames: int,
) -> None:
    """Print a styled completion message."""
    fps = total_frames / elapsed_seconds if elapsed_seconds > 0 else 0
    minutes = elapsed_seconds / 60

    msg = Text()
    msg.append("✅ Done! ", style="bold green")
    msg.append(f"Output: {output_path}\n", style="white")
    msg.append(f"   {total_frames:,} frames in {minutes:.1f} min ", style="dim")
    msg.append(f"({fps:.1f} fps)", style="dim cyan")

    console.print(Panel(msg, border_style="green"))


# ---------------------------------------------------------------------------
# Progress bar wrapper
# ---------------------------------------------------------------------------


class UpscaleProgress:
    """Rich progress-bar context manager for chunk-based processing.

    Usage::

        with UpscaleProgress(total_chunks=10) as p:
            for i in range(10):
                p.advance()
    """

    def __init__(self, total_chunks: int, description: str = "Upscaling") -> None:
        self._total = total_chunks
        self._description = description
        self._progress = Progress(
            SpinnerColumn(),
            TextColumn("[bold blue]{task.description}"),
            BarColumn(bar_width=40),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            TimeRemainingColumn(),
            console=console,
        )
        self._task_id: Optional[TaskID] = None
        self._start_time: float = 0.0

    def __enter__(self) -> "UpscaleProgress":
        self._progress.start()
        self._task_id = self._progress.add_task(
            self._description, total=self._total
        )
        self._start_time = time.monotonic()
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[object],
    ) -> None:
        self._progress.stop()

    def advance(self, steps: int = 1) -> None:
        """Advance the progress bar by *steps*."""
        if self._task_id is not None:
            self._progress.advance(self._task_id, steps)

    @property
    def elapsed(self) -> float:
        """Seconds since the progress bar was started."""
        return time.monotonic() - self._start_time
