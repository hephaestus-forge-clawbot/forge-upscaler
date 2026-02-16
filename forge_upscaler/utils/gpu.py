"""Multi-GPU discovery, selection, and frame distribution.

This module handles everything GPU-related:
    * Enumerating available CUDA devices and their properties.
    * Selecting the optimal device(s) for a given model's VRAM needs.
    * Distributing frames across multiple GPUs for data-parallel
      per-frame models (Real-ESRGAN, HAT, etc.).
    * Monitoring VRAM usage during processing.

Hardware target: 2×RTX 4090 (24 GB) + 1×RTX 5090 (32 GB).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import torch

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# GPU info
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GPUInfo:
    """Static properties of a single CUDA device.

    Attributes:
        index: CUDA device ordinal.
        name: Human-readable device name (e.g. ``'NVIDIA RTX 4090'``).
        total_memory_mb: Total VRAM in MiB.
        compute_capability: Tuple of ``(major, minor)`` SM version.
    """

    index: int
    name: str
    total_memory_mb: float
    compute_capability: tuple[int, int]

    @property
    def total_memory_gb(self) -> float:
        """Total VRAM in GiB (convenience accessor)."""
        return self.total_memory_mb / 1024.0

    @property
    def device(self) -> torch.device:
        """Return a :class:`torch.device` for this GPU."""
        return torch.device("cuda", self.index)


def discover_gpus() -> list[GPUInfo]:
    """Enumerate all available CUDA GPUs.

    Returns:
        Sorted list of :class:`GPUInfo` (by device index).
        Empty list if CUDA is unavailable.
    """
    if not torch.cuda.is_available():
        logger.warning("CUDA not available — no GPUs discovered")
        return []

    gpus: list[GPUInfo] = []
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        # PyTorch ≥2.4 uses total_memory; older versions use total_mem
        total_bytes = getattr(props, "total_memory", None) or getattr(props, "total_mem", 0)
        gpus.append(
            GPUInfo(
                index=i,
                name=props.name,
                total_memory_mb=total_bytes / (1024 * 1024),
                compute_capability=(props.major, props.minor),
            )
        )
        logger.info(
            "GPU %d: %s (%.1f GB, SM %d.%d)",
            i,
            props.name,
            total_bytes / (1024**3),
            props.major,
            props.minor,
        )

    return gpus


# ---------------------------------------------------------------------------
# Memory monitoring
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VRAMSnapshot:
    """Point-in-time VRAM usage for a single GPU.

    Attributes:
        index: GPU ordinal.
        allocated_mb: Memory currently allocated by PyTorch.
        reserved_mb: Memory reserved by the caching allocator.
        total_mb: Total device memory.
    """

    index: int
    allocated_mb: float
    reserved_mb: float
    total_mb: float

    @property
    def free_mb(self) -> float:
        """Estimated free VRAM (total − reserved)."""
        return self.total_mb - self.reserved_mb

    @property
    def utilisation_pct(self) -> float:
        """Allocated / total as a percentage."""
        if self.total_mb == 0:
            return 0.0
        return (self.allocated_mb / self.total_mb) * 100.0


def vram_snapshot(device: int | torch.device = 0) -> VRAMSnapshot:
    """Capture current VRAM usage for a device.

    Args:
        device: CUDA device index or :class:`torch.device`.

    Returns:
        :class:`VRAMSnapshot` with current memory stats.
    """
    if isinstance(device, torch.device):
        idx = device.index or 0
    else:
        idx = device

    return VRAMSnapshot(
        index=idx,
        allocated_mb=torch.cuda.memory_allocated(idx) / (1024 * 1024),
        reserved_mb=torch.cuda.memory_reserved(idx) / (1024 * 1024),
        total_mb=(getattr(torch.cuda.get_device_properties(idx), "total_memory", None) or getattr(torch.cuda.get_device_properties(idx), "total_mem", 0)) / (1024 * 1024),
    )


def vram_snapshots(gpu_ids: Optional[list[int]] = None) -> list[VRAMSnapshot]:
    """Capture VRAM usage for multiple GPUs.

    Args:
        gpu_ids: Device ordinals (``None`` = all GPUs).

    Returns:
        List of :class:`VRAMSnapshot`.
    """
    if gpu_ids is None:
        gpu_ids = list(range(torch.cuda.device_count()))
    return [vram_snapshot(i) for i in gpu_ids]


# ---------------------------------------------------------------------------
# Device selection
# ---------------------------------------------------------------------------


def select_devices(
    requested: Optional[list[int]] = None,
    min_vram_mb: float = 4000.0,
) -> list[GPUInfo]:
    """Choose which GPUs to use.

    Args:
        requested: Explicit device ordinals.  ``None`` means
            "use all GPUs that meet the VRAM threshold".
        min_vram_mb: Minimum VRAM in MiB to consider a GPU usable.

    Returns:
        Non-empty list of :class:`GPUInfo` objects.

    Raises:
        RuntimeError: If no suitable GPU is found.
    """
    all_gpus = discover_gpus()
    if not all_gpus:
        raise RuntimeError(
            "No CUDA GPUs found.  Forge-upscaler requires at least one "
            "NVIDIA GPU with ≥4 GB VRAM."
        )

    if requested is not None:
        selected = [g for g in all_gpus if g.index in requested]
        missing = set(requested) - {g.index for g in selected}
        if missing:
            raise RuntimeError(
                f"Requested GPU(s) {missing} not found.  "
                f"Available: {[g.index for g in all_gpus]}"
            )
        return selected

    # Auto-select: all GPUs with sufficient VRAM
    suitable = [g for g in all_gpus if g.total_memory_mb >= min_vram_mb]
    if not suitable:
        raise RuntimeError(
            f"No GPU with ≥{min_vram_mb:.0f} MiB VRAM found.  "
            f"Available: {[(g.index, g.total_memory_mb) for g in all_gpus]}"
        )

    logger.info(
        "Auto-selected %d GPU(s): %s",
        len(suitable),
        [f"GPU {g.index} ({g.name})" for g in suitable],
    )
    return suitable


# ---------------------------------------------------------------------------
# Frame distribution (data parallelism for per-frame models)
# ---------------------------------------------------------------------------


def distribute_frames(
    total_frames: int,
    gpu_infos: list[GPUInfo],
    weight_by_vram: bool = True,
) -> dict[int, list[int]]:
    """Assign frame indices to GPUs for data-parallel processing.

    By default, frames are distributed proportionally to each GPU's
    total VRAM (so the RTX 5090 with 32 GB gets ~40% of the work while
    each RTX 4090 with 24 GB gets ~30%).

    Args:
        total_frames: Number of frames to distribute.
        gpu_infos: Available GPUs.
        weight_by_vram: If ``True``, distribute proportionally to VRAM.
            If ``False``, distribute equally (round-robin).

    Returns:
        ``{gpu_index: [frame_indices]}`` mapping.
    """
    if not gpu_infos:
        raise ValueError("At least one GPU is required")

    assignment: dict[int, list[int]] = {g.index: [] for g in gpu_infos}

    if weight_by_vram:
        total_vram = sum(g.total_memory_mb for g in gpu_infos)
        weights = {
            g.index: g.total_memory_mb / total_vram for g in gpu_infos
        }
        # Build cumulative allocation
        gpu_order = sorted(gpu_infos, key=lambda g: g.index)
        allocated = 0
        for i, gpu in enumerate(gpu_order):
            if i == len(gpu_order) - 1:
                # Last GPU gets the remainder
                count = total_frames - allocated
            else:
                count = round(total_frames * weights[gpu.index])
            frame_start = allocated
            assignment[gpu.index] = list(range(frame_start, frame_start + count))
            allocated += count
    else:
        # Round-robin
        gpu_indices = [g.index for g in gpu_infos]
        for frame_idx in range(total_frames):
            target = gpu_indices[frame_idx % len(gpu_indices)]
            assignment[target].append(frame_idx)

    for gpu_idx, frames in assignment.items():
        logger.debug("GPU %d: assigned %d frames", gpu_idx, len(frames))

    return assignment
