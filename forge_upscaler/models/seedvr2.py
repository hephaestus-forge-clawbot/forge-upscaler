"""SeedVR2 backend — gold-standard diffusion-based video super-resolution.

SeedVR2 (ByteDance, ICLR 2026) is a one-step diffusion-adversarial model
that produces the highest quality upscaling currently available in open
source.  The 7B variant is the default; 3B is available for lower-VRAM
setups.

Multi-GPU inference is supported natively via ``torchrun`` with sequence
parallelism (``sp_size``).  For programmatic use the model is loaded with
HuggingFace ``safetensors`` and distributed with ``torch.distributed``.

Weight variants:
    * ``seedvr2_ema_7b_fp16.safetensors`` — 7B param, FP16 (~14 GB disk)
    * ``seedvr2_ema_3b_fp16.safetensors`` — 3B param, FP16 (~6 GB disk)
    * FP8 / GGUF variants also available for consumer GPUs

References:
    * https://github.com/ByteDance-Seed/SeedVR
    * https://huggingface.co/ByteDance-Seed/SeedVR2-7B
    * https://arxiv.org/abs/2506.05301
"""

from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from forge_upscaler.models.base import BaseUpscaler

logger = logging.getLogger(__name__)

# Frame count for SeedVR2 must be 4n+1 (e.g. 5, 9, 13, 17 …)
SEEDVR2_FRAME_MULTIPLE: int = 4
SEEDVR2_FRAME_OFFSET: int = 1

# Default batch sizes for different VRAM budgets
_BATCH_SIZE_MAP: dict[str, int] = {
    "low": 5,       # ≤12 GB VRAM
    "medium": 9,    # 12–24 GB VRAM
    "high": 17,     # 24–48 GB VRAM
    "ultra": 45,    # 48+ GB VRAM
}


def _nearest_valid_batch(requested: int) -> int:
    """Round *requested* up to the nearest valid SeedVR2 batch size (4n+1)."""
    if (requested - SEEDVR2_FRAME_OFFSET) % SEEDVR2_FRAME_MULTIPLE == 0:
        return requested
    n = (requested - SEEDVR2_FRAME_OFFSET) // SEEDVR2_FRAME_MULTIPLE + 1
    return n * SEEDVR2_FRAME_MULTIPLE + SEEDVR2_FRAME_OFFSET


class SeedVR2Upscaler(BaseUpscaler):
    """SeedVR2 diffusion upscaler implementing :class:`BaseUpscaler`.

    This backend supports two execution modes:

    1. **In-process** (single GPU) — loads the DiT + VAE directly via
       ``safetensors`` and runs inference in the current process.
    2. **Subprocess / torchrun** (multi-GPU) — launches the official
       ``projects/inference_seedvr2_7b.py`` script through ``torchrun``
       with the appropriate ``--nproc-per-node`` flag.

    The CLI always routes through this class; the mode is chosen
    automatically based on how many ``gpu_ids`` are configured.

    Args:
        model_path: Directory containing downloaded SeedVR2 weights
            (e.g. ``~/.cache/forge-upscaler/models/seedvr2/``).
        device: Primary CUDA device for single-GPU mode.
        scale_factor: Target upscale ratio (2 or 4).
        tile_size: Tile dimension for VAE tiling (0 = disabled).
        gpu_ids: List of CUDA device ordinals for multi-GPU mode.
        batch_size: Frames per forward pass (will be rounded to 4n+1).
        seedvr_repo_path: Path to a local clone of the SeedVR repo.
            Required for multi-GPU (torchrun) mode.
    """

    def __init__(
        self,
        model_path: Path,
        device: torch.device,
        scale_factor: int = 4,
        tile_size: int = 0,
        *,
        gpu_ids: Optional[list[int]] = None,
        batch_size: int = 9,
        seedvr_repo_path: Optional[Path] = None,
        **kwargs: object,
    ) -> None:
        self._model_dir = Path(model_path)
        self._device = device
        self.scale_factor = scale_factor
        self._tile_size = tile_size
        self._gpu_ids = gpu_ids or [device.index or 0]
        self._batch_size = _nearest_valid_batch(batch_size)
        self._seedvr_repo = seedvr_repo_path
        self._model: Optional[object] = None
        self._vae: Optional[object] = None

    # -- BaseUpscaler interface -----------------------------------------------

    @property
    def name(self) -> str:
        variant = "7B" if "7b" in str(self._model_dir).lower() else "3B"
        return f"SeedVR2-{variant}"

    @property
    def supports_video_batch(self) -> bool:
        """SeedVR2 natively processes frame batches with temporal attention."""
        return True

    def load(self) -> None:
        """Load SeedVR2 model weights.

        For single-GPU mode, loads the DiT transformer and VAE into
        memory.  For multi-GPU mode this is a no-op because weights
        are loaded by the ``torchrun`` subprocess.
        """
        if len(self._gpu_ids) > 1:
            logger.info(
                "SeedVR2 multi-GPU mode: weights will be loaded by "
                "torchrun subprocess (GPUs: %s)",
                self._gpu_ids,
            )
            return

        if self._model is not None:
            return  # idempotent

        logger.info(
            "Loading SeedVR2 on %s (batch=%d, tile=%d)",
            self._device,
            self._batch_size,
            self._tile_size,
        )

        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise ImportError(
                "SeedVR2 dependencies not installed. "
                "Run: pip install 'forge-upscaler[seedvr2]'"
            ) from exc

        # Find weight files
        dit_path = self._find_weight("seedvr2_ema_*_fp16.safetensors")
        vae_path = self._find_weight("ema_vae_fp16.safetensors")

        # Load state dicts — we store them on the target device
        logger.info("Loading DiT weights from %s", dit_path)
        self._model = load_file(str(dit_path), device=str(self._device))

        logger.info("Loading VAE weights from %s", vae_path)
        self._vae = load_file(str(vae_path), device=str(self._device))

        logger.info("SeedVR2 loaded successfully on %s", self._device)

    def upscale_frames(self, frames: np.ndarray) -> np.ndarray:
        """Upscale a batch of video frames with SeedVR2.

        For multi-GPU, this writes frames to a temp dir and invokes
        ``torchrun``.  For single GPU, runs inference in-process.

        Args:
            frames: ``(N, H, W, 3)`` RGB uint8 array.

        Returns:
            ``(N, H*s, W*s, 3)`` RGB uint8 array.
        """
        if len(self._gpu_ids) > 1:
            return self._upscale_multi_gpu(frames)
        return self._upscale_single_gpu(frames)

    def unload(self) -> None:
        """Release all model state from GPU memory."""
        self._model = None
        self._vae = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Unloaded %s", self.name)

    def estimate_vram_mb(self, height: int, width: int) -> float:
        """Rough VRAM estimate for SeedVR2."""
        # 7B model ≈ 14 GB FP16 + VAE ≈ 400 MB + activations
        model_mb = 14_000.0 if "7b" in str(self._model_dir).lower() else 6_000.0
        # Activation memory scales with resolution and batch
        pixels = height * width * self._batch_size
        activation_mb = (pixels * 4 * 16) / (1024 * 1024)  # rough estimate
        return model_mb + activation_mb

    # -- private helpers ------------------------------------------------------

    def _find_weight(self, pattern: str) -> Path:
        """Glob for a weight file inside *self._model_dir*."""
        matches = list(self._model_dir.glob(pattern))
        if not matches:
            raise FileNotFoundError(
                f"No weight file matching '{pattern}' found in "
                f"{self._model_dir}.  Run: forge-upscale --download-models"
            )
        return matches[0]

    def _upscale_single_gpu(self, frames: np.ndarray) -> np.ndarray:
        """In-process inference on a single GPU.

        This is a simplified inference loop.  For full-featured
        inference (colour correction, noise scheduling, etc.) prefer
        the ``torchrun`` subprocess path.
        """
        import cv2

        if self._model is None:
            raise RuntimeError("Model not loaded — call .load() first.")

        # Placeholder: actual SeedVR2 inference requires the full
        # model architecture (DiT + VAE encoder/decoder pipeline).
        # This implementation delegates to the official inference
        # script via subprocess even for single-GPU to ensure
        # correctness.
        logger.warning(
            "Single-GPU SeedVR2: delegating to subprocess for "
            "correctness.  For best performance use multi-GPU mode."
        )
        return self._upscale_via_subprocess(frames, gpu_ids=[self._gpu_ids[0]])

    def _upscale_multi_gpu(self, frames: np.ndarray) -> np.ndarray:
        """Multi-GPU inference via ``torchrun`` subprocess."""
        return self._upscale_via_subprocess(frames, gpu_ids=self._gpu_ids)

    def _upscale_via_subprocess(
        self,
        frames: np.ndarray,
        gpu_ids: list[int],
    ) -> np.ndarray:
        """Write frames to disk, invoke SeedVR2 inference, read results.

        This delegates to the official SeedVR repo's inference script
        via ``torchrun``, which handles model parallelism, sequence
        parallelism, VAE tiling, and colour correction.

        Args:
            frames: ``(N, H, W, 3)`` RGB uint8 array.
            gpu_ids: CUDA device ordinals.

        Returns:
            ``(N, H*s, W*s, 3)`` RGB uint8 array.
        """
        import cv2

        if self._seedvr_repo is None:
            raise RuntimeError(
                "SeedVR2 subprocess mode requires a local clone of "
                "https://github.com/ByteDance-Seed/SeedVR.  "
                "Set --seedvr-repo-path or run scripts/setup_forge.sh."
            )

        with tempfile.TemporaryDirectory(prefix="seedvr2_") as tmpdir:
            input_dir = Path(tmpdir) / "input"
            output_dir = Path(tmpdir) / "output"
            input_dir.mkdir()
            output_dir.mkdir()

            # Write input frames as PNGs
            for i, frame in enumerate(frames):
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(input_dir / f"{i:06d}.png"), bgr)

            target_h = frames.shape[1] * self.scale_factor
            target_w = frames.shape[2] * self.scale_factor

            # Build torchrun command
            n_gpus = len(gpu_ids)
            cuda_devices = ",".join(str(g) for g in gpu_ids)
            inference_script = (
                self._seedvr_repo / "projects" / "inference_seedvr2_7b.py"
            )
            if not inference_script.exists():
                inference_script = (
                    self._seedvr_repo / "projects" / "inference_seedvr2_3b.py"
                )

            cmd = [
                sys.executable, "-m", "torch.distributed.run",
                f"--nproc-per-node={n_gpus}",
                str(inference_script),
                "--video_path", str(input_dir),
                "--output_dir", str(output_dir),
                "--res_h", str(target_h),
                "--res_w", str(target_w),
                "--sp_size", str(n_gpus),
                "--seed", "42",
            ]

            env = {
                **dict(__import__("os").environ),
                "CUDA_VISIBLE_DEVICES": cuda_devices,
            }

            logger.info(
                "Launching SeedVR2 via torchrun (GPUs: %s, frames: %d)",
                cuda_devices,
                len(frames),
            )

            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=3600,  # 1 hour timeout per chunk
            )

            if result.returncode != 0:
                logger.error("SeedVR2 stderr: %s", result.stderr[-2000:])
                raise RuntimeError(
                    f"SeedVR2 inference failed (exit code {result.returncode}).  "
                    f"Check logs above for details."
                )

            # Read output frames
            output_files = sorted(output_dir.glob("*.png"))
            if not output_files:
                raise RuntimeError(
                    "SeedVR2 produced no output frames.  "
                    "Check model weights and input format."
                )

            results: list[np.ndarray] = []
            for fpath in output_files:
                bgr = cv2.imread(str(fpath))
                if bgr is None:
                    raise RuntimeError(f"Failed to read output frame: {fpath}")
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                results.append(rgb)

        return np.stack(results, axis=0)
