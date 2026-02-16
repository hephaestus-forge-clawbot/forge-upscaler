"""FlashVSR backend — real-time diffusion-based video super-resolution.

FlashVSR v1.1 (OpenImagingLab, 2025) achieves ~17 FPS on a single A100
with one-step streaming inference.  It offers the best speed-vs-quality
trade-off among diffusion VSR models.

Three key innovations:
    1. Three-stage distillation for one-step streaming SR.
    2. Locality-constrained sparse attention.
    3. Tiny Conditional (TC) decoder for 7× faster reconstruction.

Weight variants:
    * ``flashvsr_v1.1`` — full model (recommended, ~39 GB VRAM at 4×)
    * ``flashvsr_v1.1_tiny`` — tiny variant (~8 GB with tiling)
    * ``flashvsr_v1.1_tiny_long`` — tiny variant optimised for long video

References:
    * https://github.com/OpenImagingLab/FlashVSR
    * https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1
    * arXiv:2510.12747
"""

from __future__ import annotations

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

# FlashVSR inference script paths (relative to repo root)
_INFER_FULL: str = "examples/WanVSR/infer_flashvsr_v1.1_full.py"
_INFER_TINY: str = "examples/WanVSR/infer_flashvsr_v1.1_tiny.py"
_INFER_TINY_LONG: str = "examples/WanVSR/infer_flashvsr_v1.1_tiny_long_video.py"


class FlashVSRUpscaler(BaseUpscaler):
    """FlashVSR v1.1 wrapper implementing :class:`BaseUpscaler`.

    Like the SeedVR2 backend, FlashVSR is invoked via the official
    repo's inference scripts to ensure correctness.  The caller must
    have cloned the FlashVSR repository and downloaded weights.

    Args:
        model_path: Path to the FlashVSR weight directory (containing
            the HuggingFace-downloaded ``FlashVSR-v1.1/`` folder).
        device: Primary CUDA device.
        scale_factor: Target upscale ratio (2 or 4).
        tile_size: Not used directly — FlashVSR handles tiling
            internally via ``frame_length`` and ``chunk_size``.
        flashvsr_repo_path: Path to a local clone of FlashVSR.
        variant: One of ``"full"``, ``"tiny"``, ``"tiny_long"``.
        frame_length: Frames per streaming window (default 12).
        chunk_size: Chunk size for memory management (default 2).
    """

    def __init__(
        self,
        model_path: Path,
        device: torch.device,
        scale_factor: int = 4,
        tile_size: int = 0,
        *,
        flashvsr_repo_path: Optional[Path] = None,
        variant: str = "full",
        frame_length: int = 12,
        chunk_size: int = 2,
        **kwargs: object,
    ) -> None:
        self._model_dir = Path(model_path)
        self._device = device
        self.scale_factor = scale_factor
        self._tile_size = tile_size
        self._repo_path = flashvsr_repo_path
        self._variant = variant
        self._frame_length = frame_length
        self._chunk_size = chunk_size

    # -- BaseUpscaler interface -----------------------------------------------

    @property
    def name(self) -> str:
        return f"FlashVSR v1.1 ({self._variant})"

    @property
    def supports_video_batch(self) -> bool:
        """FlashVSR uses streaming frame-to-frame conditioning."""
        return True

    def load(self) -> None:
        """Validate that the repo and weights exist.

        Actual model loading happens inside the subprocess.
        """
        if self._repo_path is None:
            raise RuntimeError(
                "FlashVSR requires a local clone of "
                "https://github.com/OpenImagingLab/FlashVSR.  "
                "Set --flashvsr-repo-path or run scripts/setup_forge.sh."
            )

        script_path = self._get_inference_script()
        if not script_path.exists():
            raise FileNotFoundError(
                f"FlashVSR inference script not found at {script_path}.  "
                "Ensure the FlashVSR repo is correctly cloned."
            )

        logger.info(
            "FlashVSR %s ready (variant=%s, frame_length=%d, chunk=%d)",
            self.name,
            self._variant,
            self._frame_length,
            self._chunk_size,
        )

    def upscale_frames(self, frames: np.ndarray) -> np.ndarray:
        """Upscale frames via FlashVSR subprocess.

        Args:
            frames: ``(N, H, W, 3)`` RGB uint8 array.

        Returns:
            ``(N, H*s, W*s, 3)`` RGB uint8 array.
        """
        import cv2

        if self._repo_path is None:
            raise RuntimeError("FlashVSR not loaded — call .load() first.")

        with tempfile.TemporaryDirectory(prefix="flashvsr_") as tmpdir:
            input_dir = Path(tmpdir) / "input"
            output_dir = Path(tmpdir) / "output"
            input_dir.mkdir()
            output_dir.mkdir()

            # Write input frames
            for i, frame in enumerate(frames):
                bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(input_dir / f"{i:06d}.png"), bgr)

            script = self._get_inference_script()
            gpu_id = self._device.index if self._device.type == "cuda" else 0

            cmd = [
                sys.executable,
                str(script),
                "--input_dir", str(input_dir),
                "--output_dir", str(output_dir),
            ]

            env = {
                **dict(__import__("os").environ),
                "CUDA_VISIBLE_DEVICES": str(gpu_id),
            }

            logger.info(
                "Launching FlashVSR (variant=%s, GPU=%d, frames=%d)",
                self._variant,
                gpu_id,
                len(frames),
            )

            result = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                cwd=str(self._repo_path),
                timeout=3600,
            )

            if result.returncode != 0:
                logger.error("FlashVSR stderr: %s", result.stderr[-2000:])
                raise RuntimeError(
                    f"FlashVSR inference failed (exit code "
                    f"{result.returncode})."
                )

            # Read output frames
            output_files = sorted(output_dir.glob("*.png"))
            if not output_files:
                raise RuntimeError("FlashVSR produced no output frames.")

            results: list[np.ndarray] = []
            for fpath in output_files:
                bgr = cv2.imread(str(fpath))
                if bgr is None:
                    raise RuntimeError(
                        f"Failed to read FlashVSR output: {fpath}"
                    )
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                results.append(rgb)

        return np.stack(results, axis=0)

    def unload(self) -> None:
        """No persistent state to release (subprocess-based)."""
        logger.info("FlashVSR unloaded (subprocess-based, nothing to free)")

    def estimate_vram_mb(self, height: int, width: int) -> float:
        """Rough VRAM estimate for FlashVSR."""
        if self._variant == "tiny":
            return 8_000.0
        # Full model ≈ 39 GB at 768×1408, scales roughly linearly
        reference_pixels = 768 * 1408
        actual_pixels = height * width
        ratio = actual_pixels / reference_pixels
        return 39_000.0 * ratio

    # -- private helpers ------------------------------------------------------

    def _get_inference_script(self) -> Path:
        """Return the path to the appropriate inference script."""
        assert self._repo_path is not None
        script_map = {
            "full": _INFER_FULL,
            "tiny": _INFER_TINY,
            "tiny_long": _INFER_TINY_LONG,
        }
        relative = script_map.get(self._variant, _INFER_FULL)
        return self._repo_path / relative
