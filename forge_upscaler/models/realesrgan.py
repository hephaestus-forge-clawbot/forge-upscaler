"""Real-ESRGAN backend — fast, battle-tested GAN upscaler.

This is the *fallback* backend: lowest VRAM, highest FPS, most reliable.
Uses the ``realesrgan`` package from Xintao for inference.  Supports
tiling for large inputs and runs comfortably on a single 8 GB GPU.

Weight variants handled:
    * ``RealESRGAN_x4plus.pth``          — photographic / real-world
    * ``realesr-general-x4v3.pth``       — newest general-purpose model
    * ``RealESRGAN_x4plus_anime_6B.pth`` — anime / cartoon content

References:
    https://github.com/xinntao/Real-ESRGAN
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from forge_upscaler.models.base import BaseUpscaler

logger = logging.getLogger(__name__)

# Model filename → architecture config mapping
_MODEL_CONFIGS: dict[str, dict[str, object]] = {
    "RealESRGAN_x4plus.pth": {
        "num_block": 23,
        "num_grow_ch": 32,
        "netscale": 4,
    },
    "realesr-general-x4v3.pth": {
        "num_block": 23,
        "num_grow_ch": 32,
        "netscale": 4,
    },
    "RealESRGAN_x4plus_anime_6B.pth": {
        "num_block": 6,
        "num_grow_ch": 32,
        "netscale": 4,
    },
}

# Default tile parameters
_DEFAULT_TILE_SIZE: int = 512
_DEFAULT_TILE_PAD: int = 10
_DEFAULT_PRE_PAD: int = 0


class RealESRGANUpscaler(BaseUpscaler):
    """Real-ESRGAN wrapper implementing :class:`BaseUpscaler`.

    Args:
        model_path: Path to ``.pth`` weight file.
        device: Target CUDA device.
        scale_factor: Desired output scale (2 or 4). If the model is
            natively 4× and ``scale_factor=2``, output will be
            downscaled after SR to match the requested size.
        tile_size: Tile dimension (px) for memory-bounded processing.
            0 means *auto* (falls back to ``_DEFAULT_TILE_SIZE``).
        half_precision: Use FP16 inference (recommended on modern GPUs).
    """

    def __init__(
        self,
        model_path: Path,
        device: torch.device,
        scale_factor: int = 4,
        tile_size: int = 0,
        *,
        half_precision: bool = True,
        **kwargs: object,
    ) -> None:
        self._model_path = Path(model_path)
        self._device = device
        self.scale_factor = scale_factor
        self._tile_size = tile_size if tile_size > 0 else _DEFAULT_TILE_SIZE
        self._half = half_precision
        self._upsampler: Optional[object] = None  # lazy-loaded

    # -- BaseUpscaler interface -----------------------------------------------

    @property
    def name(self) -> str:
        return f"Real-ESRGAN ({self._model_path.stem})"

    def load(self) -> None:
        """Initialise RRDBNet architecture and the RealESRGAN upsampler."""
        if self._upsampler is not None:
            return  # idempotent

        try:
            # Compatibility fix: basicsr < 1.5 references a submodule
            # that was removed in torchvision ≥ 0.18.  Redirect it so
            # the import chain doesn't break.
            import sys
            if "torchvision.transforms.functional_tensor" not in sys.modules:
                try:
                    import torchvision.transforms.functional as _tvf
                    sys.modules["torchvision.transforms.functional_tensor"] = _tvf
                except ImportError:
                    pass  # torchvision not installed — let basicsr error below

            from basicsr.archs.rrdbnet_arch import RRDBNet
            from realesrgan import RealESRGANer
        except ImportError as exc:
            raise ImportError(
                "Real-ESRGAN dependencies not installed. "
                "Run: pip install 'forge-upscaler[realesrgan]'"
            ) from exc

        cfg = _MODEL_CONFIGS.get(
            self._model_path.name,
            _MODEL_CONFIGS["RealESRGAN_x4plus.pth"],
        )

        model = RRDBNet(
            num_in_ch=3,
            num_out_ch=3,
            num_feat=64,
            num_block=cfg["num_block"],
            num_grow_ch=cfg["num_grow_ch"],
            scale=cfg["netscale"],
        )

        gpu_id: Optional[int] = (
            self._device.index if self._device.type == "cuda" else None
        )

        self._upsampler = RealESRGANer(
            scale=cfg["netscale"],
            model_path=str(self._model_path),
            model=model,
            tile=self._tile_size,
            tile_pad=_DEFAULT_TILE_PAD,
            pre_pad=_DEFAULT_PRE_PAD,
            half=self._half,
            gpu_id=gpu_id,
        )

        logger.info(
            "Loaded %s on %s (tile=%d, fp16=%s)",
            self.name,
            self._device,
            self._tile_size,
            self._half,
        )

    def upscale_frames(self, frames: np.ndarray) -> np.ndarray:
        """Upscale frames one-by-one through RealESRGANer.

        Args:
            frames: ``(N, H, W, 3)`` RGB uint8 array.

        Returns:
            ``(N, H*s, W*s, 3)`` RGB uint8 array where *s* is the
            effective scale factor.
        """
        if self._upsampler is None:
            raise RuntimeError("Model not loaded — call .load() first.")

        import cv2

        results: list[np.ndarray] = []
        native_scale: int = 4  # Real-ESRGAN models are natively 4×

        for frame_rgb in frames:
            # RealESRGANer expects BGR input
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            output_bgr, _ = self._upsampler.enhance(
                frame_bgr, outscale=native_scale
            )
            output_rgb = cv2.cvtColor(output_bgr, cv2.COLOR_BGR2RGB)

            # If user requested 2× but model is 4×, downscale
            if self.scale_factor < native_scale:
                target_h = frame_rgb.shape[0] * self.scale_factor
                target_w = frame_rgb.shape[1] * self.scale_factor
                output_rgb = cv2.resize(
                    output_rgb,
                    (target_w, target_h),
                    interpolation=cv2.INTER_LANCZOS4,
                )

            results.append(output_rgb)

        return np.stack(results, axis=0)

    def unload(self) -> None:
        """Release model from GPU memory."""
        if self._upsampler is not None:
            del self._upsampler
            self._upsampler = None
            torch.cuda.empty_cache()
            logger.info("Unloaded %s", self.name)

    # -- optional overrides ---------------------------------------------------

    def estimate_vram_mb(self, height: int, width: int) -> float:
        """Rough VRAM estimate for Real-ESRGAN (tile mode keeps it bounded)."""
        # With tiling the VRAM is bounded by tile_size, not input size
        tile_pixels = self._tile_size * self._tile_size
        # ~4 bytes per pixel × channels × model overhead ≈ 50 MiB per tile
        base_mb = (tile_pixels * 3 * 4) / (1024 * 1024)
        model_mb = 300.0 if self._half else 600.0  # ~16.7M params
        return base_mb * 2 + model_mb  # input + output tiles + weights
