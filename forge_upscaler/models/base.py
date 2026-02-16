"""Abstract base class for all upscaler model backends.

Every backend (SeedVR2, FlashVSR, Real-ESRGAN) must subclass
:class:`BaseUpscaler` and implement the abstract methods.  This
guarantees a uniform interface that the pipeline layer can depend on
without knowing which model is in use.
"""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Optional

import numpy as np
import torch


class BaseUpscaler(abc.ABC):
    """Contract that every upscaler backend must satisfy.

    Lifecycle:
        1. Instantiate with model path & device info.
        2. Call :meth:`load` once to initialise weights.
        3. Call :meth:`upscale_frames` N times (one per chunk).
        4. Call :meth:`unload` (or use the context-manager protocol)
           to free GPU memory.

    Subclasses MUST set ``self.scale_factor`` during ``__init__``.
    """

    # -- abstract interface ---------------------------------------------------

    @abc.abstractmethod
    def __init__(
        self,
        model_path: Path,
        device: torch.device,
        scale_factor: int = 4,
        tile_size: int = 0,
        **kwargs: object,
    ) -> None:
        """Initialise backend (store config, do NOT load weights yet).

        Args:
            model_path: Path to the model weight file or directory.
            device: Primary CUDA / CPU device.
            scale_factor: Target upscale ratio (2 or 4).
            tile_size: Tile dimension for VRAM-constrained tiling.
                Use 0 to disable tiling.
            **kwargs: Backend-specific options.
        """

    @abc.abstractmethod
    def load(self) -> None:
        """Load model weights onto the target device(s).

        Must be idempotent — calling twice should not crash.
        """

    @abc.abstractmethod
    def upscale_frames(self, frames: np.ndarray) -> np.ndarray:
        """Upscale a batch of video frames.

        Args:
            frames: Input frames as a NumPy array with shape
                ``(N, H, W, C)`` in RGB uint8 format.

        Returns:
            Upscaled frames as a NumPy array with shape
            ``(N, H*scale, W*scale, C)`` in RGB uint8 format.
        """

    @abc.abstractmethod
    def unload(self) -> None:
        """Release GPU memory and model state.

        Must be safe to call even if :meth:`load` was never called.
        """

    # -- optional overrides ---------------------------------------------------

    @property
    def name(self) -> str:
        """Human-readable backend name (for progress bars, logs)."""
        return self.__class__.__name__

    @property
    def supports_video_batch(self) -> bool:
        """Whether the backend natively supports multi-frame (temporal) input.

        If ``True``, the pipeline will pass full chunks at once.
        If ``False``, the pipeline will iterate frame-by-frame.
        """
        return False

    def estimate_vram_mb(self, height: int, width: int) -> float:
        """Return an approximate VRAM cost in MiB for the given resolution.

        Backends should override this to give more accurate estimates.
        The default returns ``-1`` (unknown).
        """
        return -1.0

    # -- context-manager protocol --------------------------------------------

    def __enter__(self) -> "BaseUpscaler":
        self.load()
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[object],
    ) -> None:
        self.unload()
