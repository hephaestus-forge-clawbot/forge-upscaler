"""Frame preprocessing — denoising, deblocking, artifact removal.

These lightweight transforms run *before* the upscaler to clean up
compression artefacts that would otherwise be amplified by the SR
model.  Diffusion backends (SeedVR2, FlashVSR) handle degradation
natively so preprocessing is mainly valuable for GAN-based models
like Real-ESRGAN.

All functions operate on ``(N, H, W, 3)`` uint8 RGB arrays and
return the same shape.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Bilateral denoise (OpenCV, fast, per-frame)
# ---------------------------------------------------------------------------


def denoise_bilateral(
    frames: np.ndarray,
    d: int = 9,
    sigma_color: float = 75.0,
    sigma_space: float = 75.0,
) -> np.ndarray:
    """Apply bilateral filtering for edge-preserving denoising.

    Args:
        frames: ``(N, H, W, 3)`` uint8 RGB.
        d: Diameter of each pixel neighbourhood.
        sigma_color: Filter sigma in the colour space.
        sigma_space: Filter sigma in the coordinate space.

    Returns:
        Denoised frames, same shape and dtype.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless is required for denoising."
        ) from exc

    result = np.empty_like(frames)
    for i in range(frames.shape[0]):
        result[i] = cv2.bilateralFilter(
            frames[i], d, sigma_color, sigma_space
        )

    logger.debug("Bilateral denoise applied to %d frames", frames.shape[0])
    return result


# ---------------------------------------------------------------------------
# Non-local means denoise (OpenCV, higher quality, slower)
# ---------------------------------------------------------------------------


def denoise_nlmeans(
    frames: np.ndarray,
    h: float = 10.0,
    template_window: int = 7,
    search_window: int = 21,
) -> np.ndarray:
    """Apply non-local means denoising (per-frame).

    This produces higher quality than bilateral but is significantly
    slower.  Best for small batches or when maximum quality matters.

    Args:
        frames: ``(N, H, W, 3)`` uint8 RGB.
        h: Filter strength (higher = more denoising).
        template_window: Size of the template patch (must be odd).
        search_window: Size of the area to search (must be odd).

    Returns:
        Denoised frames, same shape and dtype.
    """
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "opencv-python-headless is required for denoising."
        ) from exc

    result = np.empty_like(frames)
    for i in range(frames.shape[0]):
        result[i] = cv2.fastNlMeansDenoisingColored(
            frames[i],
            None,
            h,
            h,
            template_window,
            search_window,
        )

    logger.debug("NLMeans denoise applied to %d frames", frames.shape[0])
    return result


# ---------------------------------------------------------------------------
# FFmpeg-based denoising (hqdn3d — fastest, no Python deps)
# ---------------------------------------------------------------------------


def denoise_hqdn3d(
    frames: np.ndarray,
    luma_spatial: float = 4.0,
    chroma_spatial: float = 3.0,
    luma_temporal: float = 6.0,
    chroma_temporal: float = 4.5,
) -> np.ndarray:
    """Apply FFmpeg's ``hqdn3d`` filter via a round-trip through rawvideo.

    This is the fastest option and leverages temporal information
    across frames.  The cost is a subprocess + pipe overhead.

    Args:
        frames: ``(N, H, W, 3)`` uint8 RGB.
        luma_spatial: Luma spatial denoising strength.
        chroma_spatial: Chroma spatial denoising strength.
        luma_temporal: Luma temporal denoising strength.
        chroma_temporal: Chroma temporal denoising strength.

    Returns:
        Denoised frames, same shape and dtype.
    """
    if shutil.which("ffmpeg") is None:
        raise EnvironmentError("ffmpeg not found on PATH")

    n, h, w, c = frames.shape
    assert c == 3, "Expected RGB frames"

    filter_str = (
        f"hqdn3d={luma_spatial}:{chroma_spatial}:"
        f"{luma_temporal}:{chroma_temporal}"
    )

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", "30",
        "-i", "pipe:0",
        "-vf", filter_str,
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    try:
        stdout, stderr = proc.communicate(
            input=frames.tobytes(), timeout=300
        )
    except subprocess.TimeoutExpired:
        proc.kill()
        raise RuntimeError("hqdn3d denoising timed out")

    if proc.returncode != 0:
        raise RuntimeError(
            f"hqdn3d failed: {stderr.decode()[:300]}"
        )

    frame_bytes = h * w * c
    n_out = len(stdout) // frame_bytes
    result = np.frombuffer(stdout[: n_out * frame_bytes], dtype=np.uint8)
    result = result.reshape(n_out, h, w, c)

    logger.debug("hqdn3d denoise applied to %d frames", n_out)
    return result


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

_DENOISE_METHODS = {
    "bilateral": denoise_bilateral,
    "nlmeans": denoise_nlmeans,
    "hqdn3d": denoise_hqdn3d,
}


def preprocess_frames(
    frames: np.ndarray,
    method: str = "bilateral",
    **kwargs: object,
) -> np.ndarray:
    """Run a named preprocessing method on frames.

    Args:
        frames: ``(N, H, W, 3)`` uint8 RGB.
        method: One of ``"bilateral"``, ``"nlmeans"``, ``"hqdn3d"``.
        **kwargs: Forwarded to the chosen method.

    Returns:
        Preprocessed frames.

    Raises:
        ValueError: If *method* is not recognised.
    """
    func = _DENOISE_METHODS.get(method)
    if func is None:
        valid = ", ".join(sorted(_DENOISE_METHODS))
        raise ValueError(
            f"Unknown denoise method '{method}'.  Choose from: {valid}"
        )
    return func(frames, **kwargs)
