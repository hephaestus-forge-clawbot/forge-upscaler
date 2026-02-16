"""Configuration management for Forge Upscaler.

Centralises all constants, enums, dataclasses and default values used
throughout the project.  Nothing here touches the filesystem or GPU —
pure data definitions only.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------

DEFAULT_MODEL_DIR: Path = Path.home() / ".cache" / "forge-upscaler" / "models"
DEFAULT_TEMP_DIR: Path = Path("/tmp") / "forge-upscaler"


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class ModelBackend(str, enum.Enum):
    """Supported upscaling model backends."""

    SEEDVR2 = "seedvr2"
    FLASHVSR = "flashvsr"
    REALESRGAN = "realesrgan"


class ScaleFactor(int, enum.Enum):
    """Supported integer scale factors."""

    X2 = 2
    X4 = 4


class OutputCodec(str, enum.Enum):
    """Supported output video codecs."""

    H264 = "libx264"
    H265 = "libx265"
    AV1 = "libsvtav1"


class OutputContainer(str, enum.Enum):
    """Supported output container formats."""

    MP4 = "mp4"
    MKV = "mkv"
    WEBM = "webm"


class PixelFormat(str, enum.Enum):
    """FFmpeg pixel formats for output encoding."""

    YUV420P = "yuv420p"
    YUV420P10LE = "yuv420p10le"
    YUV444P10LE = "yuv444p10le"


# ---------------------------------------------------------------------------
# Encoding presets
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EncodingPreset:
    """Immutable encoding configuration."""

    name: str
    codec: OutputCodec
    crf: int
    preset: str
    pixel_format: PixelFormat
    audio_codec: str = "copy"

    def as_ffmpeg_args(self) -> list[str]:
        """Return the ffmpeg flags that implement this preset."""
        args = [
            "-c:v", self.codec.value,
            "-preset", self.preset,
            "-crf", str(self.crf),
            "-pix_fmt", self.pixel_format.value,
        ]
        if self.audio_codec == "copy":
            args += ["-c:a", "copy"]
        else:
            args += ["-c:a", self.audio_codec]
        return args


ENCODING_PRESETS: dict[str, EncodingPreset] = {
    "high": EncodingPreset(
        name="high",
        codec=OutputCodec.H265,
        crf=18,
        preset="slow",
        pixel_format=PixelFormat.YUV420P10LE,
    ),
    "balanced": EncodingPreset(
        name="balanced",
        codec=OutputCodec.H265,
        crf=22,
        preset="medium",
        pixel_format=PixelFormat.YUV420P,
    ),
    "fast": EncodingPreset(
        name="fast",
        codec=OutputCodec.H264,
        crf=23,
        preset="fast",
        pixel_format=PixelFormat.YUV420P,
    ),
    "archive": EncodingPreset(
        name="archive",
        codec=OutputCodec.H265,
        crf=15,
        preset="veryslow",
        pixel_format=PixelFormat.YUV444P10LE,
    ),
}


# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelInfo:
    """Metadata about a downloadable model."""

    backend: ModelBackend
    name: str
    description: str
    huggingface_repo: str
    filename: str
    vram_gb: float
    supports_multi_gpu: bool = False
    default_scale: ScaleFactor = ScaleFactor.X4

    @property
    def local_path(self) -> Path:
        """Expected local weight-file location inside *DEFAULT_MODEL_DIR*."""
        return DEFAULT_MODEL_DIR / self.backend.value / self.filename


MODEL_REGISTRY: dict[str, ModelInfo] = {
    "seedvr2-7b": ModelInfo(
        backend=ModelBackend.SEEDVR2,
        name="SeedVR2-7B",
        description="Gold standard — 7B parameter one-step diffusion model (ICLR 2026)",
        huggingface_repo="ByteDance-Seed/SeedVR2-7B",
        filename="seedvr2_ema_7b_fp16.safetensors",
        vram_gb=24.0,
        supports_multi_gpu=True,
    ),
    "seedvr2-3b": ModelInfo(
        backend=ModelBackend.SEEDVR2,
        name="SeedVR2-3B",
        description="Lighter 3B variant — good for single-GPU inference",
        huggingface_repo="ByteDance-Seed/SeedVR2-3B",
        filename="seedvr2_ema_3b_fp16.safetensors",
        vram_gb=12.0,
        supports_multi_gpu=True,
    ),
    "flashvsr-v1.1": ModelInfo(
        backend=ModelBackend.FLASHVSR,
        name="FlashVSR v1.1",
        description="Real-time diffusion VSR — ~17 FPS streaming inference",
        huggingface_repo="JunhaoZhuang/FlashVSR-v1.1",
        filename="flashvsr_v1.1.safetensors",
        vram_gb=24.0,
        supports_multi_gpu=False,
    ),
    "realesrgan-x4plus": ModelInfo(
        backend=ModelBackend.REALESRGAN,
        name="Real-ESRGAN x4plus",
        description="Battle-tested GAN upscaler — fast & reliable",
        huggingface_repo="xinntao/Real-ESRGAN",
        filename="RealESRGAN_x4plus.pth",
        vram_gb=4.0,
        supports_multi_gpu=False,
    ),
    "realesrgan-general-v3": ModelInfo(
        backend=ModelBackend.REALESRGAN,
        name="Real-ESRGAN General v3",
        description="Newest general-purpose Real-ESRGAN model",
        huggingface_repo="xinntao/Real-ESRGAN",
        filename="realesr-general-x4v3.pth",
        vram_gb=4.0,
        supports_multi_gpu=False,
    ),
}


# ---------------------------------------------------------------------------
# Runtime configuration
# ---------------------------------------------------------------------------


@dataclass
class UpscaleConfig:
    """Full runtime configuration for a single upscale job.

    Attributes:
        input_path: Source video file.
        output_path: Destination for upscaled video.
        model_key: Key into *MODEL_REGISTRY*.
        scale: Integer scale factor (2 or 4).
        gpu_ids: CUDA device ordinals to use (e.g. ``[0, 1, 2]``).
        denoise: Whether to pre-denoise frames before upscaling.
        encoding_preset: Name of preset in *ENCODING_PRESETS*.
        crf_override: If set, overrides the preset CRF value.
        output_format: Container format for the output.
        chunk_frames: Number of frames per processing chunk.
        overlap_frames: Overlap between chunks for temporal blending.
        tile_size: Tile dimension for VRAM-constrained tiling (0 = disabled).
        temp_dir: Scratch directory for intermediate artefacts.
        model_dir: Root directory for downloaded model weights.
        resume: If ``True``, skip already-completed chunks on restart.
        preview_seconds: If >0, process only the first *n* seconds.
    """

    input_path: Path = Path("input.mp4")
    output_path: Optional[Path] = None
    model_key: str = "seedvr2-7b"
    scale: ScaleFactor = ScaleFactor.X2
    gpu_ids: list[int] = field(default_factory=lambda: [0])
    denoise: bool = False
    encoding_preset: str = "high"
    crf_override: Optional[int] = None
    output_format: OutputContainer = OutputContainer.MP4
    chunk_frames: int = 300
    overlap_frames: int = 8
    tile_size: int = 0
    temp_dir: Path = DEFAULT_TEMP_DIR
    model_dir: Path = DEFAULT_MODEL_DIR
    resume: bool = False
    preview_seconds: float = 0.0

    # -- derived helpers --

    @property
    def model_info(self) -> ModelInfo:
        """Look up the full *ModelInfo* for the selected model key."""
        return MODEL_REGISTRY[self.model_key]

    @property
    def encoding(self) -> EncodingPreset:
        """Resolve the final *EncodingPreset*, honouring CRF overrides."""
        preset = ENCODING_PRESETS[self.encoding_preset]
        if self.crf_override is not None:
            return EncodingPreset(
                name=preset.name,
                codec=preset.codec,
                crf=self.crf_override,
                preset=preset.preset,
                pixel_format=preset.pixel_format,
                audio_codec=preset.audio_codec,
            )
        return preset

    def resolved_output_path(self) -> Path:
        """Derive output path from input if not explicitly set."""
        if self.output_path is not None:
            return self.output_path
        stem = self.input_path.stem
        suffix = f".{self.output_format.value}"
        return self.input_path.with_name(f"{stem}_upscaled{suffix}")
