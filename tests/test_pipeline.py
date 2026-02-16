"""Tests for the Forge Upscaler pipeline.

These tests verify core functionality without requiring GPU or model
weights.  They use synthetic data and mock the heavy backends.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

def _has_cv2() -> bool:
    """Check if OpenCV is available."""
    try:
        import cv2  # noqa: F401
        return True
    except ImportError:
        return False


from forge_upscaler.config import (
    ENCODING_PRESETS,
    MODEL_REGISTRY,
    EncodingPreset,
    ModelBackend,
    OutputCodec,
    PixelFormat,
    ScaleFactor,
    UpscaleConfig,
)


# ---------------------------------------------------------------------------
# Config tests
# ---------------------------------------------------------------------------


class TestUpscaleConfig:
    """Tests for the UpscaleConfig dataclass."""

    def test_default_model_key(self) -> None:
        cfg = UpscaleConfig()
        assert cfg.model_key == "seedvr2-7b"
        assert cfg.model_info.backend == ModelBackend.SEEDVR2

    def test_resolved_output_path_default(self) -> None:
        cfg = UpscaleConfig(input_path=Path("/tmp/video.mp4"))
        assert cfg.resolved_output_path() == Path("/tmp/video_upscaled.mp4")

    def test_resolved_output_path_explicit(self) -> None:
        cfg = UpscaleConfig(
            input_path=Path("/tmp/video.mp4"),
            output_path=Path("/out/result.mkv"),
        )
        assert cfg.resolved_output_path() == Path("/out/result.mkv")

    def test_encoding_preset_with_crf_override(self) -> None:
        cfg = UpscaleConfig(encoding_preset="high", crf_override=15)
        encoding = cfg.encoding
        assert encoding.crf == 15
        assert encoding.codec == OutputCodec.H265

    def test_encoding_preset_no_override(self) -> None:
        cfg = UpscaleConfig(encoding_preset="fast")
        encoding = cfg.encoding
        assert encoding.crf == ENCODING_PRESETS["fast"].crf

    def test_all_models_in_registry(self) -> None:
        assert len(MODEL_REGISTRY) >= 4
        for key, info in MODEL_REGISTRY.items():
            assert info.name
            assert info.huggingface_repo
            assert info.vram_gb > 0


class TestEncodingPreset:
    """Tests for EncodingPreset."""

    def test_as_ffmpeg_args_contains_codec(self) -> None:
        preset = ENCODING_PRESETS["high"]
        args = preset.as_ffmpeg_args()
        assert "-c:v" in args
        assert "libx265" in args

    def test_as_ffmpeg_args_contains_crf(self) -> None:
        preset = ENCODING_PRESETS["balanced"]
        args = preset.as_ffmpeg_args()
        idx = args.index("-crf")
        assert args[idx + 1] == str(preset.crf)

    def test_all_presets_have_required_fields(self) -> None:
        for name, preset in ENCODING_PRESETS.items():
            assert preset.name == name
            assert isinstance(preset.codec, OutputCodec)
            assert isinstance(preset.pixel_format, PixelFormat)
            assert 0 <= preset.crf <= 63


# ---------------------------------------------------------------------------
# Chunking tests
# ---------------------------------------------------------------------------


class TestChunkPlan:
    """Tests for the chunk planning logic."""

    def test_single_chunk_for_short_video(self) -> None:
        from forge_upscaler.pipeline.chunking import ChunkPlan, ChunkSpec
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/short.mp4"),
            width=854,
            height=480,
            fps=30.0,
            total_frames=100,
            duration_seconds=3.33,
            codec="h264",
            has_audio=True,
            pixel_format="yuv420p",
        )

        plan = ChunkPlan.from_video(info, chunk_frames=300, overlap=8)
        assert len(plan.chunks) == 1
        assert plan.chunks[0].start_frame == 0
        assert plan.chunks[0].end_frame == 100
        assert plan.chunks[0].overlap_before == 0
        assert plan.chunks[0].overlap_after == 0

    def test_multiple_chunks_for_long_video(self) -> None:
        from forge_upscaler.pipeline.chunking import ChunkPlan
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/long.mp4"),
            width=854,
            height=480,
            fps=30.0,
            total_frames=1000,
            duration_seconds=33.33,
            codec="h264",
            has_audio=True,
            pixel_format="yuv420p",
        )

        plan = ChunkPlan.from_video(info, chunk_frames=300, overlap=8)
        assert len(plan.chunks) == 4  # 300+300+300+100

        # First chunk: no overlap before
        assert plan.chunks[0].overlap_before == 0
        assert plan.chunks[0].overlap_after == 8

        # Middle chunks: overlap on both sides
        assert plan.chunks[1].overlap_before == 8
        assert plan.chunks[1].overlap_after == 8

        # Last chunk: no overlap after
        assert plan.chunks[-1].overlap_after == 0

    def test_preview_limits_frames(self) -> None:
        from forge_upscaler.pipeline.chunking import ChunkPlan
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/long.mp4"),
            width=854,
            height=480,
            fps=30.0,
            total_frames=10000,
            duration_seconds=333.33,
            codec="h264",
            has_audio=False,
            pixel_format="yuv420p",
        )

        plan = ChunkPlan.from_video(
            info, chunk_frames=300, overlap=8, preview_frames=150
        )
        assert plan.total_frames == 150
        assert len(plan.chunks) == 1


# ---------------------------------------------------------------------------
# Job state / checkpoint tests
# ---------------------------------------------------------------------------


class TestJobState:
    """Tests for checkpoint / resume."""

    def test_create_and_persist(self) -> None:
        from forge_upscaler.pipeline.chunking import ChunkPlan, JobState
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/v.mp4"),
            width=854, height=480, fps=30.0,
            total_frames=600, duration_seconds=20.0,
            codec="h264", has_audio=True, pixel_format="yuv420p",
        )

        plan = ChunkPlan.from_video(info, chunk_frames=300)

        with tempfile.TemporaryDirectory() as tmpdir:
            state = JobState.create(plan, Path(tmpdir))
            assert not state.is_done
            assert state.progress_fraction == 0.0

            state.mark_complete(0)
            assert state.is_complete(0)
            assert not state.is_complete(1)

            # Reload from disk
            loaded = JobState.load(Path(tmpdir))
            assert loaded.is_complete(0)
            assert loaded.total_chunks == state.total_chunks

    def test_resume_skips_completed(self) -> None:
        from forge_upscaler.pipeline.chunking import ChunkPlan, JobState
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/v.mp4"),
            width=854, height=480, fps=30.0,
            total_frames=900, duration_seconds=30.0,
            codec="h264", has_audio=False, pixel_format="yuv420p",
        )

        plan = ChunkPlan.from_video(info, chunk_frames=300)

        with tempfile.TemporaryDirectory() as tmpdir:
            state = JobState.create(plan, Path(tmpdir))
            state.mark_complete(0)
            state.mark_complete(1)

            # Simulate resume
            resumed = JobState.load(Path(tmpdir))
            remaining = [
                c for c in plan.chunks if not resumed.is_complete(c.index)
            ]
            assert len(remaining) == 1
            assert remaining[0].index == 2


# ---------------------------------------------------------------------------
# Overlap blending tests
# ---------------------------------------------------------------------------


class TestBlendOverlap:
    """Tests for temporal overlap blending."""

    def test_no_overlap_returns_full(self) -> None:
        from forge_upscaler.pipeline.chunking import ChunkSpec, blend_overlap

        frames = np.random.randint(0, 255, (10, 4, 4, 3), dtype=np.uint8)
        chunk = ChunkSpec(index=0, start_frame=0, end_frame=10)
        result = blend_overlap(frames, chunk, overlap=0)
        assert result.shape == (10, 4, 4, 3)

    def test_with_overlap_trims_correctly(self) -> None:
        from forge_upscaler.pipeline.chunking import ChunkSpec, blend_overlap

        # 18 frames: 4 overlap_before + 10 content + 4 overlap_after
        frames = np.random.randint(0, 255, (18, 4, 4, 3), dtype=np.uint8)
        chunk = ChunkSpec(
            index=1,
            start_frame=100,
            end_frame=110,
            overlap_before=4,
            overlap_after=4,
        )
        result = blend_overlap(frames, chunk, overlap=4)
        assert result.shape[0] == 10  # content frames only


# ---------------------------------------------------------------------------
# GPU utility tests (no GPU required)
# ---------------------------------------------------------------------------


class TestGPUUtils:
    """Tests for GPU utilities (mocked, no CUDA needed)."""

    def test_distribute_frames_round_robin(self) -> None:
        from forge_upscaler.utils.gpu import GPUInfo, distribute_frames

        gpus = [
            GPUInfo(index=0, name="RTX 4090", total_memory_mb=24576, compute_capability=(8, 9)),
            GPUInfo(index=1, name="RTX 4090", total_memory_mb=24576, compute_capability=(8, 9)),
        ]

        assignment = distribute_frames(10, gpus, weight_by_vram=False)
        assert len(assignment[0]) == 5  # frames 0,2,4,6,8
        assert len(assignment[1]) == 5  # frames 1,3,5,7,9

    def test_distribute_frames_weighted(self) -> None:
        from forge_upscaler.utils.gpu import GPUInfo, distribute_frames

        gpus = [
            GPUInfo(index=0, name="RTX 4090", total_memory_mb=24576, compute_capability=(8, 9)),
            GPUInfo(index=1, name="RTX 5090", total_memory_mb=32768, compute_capability=(10, 0)),
        ]

        assignment = distribute_frames(100, gpus, weight_by_vram=True)
        # RTX 4090 ≈ 43%, RTX 5090 ≈ 57%
        assert len(assignment[0]) < len(assignment[1])
        assert len(assignment[0]) + len(assignment[1]) == 100


# ---------------------------------------------------------------------------
# Preprocessing tests
# ---------------------------------------------------------------------------


class TestPreprocessing:
    """Tests for denoising / preprocessing."""

    @pytest.mark.skipif(
        not _has_cv2(), reason="opencv-python-headless not installed"
    )
    def test_bilateral_preserves_shape(self) -> None:
        from forge_upscaler.pipeline.preprocessing import denoise_bilateral

        frames = np.random.randint(0, 255, (3, 64, 64, 3), dtype=np.uint8)
        result = denoise_bilateral(frames)
        assert result.shape == frames.shape
        assert result.dtype == np.uint8

    @pytest.mark.skipif(
        not _has_cv2(), reason="opencv-python-headless not installed"
    )
    def test_preprocess_frames_dispatcher(self) -> None:
        from forge_upscaler.pipeline.preprocessing import preprocess_frames

        frames = np.random.randint(0, 255, (2, 32, 32, 3), dtype=np.uint8)
        result = preprocess_frames(frames, method="bilateral")
        assert result.shape == frames.shape

    def test_unknown_method_raises(self) -> None:
        from forge_upscaler.pipeline.preprocessing import preprocess_frames

        frames = np.random.randint(0, 255, (1, 16, 16, 3), dtype=np.uint8)
        with pytest.raises(ValueError, match="Unknown denoise method"):
            preprocess_frames(frames, method="nonexistent")


# ---------------------------------------------------------------------------
# SeedVR2 batch size rounding tests
# ---------------------------------------------------------------------------


class TestSeedVR2Utils:
    """Tests for SeedVR2 utility functions."""

    def test_nearest_valid_batch_already_valid(self) -> None:
        from forge_upscaler.models.seedvr2 import _nearest_valid_batch

        assert _nearest_valid_batch(5) == 5    # 4*1+1
        assert _nearest_valid_batch(9) == 9    # 4*2+1
        assert _nearest_valid_batch(17) == 17  # 4*4+1

    def test_nearest_valid_batch_rounds_up(self) -> None:
        from forge_upscaler.models.seedvr2 import _nearest_valid_batch

        assert _nearest_valid_batch(6) == 9
        assert _nearest_valid_batch(10) == 13
        assert _nearest_valid_batch(2) == 5


# ---------------------------------------------------------------------------
# VideoInfo tests
# ---------------------------------------------------------------------------


class TestVideoInfo:
    """Tests for VideoInfo resolution labelling."""

    def test_resolution_label_standard(self) -> None:
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/v.mp4"),
            width=1920, height=1080, fps=30.0,
            total_frames=300, duration_seconds=10.0,
            codec="h264", has_audio=True, pixel_format="yuv420p",
        )
        assert info.resolution_label == "1080p"

    def test_resolution_label_480p(self) -> None:
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/v.mp4"),
            width=854, height=480, fps=30.0,
            total_frames=300, duration_seconds=10.0,
            codec="h264", has_audio=False, pixel_format="yuv420p",
        )
        assert info.resolution_label == "480p"

    def test_resolution_label_nonstandard(self) -> None:
        from forge_upscaler.pipeline.video import VideoInfo

        info = VideoInfo(
            path=Path("/tmp/v.mp4"),
            width=1000, height=600, fps=30.0,
            total_frames=100, duration_seconds=3.33,
            codec="h264", has_audio=False, pixel_format="yuv420p",
        )
        # 600 is not within 20px of any standard — falls back to "Xp"
        assert "p" in info.resolution_label
