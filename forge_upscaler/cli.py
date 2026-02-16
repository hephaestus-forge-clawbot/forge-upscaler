"""Command-line interface for Forge Upscaler.

Provides the ``forge-upscale`` entry-point.  Built with Click so it
stays lightweight (no heavy imports at parse time).

Usage examples::

    # Gold-standard quality (SeedVR2-7B, default)
    forge-upscale input.mp4 -o output.mp4

    # Fast fallback (Real-ESRGAN)
    forge-upscale input.mp4 --model realesrgan

    # Balanced (FlashVSR)
    forge-upscale input.mp4 --model flashvsr

    # Multi-GPU with denoise preprocessing
    forge-upscale input.mp4 --gpu 0,1,2 --denoise

    # 4× upscale with archive encoding
    forge-upscale input.mp4 --scale 4 --quality archive
"""

from __future__ import annotations

import logging
import shutil
import sys
import time
from pathlib import Path
from typing import Optional

import click

from forge_upscaler import __version__
from forge_upscaler.config import (
    DEFAULT_MODEL_DIR,
    DEFAULT_TEMP_DIR,
    ENCODING_PRESETS,
    MODEL_REGISTRY,
    ModelBackend,
    OutputContainer,
    ScaleFactor,
    UpscaleConfig,
)

logger = logging.getLogger("forge_upscaler")


# ---------------------------------------------------------------------------
# Helpers (lazy-imported to keep CLI startup fast)
# ---------------------------------------------------------------------------


def _setup_logging(verbose: bool) -> None:
    """Configure root logger with Rich handler."""
    level = logging.DEBUG if verbose else logging.INFO
    try:
        from rich.logging import RichHandler

        handler = RichHandler(
            level=level,
            show_path=False,
            markup=True,
        )
    except ImportError:
        handler = logging.StreamHandler()  # type: ignore[assignment]
        handler.setLevel(level)

    logging.basicConfig(
        level=level,
        format="%(message)s",
        handlers=[handler],
        force=True,
    )


def _parse_gpu_ids(ctx: click.Context, param: click.Parameter, value: Optional[str]) -> Optional[list[int]]:
    """Click callback: parse ``"0,1,2"`` into ``[0, 1, 2]``."""
    if value is None:
        return None
    try:
        return [int(x.strip()) for x in value.split(",")]
    except ValueError:
        raise click.BadParameter(
            f"Expected comma-separated GPU indices (e.g. '0,1,2'), got '{value}'"
        )


def _resolve_model_key(model_shorthand: str) -> str:
    """Map user-friendly model names to registry keys.

    Allows short forms like ``seedvr2``, ``realesrgan``, ``flashvsr``
    in addition to exact keys like ``seedvr2-7b``.
    """
    # Exact match first
    if model_shorthand in MODEL_REGISTRY:
        return model_shorthand

    # Short-name mapping
    shortcuts: dict[str, str] = {
        "seedvr2": "seedvr2-7b",
        "seedvr2-7b": "seedvr2-7b",
        "seedvr2-3b": "seedvr2-3b",
        "flashvsr": "flashvsr-v1.1",
        "realesrgan": "realesrgan-x4plus",
        "esrgan": "realesrgan-x4plus",
        "realesrgan-v3": "realesrgan-general-v3",
    }

    resolved = shortcuts.get(model_shorthand.lower())
    if resolved is None:
        valid = ", ".join(sorted(set(list(MODEL_REGISTRY.keys()) + list(shortcuts.keys()))))
        raise click.BadParameter(
            f"Unknown model '{model_shorthand}'.  Available: {valid}"
        )
    return resolved


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------


def _create_upscaler(
    cfg: UpscaleConfig,
) -> "forge_upscaler.models.base.BaseUpscaler":
    """Instantiate the correct backend from config."""
    import torch

    from forge_upscaler.utils.gpu import select_devices

    model_info = cfg.model_info
    devices = select_devices(requested=cfg.gpu_ids)
    primary_device = devices[0].device

    if model_info.backend == ModelBackend.REALESRGAN:
        from forge_upscaler.models.realesrgan import RealESRGANUpscaler

        return RealESRGANUpscaler(
            model_path=model_info.local_path,
            device=primary_device,
            scale_factor=cfg.scale.value,
            tile_size=cfg.tile_size,
        )

    if model_info.backend == ModelBackend.SEEDVR2:
        from forge_upscaler.models.seedvr2 import SeedVR2Upscaler

        return SeedVR2Upscaler(
            model_path=model_info.local_path.parent,
            device=primary_device,
            scale_factor=cfg.scale.value,
            tile_size=cfg.tile_size,
            gpu_ids=cfg.gpu_ids,
        )

    if model_info.backend == ModelBackend.FLASHVSR:
        from forge_upscaler.models.flashvsr import FlashVSRUpscaler

        return FlashVSRUpscaler(
            model_path=model_info.local_path.parent,
            device=primary_device,
            scale_factor=cfg.scale.value,
            tile_size=cfg.tile_size,
        )

    raise ValueError(f"Unsupported backend: {model_info.backend}")


# ---------------------------------------------------------------------------
# Main pipeline orchestration
# ---------------------------------------------------------------------------


def _run_pipeline(cfg: UpscaleConfig) -> Path:
    """Execute the full upscale pipeline.

    Returns:
        Path to the final output video.
    """
    import numpy as np
    import torch

    from forge_upscaler.pipeline.chunking import (
        ChunkPlan,
        JobState,
        blend_overlap,
    )
    from forge_upscaler.pipeline.preprocessing import preprocess_frames
    from forge_upscaler.pipeline.video import (
        decode_frames,
        encode_video,
        extract_audio,
        mux_audio,
        probe_video,
    )
    from forge_upscaler.utils.gpu import select_devices, vram_snapshots
    from forge_upscaler.utils.progress import (
        UpscaleProgress,
        console,
        print_banner,
        print_complete,
        print_gpu_table,
        print_job_config,
        print_video_info,
    )

    # -- banner & info --------------------------------------------------------
    print_banner()

    info = probe_video(cfg.input_path)
    print_video_info(
        path=str(info.path),
        resolution=info.resolution_label,
        fps=info.fps,
        duration=info.duration_seconds,
        total_frames=info.total_frames,
        codec=info.codec,
        has_audio=info.has_audio,
    )

    devices = select_devices(requested=cfg.gpu_ids)
    print_job_config(
        model_name=cfg.model_info.name,
        scale=cfg.scale.value,
        gpu_names=[f"GPU {d.index}: {d.name}" for d in devices],
        chunk_frames=cfg.chunk_frames,
        encoding_preset=cfg.encoding_preset,
        denoise=cfg.denoise,
    )

    # -- show GPU stats -------------------------------------------------------
    if torch.cuda.is_available():
        snaps = vram_snapshots(cfg.gpu_ids)
        print_gpu_table(
            [
                {
                    "index": s.index,
                    "name": devices[i].name if i < len(devices) else "—",
                    "allocated_mb": s.allocated_mb,
                    "total_mb": s.total_mb,
                    "utilisation_pct": s.utilisation_pct,
                }
                for i, s in enumerate(snaps)
            ]
        )

    # -- plan chunks ----------------------------------------------------------
    preview_frames = (
        int(cfg.preview_seconds * info.fps) if cfg.preview_seconds > 0 else 0
    )
    plan = ChunkPlan.from_video(
        info,
        chunk_frames=cfg.chunk_frames,
        overlap=cfg.overlap_frames,
        preview_frames=preview_frames,
    )

    # -- prepare temp dir & state ---------------------------------------------
    temp_dir = cfg.temp_dir / cfg.input_path.stem
    state = JobState.create(plan, temp_dir)

    # -- extract audio --------------------------------------------------------
    audio_path = extract_audio(cfg.input_path, temp_dir)

    # -- load model -----------------------------------------------------------
    upscaler = _create_upscaler(cfg)

    output_path = cfg.resolved_output_path()
    start_time = time.monotonic()
    total_out_frames = 0

    with upscaler, UpscaleProgress(total_chunks=len(plan.chunks)) as progress:
        all_upscaled: list[np.ndarray] = []

        for chunk in plan.chunks:
            if cfg.resume and state.is_complete(chunk.index):
                logger.info("Skipping completed chunk %d", chunk.index)
                progress.advance()
                continue

            # Decode
            frames = decode_frames(
                cfg.input_path,
                start_frame=chunk.decode_start,
                count=chunk.decode_count,
                fps=info.fps,
            )

            # Pre-process
            if cfg.denoise:
                frames = preprocess_frames(frames, method="bilateral")

            # Upscale
            upscaled = upscaler.upscale_frames(frames)

            # Blend overlaps
            trimmed = blend_overlap(upscaled, chunk, plan.overlap)
            all_upscaled.append(trimmed)
            total_out_frames += trimmed.shape[0]

            # Checkpoint
            state.mark_complete(chunk.index)
            progress.advance()

            # Free memory
            del frames, upscaled, trimmed
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # -- encode ---------------------------------------------------------------
    console.print("\n[bold yellow]Encoding output video…[/]")
    combined = np.concatenate(all_upscaled, axis=0)
    del all_upscaled

    ffmpeg_args = cfg.encoding.as_ffmpeg_args()

    # Encode to a temp file first, then mux audio
    video_only_path = temp_dir / f"video_only.{cfg.output_format.value}"
    encode_video(
        combined,
        video_only_path,
        fps=info.fps,
        ffmpeg_args=ffmpeg_args,
    )

    if audio_path is not None:
        mux_audio(video_only_path, audio_path, output_path)
    else:
        shutil.move(str(video_only_path), str(output_path))

    elapsed = time.monotonic() - start_time
    print_complete(str(output_path), elapsed, total_out_frames)

    # Cleanup temp dir (keep state file for potential re-runs)
    return output_path


# ---------------------------------------------------------------------------
# Click CLI
# ---------------------------------------------------------------------------


@click.group(invoke_without_command=True)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """🔥 Forge Upscaler — AI video super-resolution for multi-GPU servers."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command(name="serve")
@click.option("--host", type=str, default="0.0.0.0", show_default=True, help="Bind address.")
@click.option("--port", type=int, default=8420, show_default=True, help="Bind port.")
@click.option("--workers", type=int, default=1, show_default=True, help="Uvicorn worker count.")
@click.option("--reload", is_flag=True, default=False, help="Enable auto-reload for development.")
def serve_command(host: str, port: int, workers: int, reload: bool) -> None:
    """Start the Forge Upscaler web server with UI."""
    import uvicorn

    from forge_upscaler.server.app import create_app

    _setup_logging(verbose=False)

    click.echo(f"🔥 Forge Upscaler server starting on http://{host}:{port}")
    click.echo(f"   Web UI: http://{host}:{port}/")
    click.echo(f"   API docs: http://{host}:{port}/api/docs")
    click.echo()

    if workers > 1:
        # Multi-worker mode: pass import string
        uvicorn.run(
            "forge_upscaler.server.app:create_app",
            factory=True,
            host=host,
            port=port,
            workers=workers,
            reload=reload,
            log_level="info",
        )
    else:
        # Single-worker: pass the app directly
        app = create_app()
        uvicorn.run(
            app,
            host=host,
            port=port,
            reload=reload,
            log_level="info",
        )


@cli.command(name="upscale")
@click.pass_context
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o", "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output video path.  Defaults to <input>_upscaled.<format>.",
)
@click.option(
    "--model", "-m",
    type=str,
    default="seedvr2",
    show_default=True,
    help="Model backend: seedvr2 (gold), flashvsr (balanced), realesrgan (fast).",
)
@click.option(
    "--scale", "-s",
    type=click.Choice(["2", "4"]),
    default="2",
    show_default=True,
    help="Upscale factor (2× for 480→1080, 4× for 480→4K).",
)
@click.option(
    "--gpu", "-g",
    type=str,
    default=None,
    callback=_parse_gpu_ids,
    help="Comma-separated GPU indices (e.g. '0,1,2').  Default: auto-detect.",
)
@click.option(
    "--denoise/--no-denoise",
    default=False,
    show_default=True,
    help="Pre-denoise frames before upscaling (helps GAN models).",
)
@click.option(
    "--quality", "-q",
    type=click.Choice(list(ENCODING_PRESETS.keys())),
    default="high",
    show_default=True,
    help="Encoding quality preset.",
)
@click.option(
    "--crf",
    type=int,
    default=None,
    help="Override CRF value from the quality preset.",
)
@click.option(
    "--format", "-f",
    "output_format",
    type=click.Choice([c.value for c in OutputContainer]),
    default="mp4",
    show_default=True,
    help="Output container format.",
)
@click.option(
    "--chunk-frames",
    type=int,
    default=300,
    show_default=True,
    help="Frames per processing chunk.",
)
@click.option(
    "--tile-size",
    type=int,
    default=0,
    show_default=True,
    help="Tile size for VRAM-constrained tiling (0 = auto/disabled).",
)
@click.option(
    "--preview",
    type=float,
    default=0.0,
    help="Process only the first N seconds (0 = full video).",
)
@click.option(
    "--resume/--no-resume",
    default=False,
    help="Resume an interrupted job (skip completed chunks).",
)
@click.option(
    "--model-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_MODEL_DIR,
    show_default=True,
    help="Root directory for model weights.",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable debug logging.",
)
@click.version_option(version=__version__, prog_name="forge-upscale")
def upscale_command(
    ctx: click.Context,
    input_path: Path,
    output: Optional[Path],
    model: str,
    scale: str,
    gpu: Optional[list[int]],
    denoise: bool,
    quality: str,
    crf: Optional[int],
    output_format: str,
    chunk_frames: int,
    tile_size: int,
    preview: float,
    resume: bool,
    model_dir: Path,
    verbose: bool,
) -> None:
    """Upscale a video using state-of-the-art AI super-resolution.

    Supports SeedVR2-7B (gold standard), FlashVSR v1.1 (balanced),
    and Real-ESRGAN (fast fallback).  Automatically handles chunking,
    audio preservation, and multi-GPU distribution.
    """
    _setup_logging(verbose)

    # Resolve shorthand model names
    try:
        model_key = _resolve_model_key(model)
    except click.BadParameter as exc:
        raise click.ClickException(str(exc))

    cfg = UpscaleConfig(
        input_path=input_path.resolve(),
        output_path=output.resolve() if output else None,
        model_key=model_key,
        scale=ScaleFactor(int(scale)),
        gpu_ids=gpu or [0],
        denoise=denoise,
        encoding_preset=quality,
        crf_override=crf,
        output_format=OutputContainer(output_format),
        chunk_frames=chunk_frames,
        tile_size=tile_size,
        preview_seconds=preview,
        resume=resume,
        model_dir=model_dir,
    )

    try:
        _run_pipeline(cfg)
    except KeyboardInterrupt:
        click.echo("\n⚠️  Interrupted.  Use --resume to continue later.")
        sys.exit(130)
    except Exception as exc:
        logger.exception("Pipeline failed")
        raise click.ClickException(str(exc)) from exc


# Legacy single-command entry point (backward compatible)
@click.command(
    name="forge-upscale",
    help="🔥 Forge Upscaler — AI video super-resolution for multi-GPU servers.",
)
@click.argument("input_path", type=click.Path(exists=True, path_type=Path))
@click.option(
    "-o", "--output",
    type=click.Path(path_type=Path),
    default=None,
    help="Output video path.  Defaults to <input>_upscaled.<format>.",
)
@click.option(
    "--model", "-m",
    type=str,
    default="seedvr2",
    show_default=True,
    help="Model backend: seedvr2 (gold), flashvsr (balanced), realesrgan (fast).",
)
@click.option(
    "--scale", "-s",
    type=click.Choice(["2", "4"]),
    default="2",
    show_default=True,
    help="Upscale factor (2× for 480→1080, 4× for 480→4K).",
)
@click.option(
    "--gpu", "-g",
    type=str,
    default=None,
    callback=_parse_gpu_ids,
    help="Comma-separated GPU indices (e.g. '0,1,2').  Default: auto-detect.",
)
@click.option(
    "--denoise/--no-denoise",
    default=False,
    show_default=True,
    help="Pre-denoise frames before upscaling (helps GAN models).",
)
@click.option(
    "--quality", "-q",
    type=click.Choice(list(ENCODING_PRESETS.keys())),
    default="high",
    show_default=True,
    help="Encoding quality preset.",
)
@click.option(
    "--crf",
    type=int,
    default=None,
    help="Override CRF value from the quality preset.",
)
@click.option(
    "--format", "-f",
    "output_format",
    type=click.Choice([c.value for c in OutputContainer]),
    default="mp4",
    show_default=True,
    help="Output container format.",
)
@click.option(
    "--chunk-frames",
    type=int,
    default=300,
    show_default=True,
    help="Frames per processing chunk.",
)
@click.option(
    "--tile-size",
    type=int,
    default=0,
    show_default=True,
    help="Tile size for VRAM-constrained tiling (0 = auto/disabled).",
)
@click.option(
    "--preview",
    type=float,
    default=0.0,
    help="Process only the first N seconds (0 = full video).",
)
@click.option(
    "--resume/--no-resume",
    default=False,
    help="Resume an interrupted job (skip completed chunks).",
)
@click.option(
    "--model-dir",
    type=click.Path(path_type=Path),
    default=DEFAULT_MODEL_DIR,
    show_default=True,
    help="Root directory for model weights.",
)
@click.option(
    "--verbose", "-v",
    is_flag=True,
    default=False,
    help="Enable debug logging.",
)
@click.version_option(version=__version__, prog_name="forge-upscale")
def main(
    input_path: Path,
    output: Optional[Path],
    model: str,
    scale: str,
    gpu: Optional[list[int]],
    denoise: bool,
    quality: str,
    crf: Optional[int],
    output_format: str,
    chunk_frames: int,
    tile_size: int,
    preview: float,
    resume: bool,
    model_dir: Path,
    verbose: bool,
) -> None:
    """Upscale a video using state-of-the-art AI super-resolution.

    Supports SeedVR2-7B (gold standard), FlashVSR v1.1 (balanced),
    and Real-ESRGAN (fast fallback).  Automatically handles chunking,
    audio preservation, and multi-GPU distribution.
    """
    _setup_logging(verbose)

    # Resolve shorthand model names
    try:
        model_key = _resolve_model_key(model)
    except click.BadParameter as exc:
        raise click.ClickException(str(exc))

    cfg = UpscaleConfig(
        input_path=input_path.resolve(),
        output_path=output.resolve() if output else None,
        model_key=model_key,
        scale=ScaleFactor(int(scale)),
        gpu_ids=gpu or [0],
        denoise=denoise,
        encoding_preset=quality,
        crf_override=crf,
        output_format=OutputContainer(output_format),
        chunk_frames=chunk_frames,
        tile_size=tile_size,
        preview_seconds=preview,
        resume=resume,
        model_dir=model_dir,
    )

    try:
        _run_pipeline(cfg)
    except KeyboardInterrupt:
        click.echo("\n⚠️  Interrupted.  Use --resume to continue later.")
        sys.exit(130)
    except Exception as exc:
        logger.exception("Pipeline failed")
        raise click.ClickException(str(exc)) from exc


if __name__ == "__main__":
    main()
