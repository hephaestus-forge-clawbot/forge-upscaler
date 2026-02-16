"""Video I/O via FFmpeg — decode, encode, probe, and audio extraction.

This module wraps ``ffmpeg`` as a subprocess for maximum compatibility
and codec support.  All heavy lifting (pixel conversion, audio muxing,
container handling) is delegated to FFmpeg — we only shuttle NumPy
arrays in and out.

Typical flow::

    info   = probe_video(input_path)
    audio  = extract_audio(input_path, temp_dir)
    frames = decode_frames(input_path, start=0, count=300)
    ...    # upscale frames
    encode_video(upscaled, output_path, fps=info.fps, audio=audio)
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_FFMPEG: str = "ffmpeg"
_FFPROBE: str = "ffprobe"


def _check_ffmpeg() -> None:
    """Raise early if ffmpeg / ffprobe are not on PATH."""
    for tool in (_FFMPEG, _FFPROBE):
        if shutil.which(tool) is None:
            raise EnvironmentError(
                f"'{tool}' not found on PATH.  Install FFmpeg: "
                "https://ffmpeg.org/download.html"
            )


# ---------------------------------------------------------------------------
# Probe
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class VideoInfo:
    """Metadata extracted from a video file via ``ffprobe``.

    Attributes:
        path: Absolute path to the source file.
        width: Frame width in pixels.
        height: Frame height in pixels.
        fps: Frames per second (as a float).
        total_frames: Total frame count (estimated from duration × fps
            if the container doesn't report it directly).
        duration_seconds: Duration in seconds.
        codec: Video codec name (e.g. ``h264``, ``hevc``).
        has_audio: Whether the file contains at least one audio stream.
        pixel_format: FFmpeg pixel format string (e.g. ``yuv420p``).
    """

    path: Path
    width: int
    height: int
    fps: float
    total_frames: int
    duration_seconds: float
    codec: str
    has_audio: bool
    pixel_format: str

    @property
    def resolution_label(self) -> str:
        """Human-friendly resolution label (e.g. ``'480p'``, ``'1080p'``)."""
        height_map: dict[int, str] = {
            2160: "4K",
            1440: "1440p",
            1080: "1080p",
            720: "720p",
            480: "480p",
            360: "360p",
            240: "240p",
        }
        # Find closest standard height
        closest = min(height_map.keys(), key=lambda h: abs(h - self.height))
        if abs(closest - self.height) <= 20:
            return height_map[closest]
        return f"{self.height}p"


def probe_video(path: Path) -> VideoInfo:
    """Run ``ffprobe`` and return parsed :class:`VideoInfo`.

    Args:
        path: Path to the input video.

    Returns:
        Populated :class:`VideoInfo` dataclass.

    Raises:
        FileNotFoundError: If *path* doesn't exist.
        RuntimeError: If ``ffprobe`` fails to parse the file.
    """
    _check_ffmpeg()

    path = Path(path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Video not found: {path}")

    cmd = [
        _FFPROBE,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed for {path}: {result.stderr[:500]}"
        )

    data = json.loads(result.stdout)
    streams = data.get("streams", [])
    fmt = data.get("format", {})

    # Find the first video stream
    video_stream: Optional[dict[str, object]] = None
    has_audio = False
    for stream in streams:
        if stream.get("codec_type") == "video" and video_stream is None:
            video_stream = stream
        if stream.get("codec_type") == "audio":
            has_audio = True

    if video_stream is None:
        raise RuntimeError(f"No video stream found in {path}")

    width = int(video_stream["width"])
    height = int(video_stream["height"])
    codec = str(video_stream.get("codec_name", "unknown"))
    pix_fmt = str(video_stream.get("pix_fmt", "unknown"))

    # Parse FPS from r_frame_rate (e.g. "30000/1001")
    fps_str = str(video_stream.get("r_frame_rate", "30/1"))
    if "/" in fps_str:
        num, den = fps_str.split("/")
        fps = float(num) / float(den) if float(den) != 0 else 30.0
    else:
        fps = float(fps_str)

    duration = float(fmt.get("duration", video_stream.get("duration", 0)))
    total_frames_raw = video_stream.get("nb_frames", None)
    if total_frames_raw and str(total_frames_raw).isdigit():
        total_frames = int(total_frames_raw)
    else:
        total_frames = int(duration * fps)

    return VideoInfo(
        path=path,
        width=width,
        height=height,
        fps=fps,
        total_frames=total_frames,
        duration_seconds=duration,
        codec=codec,
        has_audio=has_audio,
        pixel_format=pix_fmt,
    )


# ---------------------------------------------------------------------------
# Decode
# ---------------------------------------------------------------------------


def decode_frames(
    path: Path,
    start_frame: int = 0,
    count: int = -1,
    fps: Optional[float] = None,
) -> np.ndarray:
    """Decode a contiguous block of frames from a video file.

    Uses ``ffmpeg`` piped to raw RGB24 for maximum compatibility.

    Args:
        path: Path to the input video.
        start_frame: 0-based index of the first frame to decode.
        count: Number of frames to decode (``-1`` = all remaining).
        fps: Source FPS (used to compute seek time).  If ``None``,
            probed automatically.

    Returns:
        NumPy array of shape ``(N, H, W, 3)`` with dtype ``uint8``.
    """
    _check_ffmpeg()

    info = probe_video(path) if fps is None else None
    actual_fps = fps or (info.fps if info else 30.0)
    width = info.width if info else 0
    height = info.height if info else 0

    # If we don't know dimensions, probe
    if width == 0 or height == 0:
        probed = probe_video(path)
        width, height = probed.width, probed.height

    seek_time = start_frame / actual_fps if start_frame > 0 else 0.0

    cmd: list[str] = [_FFMPEG, "-hide_banner", "-loglevel", "error"]

    if seek_time > 0:
        cmd += ["-ss", f"{seek_time:.6f}"]

    cmd += ["-i", str(path)]

    if count > 0:
        cmd += ["-frames:v", str(count)]

    cmd += [
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-v", "error",
        "pipe:1",
    ]

    result = subprocess.run(cmd, capture_output=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg decode failed: {result.stderr.decode()[:500]}"
        )

    raw = result.stdout
    frame_bytes = width * height * 3
    if frame_bytes == 0:
        raise RuntimeError("Cannot decode: unknown frame dimensions")

    n_frames = len(raw) // frame_bytes
    if n_frames == 0:
        raise RuntimeError(f"No frames decoded from {path}")

    frames = np.frombuffer(raw[: n_frames * frame_bytes], dtype=np.uint8)
    return frames.reshape(n_frames, height, width, 3)


def iter_frames(
    path: Path,
    chunk_size: int = 300,
    overlap: int = 8,
) -> Iterator[tuple[np.ndarray, int]]:
    """Yield overlapping chunks of frames from a video.

    This is a memory-friendly generator: only one chunk lives in RAM
    at a time.

    Args:
        path: Video file path.
        chunk_size: Frames per chunk (before overlap).
        overlap: Extra frames appended from the next chunk for
            temporal blending.

    Yields:
        ``(frames, start_index)`` tuples where *frames* has shape
        ``(chunk_size + overlap, H, W, 3)`` and *start_index* is the
        global frame offset.
    """
    info = probe_video(path)
    total = info.total_frames
    step = chunk_size

    for start in range(0, total, step):
        count = min(step + overlap, total - start)
        frames = decode_frames(path, start_frame=start, count=count, fps=info.fps)
        yield frames, start


# ---------------------------------------------------------------------------
# Audio
# ---------------------------------------------------------------------------


def extract_audio(video_path: Path, output_dir: Path) -> Optional[Path]:
    """Extract the first audio stream from a video losslessly.

    Args:
        video_path: Source video.
        output_dir: Directory to write the audio file.

    Returns:
        Path to the extracted audio file, or ``None`` if the video has
        no audio.
    """
    _check_ffmpeg()

    info = probe_video(video_path)
    if not info.has_audio:
        logger.info("No audio stream in %s — nothing to extract", video_path)
        return None

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / f"{video_path.stem}_audio.aac"

    cmd = [
        _FFMPEG, "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-vn",               # drop video
        "-acodec", "copy",   # lossless audio copy
        "-y",
        str(audio_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        logger.warning(
            "Audio extraction failed (will produce silent output): %s",
            result.stderr[:300],
        )
        return None

    logger.info("Extracted audio to %s", audio_path)
    return audio_path


# ---------------------------------------------------------------------------
# Encode
# ---------------------------------------------------------------------------


def encode_video(
    frames: np.ndarray,
    output_path: Path,
    fps: float,
    audio_path: Optional[Path] = None,
    ffmpeg_args: Optional[list[str]] = None,
) -> Path:
    """Encode an array of RGB frames into a video file.

    Args:
        frames: ``(N, H, W, 3)`` uint8 RGB array.
        output_path: Destination file path.
        fps: Output frame rate.
        audio_path: Optional audio file to mux in.
        ffmpeg_args: Additional FFmpeg encoding flags (e.g. from an
            :class:`EncodingPreset`).  If ``None``, uses sensible
            H.265 defaults.

    Returns:
        The resolved *output_path*.
    """
    _check_ffmpeg()

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    n, height, width, channels = frames.shape
    assert channels == 3, f"Expected RGB frames, got {channels} channels"

    if ffmpeg_args is None:
        ffmpeg_args = [
            "-c:v", "libx265",
            "-preset", "medium",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
        ]

    cmd: list[str] = [
        _FFMPEG, "-hide_banner", "-loglevel", "error",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}",
        "-r", str(fps),
        "-i", "pipe:0",
    ]

    if audio_path is not None and audio_path.exists():
        cmd += ["-i", str(audio_path), "-c:a", "copy"]

    cmd += ffmpeg_args
    cmd += ["-y", str(output_path)]

    logger.info("Encoding %d frames → %s", n, output_path)

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    # Use communicate() to handle large payloads safely —
    # avoids deadlocks from full pipe buffers and the
    # "flush of closed file" error from manual close + communicate.
    _, stderr = proc.communicate(input=frames.tobytes(), timeout=600)

    if proc.returncode != 0:
        raise RuntimeError(
            f"FFmpeg encode failed (exit {proc.returncode}): "
            f"{stderr.decode()[:500]}"
        )

    logger.info("Encoded %s (%d frames, %.1f fps)", output_path, n, fps)
    return output_path


def mux_audio(
    video_path: Path,
    audio_path: Path,
    output_path: Path,
) -> Path:
    """Mux an audio track into a video file (no re-encoding).

    Args:
        video_path: Video file (no audio or audio to replace).
        audio_path: Audio file to add.
        output_path: Destination muxed file.

    Returns:
        The *output_path*.
    """
    _check_ffmpeg()

    cmd = [
        _FFMPEG, "-hide_banner", "-loglevel", "error",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-c:v", "copy",
        "-c:a", "copy",
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-shortest",
        "-y",
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"Audio mux failed: {result.stderr[:300]}")

    return output_path
