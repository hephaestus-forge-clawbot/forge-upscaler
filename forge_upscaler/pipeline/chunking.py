"""Long-video chunking, overlap blending, and checkpoint / resume.

Processing a two-hour movie frame-by-frame would exhaust RAM and leave
no recovery point.  This module splits the job into manageable chunks,
blends overlapping regions for seamless transitions, and writes a
checkpoint file so interrupted jobs can pick up where they left off.

Typical flow::

    plan   = ChunkPlan.from_video(info, chunk_frames=300, overlap=8)
    state  = JobState.create(plan, temp_dir)

    for chunk in plan.chunks:
        if state.is_complete(chunk.index):
            continue
        frames = decode_frames(path, chunk.start, chunk.count)
        upscaled = model.upscale_frames(frames)
        trimmed = blend_overlap(upscaled, chunk, plan.overlap)
        write_chunk(trimmed, state.chunk_path(chunk.index))
        state.mark_complete(chunk.index)

    concatenate_chunks(state)
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from forge_upscaler.pipeline.video import VideoInfo

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Chunk planning
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChunkSpec:
    """Specification for a single processing chunk.

    Attributes:
        index: Zero-based chunk ordinal.
        start_frame: Global start frame (inclusive).
        end_frame: Global end frame (exclusive, before overlap).
        overlap_before: Extra frames prepended from previous chunk.
        overlap_after: Extra frames appended from next chunk.
    """

    index: int
    start_frame: int
    end_frame: int
    overlap_before: int = 0
    overlap_after: int = 0

    @property
    def decode_start(self) -> int:
        """First frame to decode (including leading overlap)."""
        return max(0, self.start_frame - self.overlap_before)

    @property
    def decode_count(self) -> int:
        """Number of frames to decode (including both overlaps)."""
        return (self.end_frame + self.overlap_after) - self.decode_start

    @property
    def content_frames(self) -> int:
        """Frames in this chunk excluding overlaps."""
        return self.end_frame - self.start_frame


@dataclass(frozen=True)
class ChunkPlan:
    """Complete plan for splitting a video into chunks.

    Attributes:
        chunks: Ordered list of :class:`ChunkSpec` objects.
        total_frames: Total frames in the source video.
        overlap: Number of overlap frames on each side.
    """

    chunks: list[ChunkSpec]
    total_frames: int
    overlap: int

    @classmethod
    def from_video(
        cls,
        info: VideoInfo,
        chunk_frames: int = 300,
        overlap: int = 8,
        preview_frames: int = 0,
    ) -> "ChunkPlan":
        """Build a chunk plan from video metadata.

        Args:
            info: Result of :func:`probe_video`.
            chunk_frames: Target frames per chunk (before overlap).
            overlap: Overlap frames for temporal blending.
            preview_frames: If >0, only plan this many frames total.

        Returns:
            A fully-specified :class:`ChunkPlan`.
        """
        total = preview_frames if preview_frames > 0 else info.total_frames
        chunks: list[ChunkSpec] = []
        idx = 0
        pos = 0

        while pos < total:
            end = min(pos + chunk_frames, total)
            ovl_before = overlap if idx > 0 else 0
            ovl_after = overlap if end < total else 0

            chunks.append(
                ChunkSpec(
                    index=idx,
                    start_frame=pos,
                    end_frame=end,
                    overlap_before=ovl_before,
                    overlap_after=ovl_after,
                )
            )
            pos = end
            idx += 1

        logger.info(
            "Chunk plan: %d chunks of ~%d frames (overlap=%d) for %d total",
            len(chunks),
            chunk_frames,
            overlap,
            total,
        )
        return cls(chunks=chunks, total_frames=total, overlap=overlap)


# ---------------------------------------------------------------------------
# Overlap blending
# ---------------------------------------------------------------------------


def blend_overlap(
    frames: np.ndarray,
    chunk: ChunkSpec,
    overlap: int,
) -> np.ndarray:
    """Trim overlap regions and apply linear cross-fade blending.

    For the *first* chunk the leading overlap is zero so no blending
    occurs.  For the *last* chunk the trailing overlap is zero.

    The returned array contains only the **content** frames (no
    overlap) with blended boundaries.

    Args:
        frames: Upscaled frames including overlap regions, shape
            ``(N, H, W, 3)``.
        chunk: The :class:`ChunkSpec` describing this chunk.
        overlap: Overlap frame count.

    Returns:
        Trimmed frames ``(content_frames, H, W, 3)`` with blended edges.
    """
    start_trim = chunk.overlap_before
    end_trim = frames.shape[0] - chunk.overlap_after if chunk.overlap_after > 0 else frames.shape[0]

    content = frames[start_trim:end_trim].copy()

    # Apply linear fade-in on the first `overlap` content frames
    if chunk.overlap_before > 0 and overlap > 0:
        blend_len = min(overlap, content.shape[0])
        for i in range(blend_len):
            alpha = (i + 1) / (blend_len + 1)
            # The overlap frame from the previous chunk would be
            # frames[i] (before start_trim).  We blend linearly.
            prev_frame = frames[i].astype(np.float32)
            curr_frame = content[i].astype(np.float32)
            content[i] = np.clip(
                alpha * curr_frame + (1 - alpha) * prev_frame,
                0,
                255,
            ).astype(np.uint8)

    return content


# ---------------------------------------------------------------------------
# Job state & checkpoint / resume
# ---------------------------------------------------------------------------

_STATE_FILENAME: str = "job_state.json"


@dataclass
class JobState:
    """Persistent state for a chunked upscale job.

    Serialised to JSON so that interrupted jobs can be resumed by
    re-reading the state file.

    Attributes:
        temp_dir: Scratch directory holding chunk files and this state.
        total_chunks: Number of chunks in the plan.
        completed: Set of completed chunk indices.
        chunk_dir: Sub-directory for intermediate chunk videos.
    """

    temp_dir: Path
    total_chunks: int
    completed: set[int] = field(default_factory=set)

    @property
    def chunk_dir(self) -> Path:
        """Directory where intermediate chunk files are stored."""
        d = self.temp_dir / "chunks"
        d.mkdir(parents=True, exist_ok=True)
        return d

    @property
    def state_file(self) -> Path:
        """Path to the JSON checkpoint file."""
        return self.temp_dir / _STATE_FILENAME

    @property
    def is_done(self) -> bool:
        """Whether all chunks have been processed."""
        return len(self.completed) >= self.total_chunks

    @property
    def progress_fraction(self) -> float:
        """Completion ratio in ``[0.0, 1.0]``."""
        if self.total_chunks == 0:
            return 1.0
        return len(self.completed) / self.total_chunks

    # -- lifecycle ------------------------------------------------------------

    @classmethod
    def create(cls, plan: ChunkPlan, temp_dir: Path) -> "JobState":
        """Create a fresh job state (or load an existing one for resume)."""
        temp_dir = Path(temp_dir)
        temp_dir.mkdir(parents=True, exist_ok=True)

        state_path = temp_dir / _STATE_FILENAME
        if state_path.exists():
            logger.info("Resuming from existing state: %s", state_path)
            return cls.load(temp_dir)

        state = cls(temp_dir=temp_dir, total_chunks=len(plan.chunks))
        state.save()
        return state

    # -- persistence ----------------------------------------------------------

    def save(self) -> None:
        """Write state to disk."""
        payload = {
            "total_chunks": self.total_chunks,
            "completed": sorted(self.completed),
        }
        self.state_file.write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, temp_dir: Path) -> "JobState":
        """Load state from a previously-written checkpoint."""
        state_path = Path(temp_dir) / _STATE_FILENAME
        data = json.loads(state_path.read_text())
        return cls(
            temp_dir=Path(temp_dir),
            total_chunks=data["total_chunks"],
            completed=set(data.get("completed", [])),
        )

    # -- chunk management -----------------------------------------------------

    def is_complete(self, chunk_index: int) -> bool:
        """Check whether a chunk has already been processed."""
        return chunk_index in self.completed

    def mark_complete(self, chunk_index: int) -> None:
        """Mark a chunk as finished and persist immediately."""
        self.completed.add(chunk_index)
        self.save()

    def chunk_path(self, chunk_index: int) -> Path:
        """Return the file path for an intermediate chunk video."""
        return self.chunk_dir / f"chunk_{chunk_index:05d}.mp4"
