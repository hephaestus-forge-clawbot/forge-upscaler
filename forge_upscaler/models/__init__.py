"""Model backends for Forge Upscaler.

Each backend implements the :class:`BaseUpscaler` interface so the rest
of the pipeline can swap models without touching any I/O logic.
"""

from forge_upscaler.models.base import BaseUpscaler

__all__ = ["BaseUpscaler"]
