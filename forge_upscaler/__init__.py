"""Forge Upscaler — AI video upscaling for multi-GPU forge servers.

Upscale 480p video to 1080p (and beyond) using state-of-the-art
super-resolution models: SeedVR2-7B, FlashVSR v1.1, and Real-ESRGAN.
"""

__version__ = "0.1.0"
__author__ = "Antreas Antoniou"

# ---------------------------------------------------------------------------
# Compatibility shim: basicsr 1.4.2 imports a removed torchvision module.
# Install a lightweight shim so the import chain doesn't break.
# ---------------------------------------------------------------------------
try:
    import importlib
    if importlib.util.find_spec("torchvision"):
        import types
        import sys
        if "torchvision.transforms.functional_tensor" not in sys.modules:
            try:
                from torchvision.transforms import functional as _F
                _shim = types.ModuleType("torchvision.transforms.functional_tensor")
                _shim.rgb_to_grayscale = _F.rgb_to_grayscale
                sys.modules["torchvision.transforms.functional_tensor"] = _shim
            except Exception:
                pass
except Exception:
    pass
