# ⚒️ Forge Upscaler

**AI video super-resolution for multi-GPU forge servers.**

Upscale 480p video to 1080p (and beyond) using state-of-the-art models — SeedVR2-7B, FlashVSR v1.1, and Real-ESRGAN — with automatic chunking, audio preservation, and multi-GPU distribution.

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.x](https://img.shields.io/badge/pytorch-2.x-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

---

## Features

- **Three quality tiers** — pick your speed / quality trade-off:
  | Tier | Model | Quality | Speed (est.) |
  |------|-------|---------|-------------|
  | 🥇 Gold | SeedVR2-7B | ⭐⭐⭐⭐⭐ | ~1–3 FPS |
  | 🥈 Balanced | FlashVSR v1.1 | ⭐⭐⭐⭐½ | ~17 FPS |
  | 🥉 Fast | Real-ESRGAN | ⭐⭐⭐½ | ~15–30 FPS |

- **Multi-GPU** — distribute frames proportionally across GPUs (VRAM-weighted)
- **Long video support** — chunk-based processing with overlap blending and checkpoint/resume
- **Audio preservation** — original audio tracks copied losslessly
- **Pre-processing** — optional denoising (bilateral, NLMeans, hqdn3d) to clean compression artefacts
- **Rich terminal UI** — progress bars, GPU stats, ETA, styled output
- **Encoding presets** — high / balanced / fast / archive with H.265, H.264, and AV1

## Hardware Target

Built for the forge server:
- **GPU 0:** NVIDIA RTX 4090 (24 GB)
- **GPU 1:** NVIDIA RTX 4090 (24 GB)
- **GPU 2:** NVIDIA RTX 5090 (32 GB)
- **Total:** ~80 GB VRAM

Works on any CUDA-capable setup with ≥4 GB VRAM (use Real-ESRGAN with tiling).

---

## Quick Start

### Installation

```bash
# Clone the repo
git clone https://github.com/antreasantoniou/forge-upscaler.git
cd forge-upscaler

# Install with uv (recommended)
uv pip install -e ".[all]"

# Or with pip
pip install -e ".[all]"
```

### One-Command Forge Setup

```bash
# Sets up conda env, installs everything, downloads all model weights
bash scripts/setup_forge.sh
```

### Download Model Weights

```bash
# All models (~30 GB total)
bash scripts/download_models.sh

# Or selectively
bash scripts/download_models.sh --realesrgan   # ~130 MB
bash scripts/download_models.sh --seedvr2      # ~20 GB
bash scripts/download_models.sh --flashvsr     # ~8 GB
```

---

## Usage

### Basic

```bash
# Default: SeedVR2-7B, 2× upscale, high-quality H.265
forge-upscale input.mp4 -o output.mp4

# Fast mode (Real-ESRGAN)
forge-upscale input.mp4 --model realesrgan -o output.mp4

# Balanced mode (FlashVSR)
forge-upscale input.mp4 --model flashvsr -o output.mp4
```

### Scale & Quality

```bash
# 2× upscale: 480p → 1080p (default)
forge-upscale input.mp4 --scale 2

# 4× upscale: 480p → 4K
forge-upscale input.mp4 --scale 4

# Archive quality (H.265, CRF 15, 10-bit 4:4:4)
forge-upscale input.mp4 --quality archive

# Custom CRF
forge-upscale input.mp4 --quality high --crf 16
```

### Multi-GPU

```bash
# Use specific GPUs
forge-upscale input.mp4 --gpu 0,1,2

# Auto-detect all GPUs (default)
forge-upscale input.mp4
```

### Pre-Processing

```bash
# Denoise before upscaling (helps GAN models with compressed sources)
forge-upscale input.mp4 --denoise
```

### Long Videos & Resume

```bash
# Process in 500-frame chunks
forge-upscale movie.mp4 --chunk-frames 500

# Resume an interrupted job
forge-upscale movie.mp4 --resume

# Preview first 10 seconds only
forge-upscale movie.mp4 --preview 10
```

### Output Formats

```bash
# MP4 (default), MKV, or WebM
forge-upscale input.mp4 --format mp4
forge-upscale input.mp4 --format mkv
```

---

## Architecture

```
┌──────────┐     ┌───────────┐     ┌──────────┐     ┌──────────┐
│  DECODE  │ ──→ │ PREPROCESS│ ──→ │ UPSCALE  │ ──→ │  ENCODE  │
│  ffmpeg  │     │ (optional)│     │  Model   │     │  ffmpeg  │
│          │     │  denoise  │     │          │     │  + audio │
└──────────┘     └───────────┘     └──────────┘     └──────────┘
      ↕                                  ↕
  chunk-based                     multi-GPU data
  with overlap                    parallelism
```

### Pipeline Flow

1. **Probe** — `ffprobe` extracts metadata (resolution, FPS, codec, audio)
2. **Plan** — split into overlapping chunks aligned to scene boundaries
3. **Extract audio** — lossless copy to temp file
4. **For each chunk:**
   - Decode frames via FFmpeg → NumPy RGB arrays
   - (Optional) denoise / deblock
   - Upscale through selected model backend
   - Blend overlap regions (linear cross-fade)
   - Checkpoint progress to disk
5. **Encode** — FFmpeg reassembles upscaled frames + original audio
6. **Cleanup** — remove temp files

### Model Backends

| Backend | Class | Mode | Multi-GPU |
|---------|-------|------|-----------|
| SeedVR2-7B | `SeedVR2Upscaler` | subprocess (torchrun) | ✅ sequence parallel |
| FlashVSR v1.1 | `FlashVSRUpscaler` | subprocess | ❌ single GPU |
| Real-ESRGAN | `RealESRGANUpscaler` | in-process | ✅ data parallel |

All backends implement `BaseUpscaler` and support the context-manager protocol:

```python
from forge_upscaler.models.realesrgan import RealESRGANUpscaler

with RealESRGANUpscaler(model_path, device, scale_factor=4) as model:
    upscaled = model.upscale_frames(frames)  # (N, H, W, 3) → (N, H*4, W*4, 3)
```

---

## Configuration

### Encoding Presets

| Preset | Codec | CRF | Pixel Format | Use Case |
|--------|-------|-----|-------------|----------|
| `high` | H.265 | 18 | yuv420p10le | Default — excellent quality |
| `balanced` | H.265 | 22 | yuv420p | Good quality, smaller files |
| `fast` | H.264 | 23 | yuv420p | Quick previews, max compat |
| `archive` | H.265 | 15 | yuv444p10le | Archival — maximum fidelity |

### Model Registry

| Key | Model | VRAM | Scale |
|-----|-------|------|-------|
| `seedvr2-7b` | SeedVR2-7B FP16 | ~24 GB | 4× |
| `seedvr2-3b` | SeedVR2-3B FP16 | ~12 GB | 4× |
| `flashvsr-v1.1` | FlashVSR v1.1 | ~24 GB | 4× |
| `realesrgan-x4plus` | Real-ESRGAN x4plus | ~4 GB | 4× |
| `realesrgan-general-v3` | Real-ESRGAN General v3 | ~4 GB | 4× |

---

## Development

```bash
# Install dev dependencies
pip install -e ".[dev]"

# Run tests
pytest tests/ -v

# Format
black forge_upscaler/

# Lint
ruff check forge_upscaler/

# Type check
mypy forge_upscaler/
```

---

## Web UI & Server

Forge Upscaler includes a built-in web server with a beautiful dark-themed UI:

```bash
# Install with server dependencies
pip install -e ".[server]"

# Start the web server
forge-upscale serve --host 0.0.0.0 --port 8420
```

Open `http://localhost:8420` for:
- **Drag & drop** video upload
- **Model selection** — SeedVR2 🥇, FlashVSR 🥈, Real-ESRGAN 🥉
- **Real-time progress** via WebSocket (frames, FPS, ETA, GPU load)
- **Job queue** management
- **GPU monitoring** dashboard
- **Download** completed upscaled videos

API docs available at `http://localhost:8420/api/docs`.

---

## Project Structure

```
forge-upscaler/
├── README.md
├── pyproject.toml              # Modern Python packaging (uv/pip)
├── forge_upscaler/
│   ├── __init__.py
│   ├── cli.py                  # Click CLI entry-point (upscale + serve)
│   ├── config.py               # Enums, dataclasses, presets, registry
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py             # Abstract BaseUpscaler interface
│   │   ├── seedvr2.py          # SeedVR2 (torchrun subprocess)
│   │   ├── realesrgan.py       # Real-ESRGAN (in-process, tiled)
│   │   └── flashvsr.py         # FlashVSR (subprocess)
│   ├── pipeline/
│   │   ├── __init__.py
│   │   ├── video.py            # FFmpeg decode / encode / probe / audio
│   │   ├── chunking.py         # Chunk planning, overlap blending, resume
│   │   └── preprocessing.py    # Bilateral / NLMeans / hqdn3d denoise
│   ├── server/
│   │   ├── __init__.py
│   │   ├── app.py              # FastAPI application factory
│   │   ├── routes.py           # REST API endpoints
│   │   ├── websocket.py        # WebSocket real-time progress
│   │   ├── tasks.py            # Background job management
│   │   └── static/             # Frontend (vanilla HTML/CSS/JS)
│   │       ├── index.html
│   │       ├── style.css
│   │       └── app.js
│   └── utils/
│       ├── __init__.py
│       ├── gpu.py              # GPU discovery, VRAM monitoring, frame distribution
│       └── progress.py         # Rich progress bars & styled output
├── scripts/
│   ├── setup_forge.sh          # One-command forge server setup
│   └── download_models.sh      # Download all model weights
└── tests/
    └── test_pipeline.py        # Unit tests (no GPU required)
```

---

## References

- [SeedVR2](https://github.com/ByteDance-Seed/SeedVR) — ByteDance, ICLR 2026, Apache 2.0
- [FlashVSR](https://github.com/OpenImagingLab/FlashVSR) — OpenImagingLab, Apache 2.0
- [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN) — Xintao, BSD-3-Clause

## License

MIT
