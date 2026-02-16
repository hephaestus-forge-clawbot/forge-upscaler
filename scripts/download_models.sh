#!/usr/bin/env bash
# ===========================================================================
# Download all model weights for Forge Upscaler
# ===========================================================================
#
# Downloads weights from HuggingFace Hub and GitHub Releases:
#   - SeedVR2-7B  (ByteDance-Seed, ~14 GB)
#   - SeedVR2-3B  (ByteDance-Seed, ~6 GB)
#   - FlashVSR v1.1 (OpenImagingLab, ~8 GB)
#   - Real-ESRGAN x4plus (~67 MB)
#   - Real-ESRGAN general v3 (~65 MB)
#
# Usage:
#   bash scripts/download_models.sh [--all | --seedvr2 | --flashvsr | --realesrgan]
#
# Default: downloads all models.
# ===========================================================================

set -euo pipefail

MODEL_DIR="${HOME}/.cache/forge-upscaler/models"

GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

log()  { echo -e "${GREEN}[download]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARNING]${NC} $*"; }

# Parse arguments
DOWNLOAD_ALL=true
DOWNLOAD_SEEDVR2=false
DOWNLOAD_FLASHVSR=false
DOWNLOAD_REALESRGAN=false

for arg in "$@"; do
    case "$arg" in
        --all)        DOWNLOAD_ALL=true ;;
        --seedvr2)    DOWNLOAD_ALL=false; DOWNLOAD_SEEDVR2=true ;;
        --flashvsr)   DOWNLOAD_ALL=false; DOWNLOAD_FLASHVSR=true ;;
        --realesrgan) DOWNLOAD_ALL=false; DOWNLOAD_REALESRGAN=true ;;
        *)            echo "Unknown option: $arg"; exit 1 ;;
    esac
done

if [ "$DOWNLOAD_ALL" = true ]; then
    DOWNLOAD_SEEDVR2=true
    DOWNLOAD_FLASHVSR=true
    DOWNLOAD_REALESRGAN=true
fi

# ---------------------------------------------------------------------------
# SeedVR2
# ---------------------------------------------------------------------------

if [ "$DOWNLOAD_SEEDVR2" = true ]; then
    log "Downloading SeedVR2-7B weights..."
    SEEDVR2_DIR="${MODEL_DIR}/seedvr2"
    mkdir -p "${SEEDVR2_DIR}"

    python -c "
from huggingface_hub import snapshot_download
import sys

# SeedVR2-7B
print('Downloading SeedVR2-7B...')
snapshot_download(
    repo_id='ByteDance-Seed/SeedVR2-7B',
    local_dir='${SEEDVR2_DIR}/7b',
    local_dir_use_symlinks=False,
    resume_download=True,
    allow_patterns=['*.json', '*.safetensors', '*.pth', '*.bin', '*.py', '*.md', '*.txt'],
)
print('SeedVR2-7B downloaded.')

# SeedVR2-3B
print('Downloading SeedVR2-3B...')
snapshot_download(
    repo_id='ByteDance-Seed/SeedVR2-3B',
    local_dir='${SEEDVR2_DIR}/3b',
    local_dir_use_symlinks=False,
    resume_download=True,
    allow_patterns=['*.json', '*.safetensors', '*.pth', '*.bin', '*.py', '*.md', '*.txt'],
)
print('SeedVR2-3B downloaded.')
" || warn "SeedVR2 download failed — you can retry later"

    log "SeedVR2 weights → ${SEEDVR2_DIR}/"
fi

# ---------------------------------------------------------------------------
# FlashVSR
# ---------------------------------------------------------------------------

if [ "$DOWNLOAD_FLASHVSR" = true ]; then
    log "Downloading FlashVSR v1.1 weights..."
    FLASHVSR_DIR="${MODEL_DIR}/flashvsr"
    mkdir -p "${FLASHVSR_DIR}"

    if command -v git-lfs &>/dev/null || git lfs version &>/dev/null 2>&1; then
        cd "${FLASHVSR_DIR}"
        if [ -d "FlashVSR-v1.1" ]; then
            log "FlashVSR weights already present — pulling updates..."
            cd "FlashVSR-v1.1" && git pull
        else
            git lfs install
            git lfs clone https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1
        fi
    else
        warn "git-lfs not installed. Install it: sudo apt install git-lfs"
        warn "Falling back to huggingface_hub..."

        python -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='JunhaoZhuang/FlashVSR-v1.1',
    local_dir='${FLASHVSR_DIR}/FlashVSR-v1.1',
    local_dir_use_symlinks=False,
    resume_download=True,
)
"
    fi

    log "FlashVSR weights → ${FLASHVSR_DIR}/"
fi

# ---------------------------------------------------------------------------
# Real-ESRGAN
# ---------------------------------------------------------------------------

if [ "$DOWNLOAD_REALESRGAN" = true ]; then
    log "Downloading Real-ESRGAN weights..."
    ESRGAN_DIR="${MODEL_DIR}/realesrgan"
    mkdir -p "${ESRGAN_DIR}"

    ESRGAN_BASE="https://github.com/xinntao/Real-ESRGAN/releases/download"

    # x4plus (general photographic)
    if [ ! -f "${ESRGAN_DIR}/RealESRGAN_x4plus.pth" ]; then
        log "  → RealESRGAN_x4plus.pth"
        curl -L -o "${ESRGAN_DIR}/RealESRGAN_x4plus.pth" \
            "${ESRGAN_BASE}/v0.1.0/RealESRGAN_x4plus.pth"
    else
        log "  → RealESRGAN_x4plus.pth (already exists)"
    fi

    # general v3 (newest)
    if [ ! -f "${ESRGAN_DIR}/realesr-general-x4v3.pth" ]; then
        log "  → realesr-general-x4v3.pth"
        curl -L -o "${ESRGAN_DIR}/realesr-general-x4v3.pth" \
            "${ESRGAN_BASE}/v0.2.5.0/realesr-general-x4v3.pth"
    else
        log "  → realesr-general-x4v3.pth (already exists)"
    fi

    log "Real-ESRGAN weights → ${ESRGAN_DIR}/"
fi

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

echo ""
log "=========================================="
log "  Download complete!"
log "=========================================="
echo ""
log "Model directory: ${MODEL_DIR}/"
du -sh "${MODEL_DIR}"/* 2>/dev/null || true
