#!/usr/bin/env bash
# ===========================================================================
# Forge Upscaler — One-Command Setup for the Forge Server
# ===========================================================================
#
# This script sets up the complete environment on a multi-GPU forge server:
#   1. Creates a conda environment with Python 3.10 and PyTorch 2.x
#   2. Installs forge-upscaler and all backend dependencies
#   3. Clones the SeedVR2 and FlashVSR repos for subprocess inference
#   4. Downloads model weights via HuggingFace Hub
#
# Usage:
#   bash scripts/setup_forge.sh
#
# Prerequisites:
#   - conda / miniforge installed
#   - CUDA 12.x drivers
#   - ~50 GB free disk space for models
#   - Internet access for downloads
#
# Target hardware:
#   2× RTX 4090 (24 GB) + 1× RTX 5090 (32 GB) = ~80 GB VRAM
# ===========================================================================

set -euo pipefail

# -- Configuration -----------------------------------------------------------

ENV_NAME="forge-upscaler"
PYTHON_VERSION="3.10"
TORCH_VERSION="2.4.0"
CUDA_VERSION="cu121"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_DIR="${HOME}/.cache/forge-upscaler/models"
DEPS_DIR="${REPO_ROOT}/deps"

# Colours
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'  # No colour

log()  { echo -e "${GREEN}[forge-upscaler]${NC} $*"; }
warn() { echo -e "${YELLOW}[WARNING]${NC} $*"; }
err()  { echo -e "${RED}[ERROR]${NC} $*" >&2; }

# -- Step 1: Conda environment -----------------------------------------------

log "Step 1/5: Creating conda environment '${ENV_NAME}'..."

# Source conda
if [ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]; then
    source "${HOME}/miniforge3/etc/profile.d/conda.sh"
elif [ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]; then
    source "${HOME}/miniconda3/etc/profile.d/conda.sh"
else
    err "conda not found. Install miniforge first: https://github.com/conda-forge/miniforge"
    exit 1
fi

if conda env list | grep -q "^${ENV_NAME} "; then
    log "Environment '${ENV_NAME}' already exists — updating..."
    conda activate "${ENV_NAME}"
else
    conda create -n "${ENV_NAME}" python="${PYTHON_VERSION}" -y
    conda activate "${ENV_NAME}"
fi

log "Python: $(python --version)"

# -- Step 2: Install PyTorch + forge-upscaler ---------------------------------

log "Step 2/5: Installing PyTorch ${TORCH_VERSION} (${CUDA_VERSION})..."

pip install --upgrade pip setuptools wheel

pip install torch=="${TORCH_VERSION}" torchvision torchaudio \
    --index-url "https://download.pytorch.org/whl/${CUDA_VERSION}"

log "Installing forge-upscaler with all backends..."
cd "${REPO_ROOT}"
pip install -e ".[all]"

# Install apex (required by SeedVR2)
log "Installing flash-attn..."
pip install flash-attn --no-build-isolation 2>/dev/null || \
    warn "flash-attn installation failed — SeedVR2 may require manual install"

# -- Step 3: Clone model repos -----------------------------------------------

log "Step 3/5: Cloning model repositories..."

mkdir -p "${DEPS_DIR}"

# SeedVR2
if [ -d "${DEPS_DIR}/SeedVR" ]; then
    log "SeedVR repo already cloned — pulling latest..."
    cd "${DEPS_DIR}/SeedVR" && git pull
else
    git clone https://github.com/ByteDance-Seed/SeedVR.git "${DEPS_DIR}/SeedVR"
fi

# FlashVSR
if [ -d "${DEPS_DIR}/FlashVSR" ]; then
    log "FlashVSR repo already cloned — pulling latest..."
    cd "${DEPS_DIR}/FlashVSR" && git pull
else
    git clone https://github.com/OpenImagingLab/FlashVSR.git "${DEPS_DIR}/FlashVSR"
fi

cd "${REPO_ROOT}"

# -- Step 4: Download model weights ------------------------------------------

log "Step 4/5: Downloading model weights..."

bash scripts/download_models.sh

# -- Step 5: Verify installation ----------------------------------------------

log "Step 5/5: Verifying installation..."

python -c "
import torch
print(f'PyTorch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
for i in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(i)
    print(f'  GPU {i}: {props.name} ({props.total_mem / 1024**3:.1f} GB)')
"

python -c "
from forge_upscaler import __version__
print(f'forge-upscaler: v{__version__}')
"

# Verify ffmpeg
if command -v ffmpeg &>/dev/null; then
    log "ffmpeg: $(ffmpeg -version | head -1)"
else
    warn "ffmpeg not found! Install it: sudo apt install ffmpeg"
fi

echo ""
log "=========================================="
log "  ⚒️  Forge Upscaler setup complete!"
log "=========================================="
echo ""
log "Quick start:"
echo "  conda activate ${ENV_NAME}"
echo "  forge-upscale input.mp4 -o output.mp4"
echo "  forge-upscale input.mp4 --model realesrgan  # fast mode"
echo ""
log "Model repos cloned to: ${DEPS_DIR}/"
log "Model weights stored in: ${MODEL_DIR}/"
