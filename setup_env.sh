#!/bin/bash
# =============================================================
#  setup_env.sh — GCloud VM Environment Setup
#  CiPR Training on CUB-200-2011
#  Run once: bash setup_env.sh
# =============================================================
set -e

echo "============================================"
echo "  CiPR CUB-200 — Environment Setup"
echo "============================================"

# ── 1. System packages ───────────────────────────────────────
sudo apt-get update -qq
sudo apt-get install -y -qq \
    git wget curl tmux htop \
    libglib2.0-0 libsm6 libxext6 libxrender-dev \
    python3-pip python3-venv

# ── 2. Python venv ───────────────────────────────────────────
python3 -m venv ~/venv_cipr
source ~/venv_cipr/bin/activate

pip install --upgrade pip -q

# ── 3. PyTorch (CUDA 11.8 — phù hợp với GCloud T4/V100/A100) ─
pip install torch==2.1.2 torchvision==0.16.2 \
    --index-url https://download.pytorch.org/whl/cu118 -q

# ── 4. ML Libraries ──────────────────────────────────────────
pip install -q \
    numpy==1.26.4 \
    scipy \
    scikit-learn \
    tqdm \
    wandb \
    timm \
    einops \
    matplotlib \
    pillow \
    pandas

# ── 5. Clone CiPR repo ───────────────────────────────────────
PROJECT_DIR="$HOME/cipr_cub200"
mkdir -p "$PROJECT_DIR"
cd "$PROJECT_DIR"

if [ ! -d "CiPR" ]; then
    echo "Cloning CiPR..."
    git clone -q https://github.com/haoosz/CiPR.git
    echo "CiPR cloned OK"
else
    echo "CiPR already exists, pulling latest..."
    cd CiPR && git pull -q && cd ..
fi

# ── 6. Download DINO pretrained weights ──────────────────────
DINO_DIR="$PROJECT_DIR/CiPR/pretrain"
mkdir -p "$DINO_DIR"
DINO_PATH="$DINO_DIR/dino_vitbase16_pretrain.pth"

if [ ! -f "$DINO_PATH" ]; then
    echo "Downloading DINO ViT-B/16 weights (343MB)..."
    wget -q --show-progress \
        https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth \
        -O "$DINO_PATH"
    echo "DINO weights downloaded: $(du -h $DINO_PATH | cut -f1)"
else
    echo "DINO weights already exist: $(du -h $DINO_PATH | cut -f1)"
fi

# ── 7. Create directory structure ────────────────────────────
mkdir -p "$PROJECT_DIR"/{data,features,checkpoints,logs}
echo "Directories created:"
ls -la "$PROJECT_DIR/"

# ── 8. Copy our training files into CiPR ─────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cp "$SCRIPT_DIR/dataset_cub200.py"   "$PROJECT_DIR/CiPR/"
cp "$SCRIPT_DIR/snc_clustering.py"   "$PROJECT_DIR/CiPR/snc/clustering.py"
cp "$SCRIPT_DIR/train_cub200.py"     "$PROJECT_DIR/"
cp "$SCRIPT_DIR/utils_cub200.py"     "$PROJECT_DIR/"
echo "Training files copied to CiPR workspace."

echo ""
echo "============================================"
echo "  Setup complete!"
echo "  Next: bash download_data.sh"
echo "  Then: bash run_train.sh"
echo "  Activate venv: source ~/venv_cipr/bin/activate"
echo "============================================"
