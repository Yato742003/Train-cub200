#!/bin/bash
# =============================================================
#  download_data.sh — Download & extract CUB-200-2011
#  Run once: bash download_data.sh
# =============================================================
set -e

PROJECT_DIR="$HOME/cipr_cub200"
DATA_DIR="$PROJECT_DIR/data"
CUB_DIR="$DATA_DIR/CUB_200_2011"

echo "============================================"
echo "  CUB-200-2011 Dataset Download"
echo "============================================"

mkdir -p "$DATA_DIR"

if [ -d "$CUB_DIR" ] && [ -f "$CUB_DIR/images.txt" ]; then
    echo "CUB-200-2011 already exists at $CUB_DIR"
    echo "Total images: $(wc -l < $CUB_DIR/images.txt)"
    exit 0
fi

# ── Option A: Download from Caltech (official) ───────────────
CUB_URL="https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
TGZ_PATH="$DATA_DIR/CUB_200_2011.tgz"

echo "Downloading CUB-200-2011 (~1.2GB)..."
wget -q --show-progress \
    --tries=3 \
    --timeout=60 \
    "$CUB_URL" \
    -O "$TGZ_PATH" || {
    echo "Primary URL failed. Trying mirror..."
    # Mirror backup
    wget -q --show-progress \
        "https://huggingface.co/datasets/mikewang/CUB_200_2011/resolve/main/CUB_200_2011.tgz" \
        -O "$TGZ_PATH"
}

echo "Extracting..."
tar -xzf "$TGZ_PATH" -C "$DATA_DIR"
rm "$TGZ_PATH"

# ── Verify ───────────────────────────────────────────────────
if [ -f "$CUB_DIR/images.txt" ]; then
    N_IMAGES=$(wc -l < "$CUB_DIR/images.txt")
    echo ""
    echo "CUB-200-2011 downloaded successfully!"
    echo "  Path: $CUB_DIR"
    echo "  Total images: $N_IMAGES"
    echo "  Directory size: $(du -sh $CUB_DIR | cut -f1)"
else
    echo "ERROR: Extraction failed. images.txt not found."
    exit 1
fi

echo ""
echo "Data structure:"
ls "$CUB_DIR/"
echo ""
echo "Sample classes:"
head -5 "$CUB_DIR/classes.txt"
echo "..."
echo "Done!"
