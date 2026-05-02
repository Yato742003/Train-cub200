#!/bin/bash
# =============================================================
#  run_train.sh — Launch CiPR CUB-200 training trên GCloud VM
#
#  Dùng tmux để training không bị kill khi SSH disconnect.
#
#  Usage:
#    bash run_train.sh                    # Train từ đầu
#    bash run_train.sh --resume auto      # Resume từ checkpoint mới nhất
#    bash run_train.sh --resume /path/xx.pth
#    bash run_train.sh --gcs_bucket gs://my-bucket/cipr
# =============================================================

set -e

# ── Config ───────────────────────────────────────────────────
PROJECT_DIR="$HOME/cipr_cub200"
DATA_DIR="$PROJECT_DIR/data/CUB_200_2011"
CKPT_DIR="$PROJECT_DIR/checkpoints/cub200"
LOG_DIR="$PROJECT_DIR/logs"
VENV="$HOME/venv_cipr"
SESSION_NAME="cipr_cub200"

# Training hyperparams — theo CiPR paper Table 1 (CUB-200)
EPOCHS=200
BATCH_SIZE=128
LR=0.1
WARMUP=10
NUM_CLUSTERS=200          # K = 100 known + 100 unknown
KNOWN_CLUSTERS=100        # K during training phase
TEMPERATURE=0.1
SUP_WEIGHT=0.35
PROJ_DIM=256
IMAGE_SIZE=224
NUM_WORKERS=8
EVAL_EVERY=10
SAVE_EVERY=10
KEEP_LAST=5

# Extra args (passthrough)
EXTRA_ARGS="$@"

# ── Pre-checks ───────────────────────────────────────────────
echo "============================================"
echo "  CiPR CUB-200-2011 — Training Launcher"
echo "============================================"

# Data
if [ ! -d "$DATA_DIR" ]; then
    echo "ERROR: CUB data not found at $DATA_DIR"
    echo "Run: bash download_data.sh"
    exit 1
fi
echo "✓ Data: $DATA_DIR"

# DINO weights
DINO_PATH="$PROJECT_DIR/CiPR/pretrain/dino_vitbase16_pretrain.pth"
if [ ! -f "$DINO_PATH" ]; then
    echo "ERROR: DINO weights not found at $DINO_PATH"
    echo "Run: bash setup_env.sh"
    exit 1
fi
echo "✓ DINO: $DINO_PATH"

# Venv
if [ ! -d "$VENV" ]; then
    echo "ERROR: venv not found at $VENV"
    echo "Run: bash setup_env.sh"
    exit 1
fi
echo "✓ Venv: $VENV"

# GPU check
GPU_COUNT=$(python3 -c "import torch; print(torch.cuda.device_count())" 2>/dev/null || echo "0")
echo "✓ GPUs detected: $GPU_COUNT"

mkdir -p "$CKPT_DIR" "$LOG_DIR"

# ── Build training command ────────────────────────────────────
TRAIN_CMD="source $VENV/bin/activate && cd $PROJECT_DIR && \
python train_cub200.py \
  --data_root $DATA_DIR \
  --pretrain $DINO_PATH \
  --epochs $EPOCHS \
  --batch_size $BATCH_SIZE \
  --lr $LR \
  --warmup_epochs $WARMUP \
  --num_clusters $NUM_CLUSTERS \
  --known_clusters $KNOWN_CLUSTERS \
  --temperature $TEMPERATURE \
  --sup_weight $SUP_WEIGHT \
  --proj_dim $PROJ_DIM \
  --image_size $IMAGE_SIZE \
  --num_workers $NUM_WORKERS \
  --eval_every $EVAL_EVERY \
  --save_every $SAVE_EVERY \
  --keep_last $KEEP_LAST \
  --ckpt_dir $CKPT_DIR \
  --log_dir $LOG_DIR \
  --seed 0 \
  $EXTRA_ARGS"

echo ""
echo "Training command:"
echo "  epochs=$EPOCHS | batch=$BATCH_SIZE | lr=$LR | K=$NUM_CLUSTERS"
echo ""

# ── Launch với tmux ──────────────────────────────────────────
if command -v tmux &> /dev/null; then
    # Kill existing session nếu có
    tmux kill-session -t "$SESSION_NAME" 2>/dev/null || true

    # Tạo session mới
    tmux new-session -d -s "$SESSION_NAME" -x 220 -y 50

    # Chạy training command trong tmux
    tmux send-keys -t "$SESSION_NAME" "$TRAIN_CMD" Enter

    echo "============================================"
    echo "  Training launched in tmux session: $SESSION_NAME"
    echo ""
    echo "  Attach:   tmux attach -t $SESSION_NAME"
    echo "  Detach:   Ctrl+B then D"
    echo "  Kill:     tmux kill-session -t $SESSION_NAME"
    echo ""
    echo "  Monitor logs:"
    echo "    tail -f $LOG_DIR/train_*.log"
    echo ""
    echo "  Monitor GPU:"
    echo "    watch -n 5 nvidia-smi"
    echo "============================================"

else
    echo "tmux not found — running in foreground..."
    echo "(SSH disconnect sẽ kill training!)"
    echo "Consider: sudo apt-get install tmux"
    echo ""
    eval "$TRAIN_CMD"
fi
