# CiPR — CUB-200-2011 Training on Google Cloud VM

Pipeline đầy đủ để reproduce kết quả CiPR trên CUB-200-2011,  
theo đúng paper: _"CiPR: An Efficient Framework with Cross-instance  
Positive Relations for Generalized Category Discovery"_

---

## Dataset Setup (CUB-200-2011)

| Thông số | Giá trị |
|----------|---------|
| Tổng classes | 200 |
| Known (Old) | 100 (class 0–99) |
| Unknown (New) | 100 (class 100–199) |
| Train images | ~5,994 |
| Test images  | ~5,794 |
| Labeled fraction | 50% của Known train |
| Target K (SNC) | **200** |
| Epochs | **200** |

---

## Workflow nhanh

```bash
# 1. Setup môi trường (chạy một lần)
bash setup_env.sh

# 2. Download CUB-200-2011 (chạy một lần)
bash download_data.sh

# 3. Chạy training trong tmux (không bị kill khi SSH out)
bash run_train.sh

# Resume từ checkpoint mới nhất
bash run_train.sh --resume auto

# Resume từ checkpoint cụ thể
bash run_train.sh --resume ~/cipr_cub200/checkpoints/cub200/00100.pth

# Với GCS backup (gcloud auth login trước)
bash run_train.sh --gcs_bucket gs://my-bucket/cipr_cub200
```

---

## Cấu trúc files

```
cub200_cipr/
├── setup_env.sh        ← Cài đặt môi trường (chạy 1 lần)
├── download_data.sh    ← Download CUB-200-2011 (chạy 1 lần)
├── dataset_cub200.py   ← Dataset class + GCD split
├── snc_clustering.py   ← Patched SNC (copy vào CiPR/snc/)
├── model_cub200.py     ← CiPR model wrapper
├── utils_cub200.py     ← Metrics, logging, checkpoint
├── train_cub200.py     ← Main training script
├── eval_cub200.py      ← Standalone evaluation
├── run_train.sh        ← Launch script (tmux)
└── README.md
```

---

## Hyperparameters (theo CiPR paper, Table 1)

| Param | Giá trị | Ghi chú |
|-------|---------|---------|
| Backbone | ViT-B/16 DINO | Frozen ban đầu |
| Epochs | 200 | Full training |
| Batch size | 128 | Per GPU |
| LR | 0.1 | Cosine annealing |
| Warmup | 10 epochs | Linear warmup |
| Temperature τ | 0.1 | Contrastive |
| sup_weight λ | 0.35 | CiPR loss |
| proj_dim | 256 | Projection head |
| K (train) | 100 | Known classes |
| K (eval) | 200 | Full evaluation |
| Image size | 224×224 | BICUBIC resize |

---

## Monitor training

```bash
# Attach vào tmux session
tmux attach -t cipr_cub200

# Xem log realtime
tail -f ~/cipr_cub200/logs/train_*.log

# Xem GPU usage
watch -n 5 nvidia-smi

# Xem checkpoints
ls -lh ~/cipr_cub200/checkpoints/cub200/
```

---

## Evaluation standalone

```bash
source ~/venv_cipr/bin/activate

# Eval checkpoint mới nhất
python eval_cub200.py --data_root ~/cipr_cub200/data/CUB_200_2011

# Eval một checkpoint cụ thể
python eval_cub200.py \
    --ckpt ~/cipr_cub200/checkpoints/cub200/final.pth \
    --data_root ~/cipr_cub200/data/CUB_200_2011

# Eval tất cả checkpoints (để vẽ learning curve)
python eval_cub200.py \
    --ckpt_dir ~/cipr_cub200/checkpoints/cub200 \
    --data_root ~/cipr_cub200/data/CUB_200_2011
```

---

## GCS Backup (khuyến nghị cho GCloud VM)

Checkpoints được tự động backup lên GCS nếu truyền `--gcs_bucket`:

```bash
# Auth trước
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# Train với backup
bash run_train.sh --gcs_bucket gs://your-bucket/cipr_cub200

# Download checkpoint về sau
gsutil cp gs://your-bucket/cipr_cub200/final.pth ./
```

---

## Khắc phục sự cố thường gặp

**OOM khi chạy SNC trên combined 12k samples:**
- Giảm `ANN_THRESHOLD` trong `snc_clustering.py` xuống 6000
- Tăng RAM bằng cách nâng GCloud instance type

**ModuleNotFoundError khi import CiPR:**
```bash
cd ~/cipr_cub200
export PYTHONPATH=~/cipr_cub200/CiPR:$PYTHONPATH
```

**SSH disconnect kill training:**
- Dùng `tmux` (đã built-in trong `run_train.sh`)
- Hoặc `nohup python train_cub200.py ... > train.log 2>&1 &`

**CUB download thất bại:**
```bash
# Manual download từ Kaggle (nếu có account)
kaggle datasets download -d vocannt/cub-200-2011
unzip cub-200-2011.zip -d ~/cipr_cub200/data/
```
