# CiPR — CUB-200-2011 Cloud GPU Training Pipeline

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch 2.1](https://img.shields.io/badge/PyTorch-2.1-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

End-to-end, fault-tolerant Cloud GPU training pipeline reproducing **CiPR** (*"An Efficient Framework with Cross-Instance Positive Relations for Generalized Category Discovery"*) on **CUB-200-2011** (200 fine-grained bird species: 100 known / 100 unknown).

> **Companion Evaluation Repository:** The trained checkpoint (`final.pth`) from this pipeline is evaluated with post-hoc Generalized Entropy (GEN), ReAct activation clipping, and multi-seed paired *t*-tests in [**GCD_GESNC**](https://github.com/Yato742003/GCD_GESNC).

---

## Experimental Setup & Verified Results

Trained for **200 epochs** on Cloud GPU (`NVIDIA Tesla T4 16 GB` / `NVIDIA L4 24 GB`, FP32, batch size 128, cosine learning rate schedule with 10-epoch warmup) and evaluated on the full CUB-200-2011 GCD split:

| Method | Backbone | Epochs | All ACC (%) | Old ACC (%) | New ACC (%) | H-score (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **CiPR Baseline** *(this repo)* | ViT-B/16 DINO | 200 | `58.50 ± 0.00` | `69.33 ± 0.00` | `53.07 ± 0.00` | `60.12 ± 0.00` |
| **[GESNC (+ GEN & ReAct)](https://github.com/Yato742003/GCD_GESNC)** | Frozen CiPR ViT-B/16 | Post-hoc | **`58.92 ± 0.12`** | **`70.40 ± 0.37`** | **`53.17 ± 0.00`** | **`60.59 ± 0.14`** |

### Dataset Split (CUB-200-2011)

| Parameter | Value |
| :--- | :--- |
| Total classes | `200` |
| Known (Old) classes | `100` (classes `0–99`, 50% labeled in training split) |
| Unknown (New) classes | `100` (classes `100–199`, 100% unlabeled) |
| Training / Test images | `~5,994` / `~5,794` |
| Target clusters $K$ (SNC) | `200` |

---

## Quickstart

```bash
# 1. Provision Python environment & dependencies (run once)
bash setup_env.sh

# 2. Download & verify CUB-200-2011 dataset (run once)
bash download_data.sh

# 3. Launch 200-epoch training inside a persistent tmux session
bash run_train.sh

# Resume automatically from the latest saved checkpoint after VM preemption
bash run_train.sh --resume auto

# Enable automatic checkpoint backup to Google Cloud Storage
bash run_train.sh --gcs_bucket gs://your-bucket/cipr_cub200
```

---

## Repository Structure

```text
Train-cub200/
├── setup_env.sh        # One-shot virtual environment and CUDA dependency installer
├── download_data.sh    # Automated CUB-200-2011 dataset downloader & extractor
├── dataset_cub200.py   # CUB-200 dataset loader and GCD class/sample split logic
├── snc_clustering.py   # Memory-patched Selective Neighbor Clustering (SNC)
├── model_cub200.py     # ViT-B/16 DINO + 256-d projection head wrapper
├── utils_cub200.py     # Hungarian accuracy metrics, logging, and checkpoint manager
├── train_cub200.py     # 200-epoch contrastive training loop
├── eval_cub200.py      # Standalone single-checkpoint and full-curve evaluator
├── run_train.sh        # tmux launcher with auto-resume and optional GCS sync
└── LICENSE             # MIT License
```

---

## Hyperparameters (CiPR Table 1)

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Backbone | `ViT-B/16 DINO` | Pre-trained self-supervised initialization |
| Epochs | `200` | Full training schedule |
| Batch size | `128` | Per GPU (`224×224` bicubic resize) |
| Learning rate | `0.1` | Cosine annealing with `10`-epoch linear warmup |
| Temperature $\tau$ | `0.1` | Contrastive loss temperature |
| Supervised weight $\lambda$ | `0.35` | CiPR supervised vs. unsupervised balance |
| Projection head dim | `256` | L2-normalized projection output |

---

## Standalone Evaluation & Monitoring

```bash
# Attach to live training session
tmux attach -t cipr_cub200

# Evaluate the latest or a specific checkpoint
source ~/venv_cipr/bin/activate
python eval_cub200.py --ckpt ~/cipr_cub200/checkpoints/cub200/final.pth --data_root ~/cipr_cub200/data/CUB_200_2011

# Evaluate all saved checkpoints to plot the learning curve
python eval_cub200.py --ckpt_dir ~/cipr_cub200/checkpoints/cub200 --data_root ~/cipr_cub200/data/CUB_200_2011
```

---

## License

Released under the [MIT License](LICENSE).
