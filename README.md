# DATA 255 Group 6: Making DeepCompress-ViT faster with per-layer ranks

Fork of DeepCompress-ViT (CVPR 2025). Everything we added is in `ours/` (see `ours/README.md`) plus per-layer-type rank and CIFAR-10 support in `main.py` and `src/`.
Goal: keep CIFAR-10 accuracy within 1-2% of the uncompressed 97.29%, and improve and measure memory and speed.

## Dataset

**CIFAR-10** (Krizhevsky, 2009) is the only dataset we used for training and evaluation.

| Item | Detail |
| --- | --- |
| Task | Image classification, 10 classes |
| Size | 50,000 training and 10,000 test images (32x32 color) |
| Model input | Images resized to 224x224, as DeiT-S expects |
| Source | https://www.cs.toronto.edu/~kriz/cifar.html |
| Location | `./data/cifar10` (`--data_root`) |

The data is not stored in this repository because of its size. It downloads automatically on first run (`torchvision.datasets.CIFAR10(..., download=True)`). Accuracy is top-1 on the 10,000-image test set.

## Final results

DeiT-S on CIFAR-10. Dense teacher: 97.29%. Single runs; GPU nondeterminism moves accuracy by about 0.2 points, and speed gaps under about 3% are noise.

| Model | Ranks (qkv/proj/fc1/fc2) | Acc. (%) | Packed size (MB) | GPU img/s (RTX 4090, b32) | CPU img/s (MacBook, b32) |
|---|---|---|---|---|---|
| Dense DeiT-S | - | 97.29 | 82.66 | 2710 | 81.6 |
| Paper setting | 277 / 277 / 277 / 277 | 96.73 | 5.27 | 2336 | 83.1 |
| **Ours, Pilot A** | 256 / 160 / 256 / 256 | 96.06 | 4.69 | 2660 | 87.5 |
| Ours, Pilot B | 192 / 192 / 192 / 192 | 94.58 | 3.83 | 2950 | 106.1 |

Full tables, logs, GFLOPs and packed-size summaries: `results_group6_lab20261201_125113/` (GPU run) and `ours/results/benchmark.csv` (CPU runs).

Summary: Pilot A is 17.6x smaller than dense, 11% smaller than the paper's rank and about 14% faster on GPU and 5% faster on CPU than it. It is not faster than dense on GPU. Not tested: real edge hardware, repeat runs, an equal-size uniform-rank model.

## What we changed

- `ours/breakeven.py`: break-even rank per layer type (qkv 288, proj 192, fc1/fc2 307); the paper's single rank 277 makes proj do 44% more work than dense.
- `ours/factorized.py`: runs the compressed layer directly as `(X.Z).D`, never rebuilding the dense weight.
- `main.py`: `--rank_qkv/--rank_proj/--rank_fc1/--rank_fc2` for per-type ranks and `--dataset cifar10`.
- `ours/benchmark.py`: latency, throughput and memory at batch sizes 1, 4 and 32.

## Model checkpoints

Trained checkpoints are about 750-820 MB each, too big for GitHub. Download: <PASTE GOOGLE DRIVE LINK HERE>. Put them under `saved_models/` as listed in `ours/README.md`.

---

# DeepCompress-ViT (CVPR 2025)
Code for DeepCompress-ViT: Rethinking Model Compression to Enhance Efficiency of Vision Transformers at the Edge
 

## Requirements
- Python 3.8.19  
- PyTorch 2.3.1
- torchvision 0.18.1
- timm 1.0.7

Install dependencies:
```bash
pip install -r requirements.txt
```

### 1. Training

```bash
# Train a compressed DeiT-Small backbone (rank 277)
python main.py \
  --model_name deit_small_patch16_224 \
  --batch_size 256 \
  --epochs 275 \
  --eval_interval 20000 \
  --mixed_precision \
  --device cuda:0 \
  --base_dir small_rank_277 \
  --distillation_weight 3000 \
  --initial_iters 1000 \
  --finetune_other_params \
  --rank 277 \
  --distilled_model

# Train a compressed DeiT-Base backbone (rank 502)
python main.py \
  --model_name deit_base_patch16_224 \
  --batch_size 256 \
  --epochs 275 \
  --eval_interval 20000 \
  --mixed_precision \
  --device cuda:0 \
  --base_dir base_rank_502 \
  --distillation_weight 3000 \
  --initial_iters 1000 \
  --finetune_other_params \
  --rank 502 \
  --distilled_model
```

### 2. Download Pre-trained Weights

Download our compressed checkpoints from Google Drive:

- [DeiT-Small (rank 277)](https://drive.google.com/file/d/1-aj_Jnam_fJboS957wdvxEMylIo-Oip8/view?usp=drive_link)
- [DeiT-Base (rank 502)](https://drive.google.com/file/d/1zh3Q4aTB_sVMros2ilZd02kEq8RboNCh/view?usp=drive_link)

The files should be placed in the following directory structure:
```
saved_models/
├── small_rank_277/
│   └── deit_small_patch16_224.pth
└── base_rank_502/
    └── deit_base_patch16_224.pth
```

### 3. Inference

```bash
# Inference with small model
python inference.py \
  --model_name deit_small_patch16_224 \
  --batch_size 256 \
  --device cuda:0 \
  --rank 277 \
  --mixed_precision \
  --state_path saved_models/small_rank_277/deit_small_patch16_224.pth

# Inference with base model
python inference.py \
  --model_name deit_base_patch16_224 \
  --batch_size 256 \
  --device cuda:0 \
  --rank 502 \
  --mixed_precision \
  --state_path saved_models/base_rank_502/deit_base_patch16_224.pth
```

### 4. Optional CIFAR-10 Evaluation

Evaluate our models on the CIFAR-10 dataset (resized to 224x224) using our pre-trained checkpoints.

**Download Pre-trained Models:**

- [DeiT-Small (uncompressed, 97.29% Top-1 Acc)](https://drive.google.com/file/d/1xuKle-QN-AUhK4oeRrobFNL0OElQhL9j/view?usp=sharing)
- [DeepCompress-ViT-DeiT-S (compressed rank 277, 96.73% Top-1 Acc)](https://drive.google.com/file/d/1c9q6AH3Nr90ALtQOq9Lt8u1Rv8Zld2r1/view?usp=sharing)

**Directory Structure:**

```
saved_models/
├── small_rank_277_cifar10/
│   └── deit_small_patch16_224.pth
└── deit_small_cifar10_best.pth
```

**Run Evaluation:**

```bash
# Evaluate compressed DeiT-Small on CIFAR-10
python inference.py \
  --model_name deit_small_patch16_224 \
  --batch_size 256 \
  --device cuda:0 \
  --rank 277 \
  --mixed_precision \
  --state_path saved_models/small_rank_277_cifar10/deit_small_patch16_224.pth \
  --dataset cifar10
```