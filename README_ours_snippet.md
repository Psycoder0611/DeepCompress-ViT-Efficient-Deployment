## DATA 255 Group 6: efficient deployment of DeepCompress-ViT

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

