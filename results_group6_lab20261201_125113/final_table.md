| Device | Model | Accuracy (%) | Latency b1 (ms/img) | Throughput b32 (img/s) | Weights in memory (MB) | Peak memory b32 (MB) | Packed size (MB) | GFLOPs (approx total) | GFLOPs saved |
|---|---|---|---|---|---|---|---|---|---|
| GPU | Dense DeiT-S | 97.29 | 3.23 | 2710.0 | 82.7 | 220.6 | 82.66 (32-bit) | 9.20 | 0.00 |
| GPU | Paper (rank 277) | 96.73 | 4.68 | 2336.4 | 79.6 | 219.4 | 5.27 | 8.88 | 0.32 |
| GPU | Pilot A (256/160/256/256) | 96.06 | 4.62 | 2659.6 | 70.3 | 212.1 | 4.69 | 7.92 | 1.28 |
| GPU | Pilot B (192 all) | 94.58 | 4.58 | 2949.9 | 55.7 | 203.4 | 3.83 | 6.41 | 2.79 |

Machine:
Date: Tue Dec  1 12:51:13 2026
Computer: ADS-R15-838-03
OS: Windows-11-10.0.26200-SP0
CPU: AMD64 Family 25 Model 97 Stepping 2, AuthenticAMD
Python: 3.12.10
PyTorch: 2.5.1+cu121 (CUDA 12.1)
timm: 1.0.31
GPU: NVIDIA GeForce RTX 4090, 24.0 GB

Accuracy: from Trapti's training (CIFAR-10). Pilot B is below the 95.3% floor.
