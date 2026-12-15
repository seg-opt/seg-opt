# LuSNAR distillation results

## Table 1. SegFormer-B4 teacher, test mIoU, 512 × 512 input (best per student in bold)

| Student | Group | Method | Seeds | GPUs | Test mIoU | vs. own baseline (pp) |
|:---|:---|:---|---:|---:|---:|---:|
| SegFormer-B0 | Standard | Baseline (supervised) | 1 | 1 | 0.7755 | – |
| SegFormer-B0 | Standard | Vanilla KD | 1 | 1 | 0.7773 | +0.19 |
| SegFormer-B0 | Weighted | Baseline (adaptive weights, no teacher) | 3 | 1 / 2 / 2 | 0.7792 ± 0.0007 | – |
| SegFormer-B0 | Weighted | Adaptive KD, λ = 0 | 3 | 2 | 0.7809 ± 0.0034 | +0.17 |
| SegFormer-B0 | Weighted | Adaptive KD, λ = 0.5 | 3 | 2 | 0.7802 ± 0.0014 | +0.10 |
| SegFormer-B0 | Weighted | Adaptive KD, λ = 1 | 3 | 2 | **0.7810 ± 0.0017** | +0.18 |
| SegFormer-B1 | Standard | Baseline (supervised) | 1 | 1 | 0.7818 | – |
| SegFormer-B1 | Standard | Vanilla KD | 1 | 1 | 0.7807 | −0.11 |
| SegFormer-B1 | Weighted | Baseline (adaptive weights, no teacher) | 3 | 2 | **0.7839 ± 0.0042** | – |
| SegFormer-B1 | Weighted | Adaptive KD, λ = 0 | 3 | 2 | 0.7835 ± 0.0022 | −0.03 |

## Table 2. DINOv3 teacher, SegFormer-B0 student, test mIoU, seed 42 (best per input size in bold)

| Input | Method | KD stride | Test mIoU | vs. baseline (pp) |
|:---|:---|---:|---:|---:|
| 512 × 512 | Baseline (supervised) | – | 0.7755 | – |
| 512 × 512 | Vanilla KD (older config) | 8 | **0.7891** | +1.36 |
| 512 × 512 | Vanilla KD | 8 | 0.7850 | +0.95 |
| 1024 × 1024 | Baseline (supervised) | – | 0.7792 | – |
| 1024 × 1024 | Vanilla KD | 8 | **0.7970** | +1.78 |
| 1024 × 1024 | Vanilla KD | 4 | 0.7821 | +0.29 |
| 1024 × 1024 | Vanilla KD | 1 | 0.7854 | +0.62 |
