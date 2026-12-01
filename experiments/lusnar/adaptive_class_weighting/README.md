# LuSNAR adaptive class weighting

This campaign tests per-class loss weights driven by validation IoU on LuSNAR.
After every validation epoch each class weight becomes

```
w_c = clip((1 - λ) · e_c / mean(e) + λ · g_c / mean(g), 0.5, 3.0)
e_c = 1 - IoU_c (student)        g_c = max(0, IoU_c (teacher) - IoU_c (student))
```

`λ` is `class_weighting.teacher_gap` (default 0, student error only). The
teacher's per-class validation IoU is read from the `metrics.json` next to its
checkpoint. See `src/distillation/adaptive.py`.

## Runs

`submit.sh` submits runs 1–9 for each seed in `SEEDS` (default `42 43 44`),
27 experiments in total, each with a smoke job and a full job.

| # | Teacher | Student | Method | Purpose |
|---:|---|---|---|---|
| 1 | SegFormer-B4 | SegFormer-B0 | `adaptive`, λ = 0 | adaptive KD |
| 2 | SegFormer-B4 | SegFormer-B1 | `adaptive`, λ = 0 | adaptive KD |
| 3 | — | SegFormer-B0 | `adaptive_supervised` | weights without a teacher |
| 4 | — | SegFormer-B1 | `adaptive_supervised` | weights without a teacher |
| 5 | — | SegFormer-B4 | `adaptive_supervised`, 2 GPUs | weights without a teacher |
| 6 | SegFormer-B4 | SegFormer-B0 | `adaptive`, λ = 0.5 | error and teacher gap mixed |
| 7 | SegFormer-B4 | SegFormer-B0 | `adaptive`, λ = 1 | teacher gap only |
| 8 | — | SegFormer-B0 | `inverse_frequency` | control: constant inverse pixel-frequency weights |
| 9 | — | SegFormer-B0 | `fixed_weights` | control: constant weights from the B0 baseline |

`submit_references.sh` adds seeds 43 and 44 to the reference runs, which so
far exist only for seed 42: supervised and vanilla KD for SegFormer-B0 and B1
(8 experiments).

All runs use the shared defaults: 80 epochs, 512 × 512, AdamW with learning
rates 6e-4 (head) and 6e-5 (backbone), and the Moon_1–7 / Moon_8 / Moon_9
scene split. SegFormer-B0/B1 use one GPU with batch 8 × accumulation 2.
SegFormer-B4 (run 5) uses two GPUs with batch 8 each and no accumulation, still
16 images per optimizer step: about 8 h instead of 25 h on one GPU at 2 × 8.
Its BatchNorm statistics are synchronized across the two GPUs, so it is close
to, but not bit-for-bit comparable with, the single-GPU 2 × 8 teacher run.

Run 9's weights, `[0.5, 1.55, 2.12, 1.14, 0.5]` for regolith, crater, rock,
mountain and sky, are the λ = 0 formula applied once to the SegFormer-B0
baseline's validation IoU. If run 9 matches run 3, updating the weights every
epoch is not what helps.

## Validation IoU drives the weights

The weights come from validation (Moon_8), where the class ranking differs
from the test set (Moon_9). Rock, not crater, is the weakest validation class:

| Class | B0 val IoU | B4 val IoU | B0 test IoU | B0 weight, λ = 0 | λ = 0.5 | λ = 1 |
|---|---:|---:|---:|---:|---:|---:|
| regolith | 0.988 | 0.990 | 0.971 | 0.50 | 0.50 | 0.50 |
| crater | 0.823 | 0.852 | 0.397 | 1.55 | 1.56 | 1.58 |
| rock | 0.757 | 0.781 | 0.728 | 2.12 | 1.71 | 1.30 |
| mountain | 0.870 | 0.903 | 0.796 | 1.14 | 1.43 | 1.73 |
| sky | 0.990 | 0.994 | 0.986 | 0.50 | 0.50 | 0.50 |

## Reference results (test mIoU, seed 42)

From `lusnar-segformer-20261120T094153Z`:

| Student | Supervised | Vanilla KD | SARD |
|---|---:|---:|---:|
| SegFormer-B4 | 0.8129 | — | — |
| SegFormer-B1 | 0.7818 | 0.7807 | 0.7686 |
| SegFormer-B0 | 0.7755 | 0.7773 | 0.7628 |

## Teacher

`teacher=lusnar_segformer_b4` reuses the supervised SegFormer-B4 from that
campaign. `OUTPUT_PATH` must contain
`lusnar/teachers/segformer_b4/seed42/checkpoints/best.ckpt` and the
`metrics.json` beside `checkpoints/`. On Eagle they are in
`$HOME/pl1200-01/project_data/maksymilian-norkiewicz/seg-opt-runs/lusnar-segformer-20261120T094153Z/results`.

## Submit

From the repository root on the Eagle login host:

```bash
export OUTPUT_PATH="$HOME/pl1200-01/project_data/maksymilian-norkiewicz/seg-opt-runs/lusnar-segformer-20261120T094153Z/results"
bash experiments/lusnar/adaptive_class_weighting/submit.sh
bash experiments/lusnar/adaptive_class_weighting/submit_references.sh
```

Set `SEEDS="42"` to submit one seed first. Extra arguments are passed to every
submission.

## What to compare

- Test mIoU against the reference table, as mean ± std over seeds.
- Per-class IoU, especially rock, crater and mountain.
- The `train/class_weight_<class>` curves in W&B.
- Run 1 against run 3: the effect of the teacher on top of the weights.
- Runs 1, 6 and 7: the effect of λ. Choose λ by validation, not test, mIoU.
- Runs 3, 8 and 9: adaptive weights against constant ones.
