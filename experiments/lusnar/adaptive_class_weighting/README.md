# LuSNAR adaptive class weighting

This campaign tests validation-adaptive per-class loss weights on LuSNAR. After
every validation epoch, each class weight becomes `(1 - IoU) ** gamma`,
normalized to mean 1, clipped to `[0.5, 3.0]` and blended 50/50 with the
previous weight. Poorly segmented classes, mainly crater and rock, therefore
get more weight. See `src/distillation/adaptive.py`.

| # | Teacher | Student | Method | Batch × accumulation |
|---:|---|---|---|---|
| 1 | SegFormer-B4 | SegFormer-B0 | `adaptive` (KD + weighted CE/Dice) | 8 × 2 |
| 2 | SegFormer-B4 | SegFormer-B1 | `adaptive` (KD + weighted CE/Dice) | 8 × 2 |
| 3 | — | SegFormer-B0 | `adaptive_supervised` (weighted CE/Dice) | 8 × 2 |
| 4 | — | SegFormer-B1 | `adaptive_supervised` (weighted CE/Dice) | 8 × 2 |
| 5 | — | SegFormer-B4 | `adaptive_supervised` (weighted CE/Dice) | 2 × 8 |

All runs use the shared defaults: 80 epochs, 512 × 512, AdamW with learning
rates 6e-4 (head) and 6e-5 (backbone), the Moon_1–7 / Moon_8 / Moon_9 scene
split, and seed 42 unless `SEEDS` says otherwise. The batch settings match the
earlier LuSNAR runs, so results compare directly with them:

| Student | Supervised | Vanilla KD | SARD |
|---|---:|---:|---:|
| SegFormer-B4 | 0.8129 | — | — |
| SegFormer-B1 | 0.7818 | 0.7807 | 0.7686 |
| SegFormer-B0 | 0.7755 | 0.7773 | 0.7628 |

Test mIoU, seed 42, from `lusnar-segformer-20261120T094153Z`.

## Teacher

`teacher=lusnar_segformer_b4` reuses the supervised SegFormer-B4 from that
campaign. `OUTPUT_PATH` must contain
`lusnar/teachers/segformer_b4/seed42/checkpoints/best.ckpt`. On Eagle it is in
`$HOME/pl1200-01/project_data/maksymilian-norkiewicz/seg-opt-runs/lusnar-segformer-20261120T094153Z/results`.

## Submit

From the repository root on the Eagle login host:

```bash
OUTPUT_PATH="$HOME/pl1200-01/project_data/maksymilian-norkiewicz/seg-opt-runs/lusnar-segformer-20261120T094153Z/results" \
  bash experiments/lusnar/adaptive_class_weighting/submit.sh
```

Each experiment gets a smoke job and a full job, as with `scripts/submit`.
Set `SEEDS="42 43 44"` for more seeds. Extra arguments are passed to every
submission, for example `class_weighting.gamma=2.0`.

## What to compare

- Test mIoU against the table above.
- Crater and rock IoU, the classes the weights should help.
- The `train/class_weight_<class>` curves in W&B.
- `adaptive` against `adaptive_supervised` for the same student, which
  separates the effect of the teacher from the effect of the class weights.
