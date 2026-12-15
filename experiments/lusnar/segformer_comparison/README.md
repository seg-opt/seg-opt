# LuSNAR SegFormer comparison

Supervised training, vanilla logit KD and full SARD for SegFormer-B0 and B1 with
a shared SegFormer-B4 teacher trained on LuSNAR. All runs use seed 42, 80 epochs,
512 × 512 inputs, one H100 and an effective batch of 16. The splits share no
scenes: Moon_1–7 for training, Moon_8 for validation, Moon_9 for testing.

| Student | Method | Test mIoU |
|---|---|---:|
| SegFormer-B4 (teacher) | Supervised | 0.8129 |
| SegFormer-B0 | Supervised | 0.7755 |
| SegFormer-B0 | Vanilla KD | 0.7773 |
| SegFormer-B0 | SARD | 0.7628 |
| SegFormer-B1 | Supervised | 0.7818 |
| SegFormer-B1 | Vanilla KD | 0.7807 |
| SegFormer-B1 | SARD | 0.7686 |

[Results](../RESULTS.md) compares these runs with adaptive class weighting and
the DINOv3 teacher.

## Configs

The `segformer_*.yaml` files and `references/segformer_b4.yaml` (the teacher)
record the settings used for these runs. Students used batch 8 × accumulation 2;
the teacher used batch 2 × accumulation 8. Use the commands below for new runs.

## Submit

The shared Hydra presets reproduce the settings of the six student runs. From the
repository root on the Eagle login host, with `OUTPUT_PATH` containing
`lusnar/teachers/segformer_b4/seed42`:

```bash
for student in segformer_b0 segformer_b1; do
  scripts/submit dataset=lusnar method=supervised teacher=none student="$student" training.seed=42
  scripts/submit dataset=lusnar method=vanilla teacher=lusnar_segformer_b4 student="$student" training.seed=42
  scripts/submit dataset=lusnar method=sard teacher=lusnar_segformer_b4 student="$student" training.seed=42
done
```

See `experiments/README.md` for launcher options and W&B setup.

`submit.sh`, `run.sbatch` and `teacher.sbatch` are the original launchers for
the YAML configs, kept as a record. They default to W&B offline mode; to rerun
them, first export `WANDB_MODE=online` and `WANDB_ENTITY=ogrodowskijedrzej-put`.
