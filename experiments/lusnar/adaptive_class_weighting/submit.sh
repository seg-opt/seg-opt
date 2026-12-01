#!/usr/bin/env bash
# Submit the LuSNAR adaptive class-weighting campaign (see README.md).
# Run from the repository root on the Eagle login host:
#   OUTPUT_PATH=/path/with/lusnar/teachers bash experiments/lusnar/adaptive_class_weighting/submit.sh
set -euo pipefail

: "${OUTPUT_PATH:?set OUTPUT_PATH to a writable results root containing lusnar/teachers/segformer_b4/seed42}"
export OUTPUT_PATH
teacher_dir="$OUTPUT_PATH/lusnar/teachers/segformer_b4/seed42"
for file in checkpoints/best.ckpt metrics.json; do
  if [[ ! -f "$teacher_dir/$file" ]]; then
    echo "error: LuSNAR SegFormer-B4 teacher file not found: $teacher_dir/$file" >&2
    exit 1
  fi
done

read -r -a seeds <<< "${SEEDS:-42 43 44}"
# SegFormer-B4 trains on 2 GPUs with batch 8 each (2 x 8 x 1 = 16 images per
# optimizer step), about 3x faster than one GPU at batch 2 x accumulation 8.
b4_batch=(training.devices=2 training.batch_size=8 training.accumulate_grad_batches=1)
# Run 9: Option C weights from the SegFormer-B0 baseline's validation IoU
# (regolith, crater, rock, mountain, sky), kept fixed for the whole run.
b0_fixed_weights="class_weighting.weights=[0.5,1.55,2.12,1.14,0.5]"

submit() { scripts/submit dataset=lusnar "$@" "${extra[@]}"; }
extra=("$@")

for seed in "${seeds[@]}"; do
  # 1-2: adaptive KD, SegFormer-B4 teacher, student error only (lambda = 0).
  for student in segformer_b0 segformer_b1; do
    submit method=adaptive teacher=lusnar_segformer_b4 student="$student" training.seed="$seed"
  done
  # 3-5: adaptive class weighting without a teacher.
  for student in segformer_b0 segformer_b1; do
    submit method=adaptive_supervised teacher=none student="$student" training.seed="$seed"
  done
  submit method=adaptive_supervised teacher=none student=segformer_b4 "${b4_batch[@]}" \
    training.seed="$seed"
  # 6-7: teacher-gap ablation on SegFormer-B0 (lambda = 0 is run 1).
  for gap in 0.5 1.0; do
    submit method=adaptive teacher=lusnar_segformer_b4 student=segformer_b0 \
      class_weighting.teacher_gap="$gap" training.seed="$seed"
  done
  # 8-9: constant-weight controls on SegFormer-B0.
  submit method=inverse_frequency teacher=none student=segformer_b0 training.seed="$seed"
  submit method=fixed_weights teacher=none student=segformer_b0 "$b0_fixed_weights" \
    training.seed="$seed"
done
