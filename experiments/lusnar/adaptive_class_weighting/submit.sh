#!/usr/bin/env bash
# Submit the LuSNAR adaptive class-weighting campaign (see README.md).
# Run from the repository root on the Eagle login host:
#   OUTPUT_PATH=/path/with/lusnar/teachers bash experiments/lusnar/adaptive_class_weighting/submit.sh
set -euo pipefail

: "${OUTPUT_PATH:?set OUTPUT_PATH to a writable results root containing lusnar/teachers/segformer_b4/seed42/checkpoints/best.ckpt}"
export OUTPUT_PATH
teacher_checkpoint="$OUTPUT_PATH/lusnar/teachers/segformer_b4/seed42/checkpoints/best.ckpt"
if [[ ! -f "$teacher_checkpoint" ]]; then
  echo "error: LuSNAR SegFormer-B4 teacher not found at $teacher_checkpoint" >&2
  exit 1
fi

read -r -a seeds <<< "${SEEDS:-42}"
# SegFormer-B4 matches its supervised teacher run: batch 2 x accumulation 8.
b4_batch=(training.batch_size=2 training.accumulate_grad_batches=8)

for seed in "${seeds[@]}"; do
  # Adaptive KD: SegFormer-B4 teacher -> SegFormer-B0 / B1 students.
  for student in segformer_b0 segformer_b1; do
    scripts/submit dataset=lusnar method=adaptive teacher=lusnar_segformer_b4 \
      student="$student" training.seed="$seed" "$@"
  done
  # Adaptive class weighting without a teacher.
  for student in segformer_b0 segformer_b1; do
    scripts/submit dataset=lusnar method=adaptive_supervised teacher=none \
      student="$student" training.seed="$seed" "$@"
  done
  scripts/submit dataset=lusnar method=adaptive_supervised teacher=none \
    student=segformer_b4 "${b4_batch[@]}" training.seed="$seed" "$@"
done
