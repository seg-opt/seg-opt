#!/usr/bin/env bash
# Extra seeds for the reference runs this campaign compares against: the
# supervised and vanilla-KD SegFormer-B0/B1 runs exist only for seed 42.
# Run from the repository root on the Eagle login host:
#   OUTPUT_PATH=/path/with/lusnar/teachers bash experiments/lusnar/adaptive_class_weighting/submit_references.sh
set -euo pipefail

: "${OUTPUT_PATH:?set OUTPUT_PATH to a writable results root containing lusnar/teachers/segformer_b4/seed42}"
export OUTPUT_PATH
if [[ ! -f "$OUTPUT_PATH/lusnar/teachers/segformer_b4/seed42/checkpoints/best.ckpt" ]]; then
  echo "error: LuSNAR SegFormer-B4 teacher checkpoint not found under $OUTPUT_PATH" >&2
  exit 1
fi

read -r -a seeds <<< "${SEEDS:-43 44}"
for seed in "${seeds[@]}"; do
  for student in segformer_b0 segformer_b1; do
    scripts/submit dataset=lusnar method=supervised teacher=none student="$student" \
      training.seed="$seed" "$@"
    scripts/submit dataset=lusnar method=vanilla teacher=lusnar_segformer_b4 student="$student" \
      training.seed="$seed" "$@"
  done
done
