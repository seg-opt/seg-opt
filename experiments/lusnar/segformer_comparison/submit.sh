#!/usr/bin/env bash
set -euo pipefail

: "${IMAGE_PATH:?Set IMAGE_PATH to the development SIF.}"
: "${DATA_PATH:?Set DATA_PATH to the datasets directory containing lusnar/.}"

experiment_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo_dir=$(cd -- "$experiment_dir/../../.." && pwd)
cd "$repo_dir"
output_path=${OUTPUT_PATH:-$repo_dir/results}
teacher="$output_path/lusnar/teachers/segformer_b4/seed42/checkpoints/best.ckpt"
[[ -f $IMAGE_PATH ]] || { echo "Image not found: $IMAGE_PATH" >&2; exit 1; }
[[ -d $DATA_PATH/lusnar/scenes ]] || { echo "LuSNAR scenes not found: $DATA_PATH/lusnar/scenes" >&2; exit 1; }
mkdir -p results

# Baselines do not need a teacher and can start immediately on separate GPUs.
baseline_smoke=$(sbatch --parsable --array=4-5%2 --time=01:00:00 \
    --export=ALL,LUSNAR_RUN_MODE=smoke "$experiment_dir/run.sbatch")
baseline_smoke=${baseline_smoke%%;*}
baseline_full=$(sbatch --parsable --array=4-5%2 --kill-on-invalid-dep=yes \
    --dependency="afterok:$baseline_smoke" \
    --export=ALL,LUSNAR_RUN_MODE=full "$experiment_dir/run.sbatch")
printf 'Baseline smoke array: %s\nBaseline full array: %s\n' "$baseline_smoke" "$baseline_full"

teacher_dependency=()
if [[ ! -r $teacher ]]; then
    teacher_smoke=$(sbatch --parsable --time=01:00:00 \
        --export=ALL,LUSNAR_RUN_MODE=smoke "$experiment_dir/teacher.sbatch")
    teacher_smoke=${teacher_smoke%%;*}
    teacher_full=$(sbatch --parsable --kill-on-invalid-dep=yes \
        --dependency="afterok:$teacher_smoke" \
        --export=ALL,LUSNAR_RUN_MODE=full "$experiment_dir/teacher.sbatch")
    teacher_full=${teacher_full%%;*}
    printf 'Teacher smoke: %s\nTeacher full: %s\n' "$teacher_smoke" "$teacher_full"
    teacher_dependency=(--dependency="afterok:$teacher_full" --kill-on-invalid-dep=yes)
fi
kd_smoke=$(sbatch --parsable --array=0-3%4 --time=01:00:00 \
    "${teacher_dependency[@]}" \
    --export=ALL,LUSNAR_RUN_MODE=smoke "$experiment_dir/run.sbatch")
kd_smoke=${kd_smoke%%;*}
kd_full=$(sbatch --parsable --array=0-3%4 --kill-on-invalid-dep=yes \
    --dependency="afterok:$kd_smoke" \
    --export=ALL,LUSNAR_RUN_MODE=full "$experiment_dir/run.sbatch")
printf 'Distillation smoke array: %s\nDistillation full array: %s\n' "$kd_smoke" "$kd_full"
