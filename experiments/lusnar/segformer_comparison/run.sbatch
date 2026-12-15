#!/usr/bin/env bash
# Exactly six student runs; the trained B4 teacher is a prerequisite.
#SBATCH --job-name=lusnar-segformer
#SBATCH --account=pl1200-01
#SBATCH --partition=proxima
#SBATCH --constraint=h100
#SBATCH --array=0-5%6
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=results/slurm-%x-%A_%a.out
#SBATCH --error=results/slurm-%x-%A_%a.err

set -euo pipefail

configs=(
    segformer_b0_logit_kd
    segformer_b1_logit_kd
    segformer_b0_sard
    segformer_b1_sard
    segformer_b0_baseline
    segformer_b1_baseline
)
task=${SLURM_ARRAY_TASK_ID:?Run this script as a SLURM array.}
if [[ ! $task =~ ^[0-5]$ ]]; then
    echo "Unexpected array task: $task" >&2
    exit 2
fi
name=${configs[$task]}
args=(--config "experiments/lusnar/segformer_comparison/$name.yaml" --devices 1)
case "${LUSNAR_RUN_MODE:-full}" in
    full) ;;
    smoke)
        args+=(--fast-dev-run --offline --output-dir
            "results/lusnar/segformer_comparison/smoke/$SLURM_ARRAY_JOB_ID/$name")
        ;;
    *) echo "LUSNAR_RUN_MODE must be full or smoke" >&2; exit 2 ;;
esac

export WANDB_PROJECT="${WANDB_PROJECT:-seg-opt-lusnar}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-segformer-comparison-80e-seed42}"
export WANDB_MODE="${WANDB_MODE:-offline}"
exec bash scripts/train.sbatch python -m scripts.train "${args[@]}"
