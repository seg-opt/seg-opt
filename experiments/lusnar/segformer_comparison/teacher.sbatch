#!/usr/bin/env bash
#SBATCH --job-name=lusnar-b4-teacher
#SBATCH --account=pl1200-01
#SBATCH --partition=proxima
#SBATCH --constraint=h100
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=3-00:00:00
#SBATCH --output=results/slurm-%x-%j.out
#SBATCH --error=results/slurm-%x-%j.err

set -euo pipefail
args=(--config experiments/lusnar/segformer_comparison/references/segformer_b4.yaml --devices 1)
case "${LUSNAR_RUN_MODE:-full}" in
    full) ;;
    smoke)
        args+=(--fast-dev-run --offline --output-dir
            "results/lusnar/teachers/segformer_b4/smoke/$SLURM_JOB_ID")
        ;;
    *) echo "LUSNAR_RUN_MODE must be full or smoke" >&2; exit 2 ;;
esac
export WANDB_PROJECT="${WANDB_PROJECT:-seg-opt-lusnar}"
export WANDB_RUN_GROUP="${WANDB_RUN_GROUP:-segformer-comparison-80e-seed42}"
export WANDB_MODE="${WANDB_MODE:-offline}"
exec bash scripts/train.sbatch python -m scripts.train "${args[@]}"
