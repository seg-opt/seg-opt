---
name: run-experiment-wandb
description: Submit seg-opt training, distillation or evaluation experiments on the Eagle Slurm cluster so their full runs log online to the team's W&B project. Use whenever launching, relaunching or debugging experiments on Eagle, or when runs are missing from W&B.
---

# Run an experiment that logs to W&B

Every experiment goes through `scripts/submit`. It submits a smoke job (W&B
offline, never visible in W&B) and, after the smoke job succeeds, a full job
with W&B **online**. Only the full job appears in W&B, and only if the cluster
is logged in and the team entity is set.

## 1. One-time setup on the login host

Connect with `scripts/connect_to_cluster.sh`.

**`uv`.** `scripts/submit` composes configs with `uv`. Check with
`~/.local/bin/uv --version`. If it is missing, install the official binary
release (pip on the login host's Python 3.9 is broken):

```bash
tmp=$(mktemp -d) && cd "$tmp"
url=https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz
curl -fsSLO "$url" && curl -fsSLO "$url.sha256" && sha256sum -c uv-*.tar.gz.sha256
tar xzf uv-*.tar.gz && mkdir -p ~/.local/bin && install -m 755 uv-*/uv uv-*/uvx ~/.local/bin/
cd && rm -rf "$tmp"
```

**W&B login.** The person who owns the account must do this themselves.
Never ask for, print, store or commit an API key. The login host has no
container runtime (`singularity`/`apptainer` exist only on compute nodes), so
write the key straight into `~/.netrc`, which every job's container reads.
The prompt does not echo the key:

```bash
read -rsp "W&B API key (https://wandb.ai/authorize): " key && echo &&
  printf 'machine api.wandb.ai\n  login user\n  password %s\n' "$key" >> ~/.netrc &&
  chmod 600 ~/.netrc && unset key
```

Then check the login from a short CPU job, which can run the container:

```bash
image=$HOME/pl1200-01/project_data/containers/seg-opt/development/current.sif
srun --account=pl1200-01 --partition=proxima-cpu --cpus-per-task=1 --mem=2G --time=00:05:00 \
  bash -c 'R=$(command -v singularity || command -v apptainer)
           "$R" exec "$0" python -c "import wandb; print(wandb.Api().viewer.username)"' "$image"
```

It must print the account's username. The account must also
be a member of the `ogrodowskijedrzej-put` team: check that
https://wandb.ai/ogrodowskijedrzej-put opens for it. If either check fails,
stop: full jobs would fail or log to the wrong account.

## 2. Submit

Use a dedicated checkout per campaign and leave it untouched until every job
finishes. `OUTPUT_PATH` must be writable and contain any teacher checkpoint
the experiment reads.

```bash
cd /path/to/campaign/checkout
export PATH=$HOME/.local/bin:$PATH
export WANDB_ENTITY=ogrodowskijedrzej-put     # team account; without it runs go to a personal account
export OUTPUT_PATH=/path/to/writable/results

scripts/submit \
  dataset=lunar method=vanilla teacher=lunar_segformer_b4 student=segformer_b2 \
  training.seed=43
```

Named campaigns may have a wrapper script under `experiments/`; run it the
same way, after the exports above. Options for `scripts/submit` (`--full-only`, `--after-job ID`, ...) go
**before** the Hydra overrides.

Never use `--disable-wandb` for a real experiment. It is only for local or
debugging runs whose results nobody will compare.

## 3. Verify it reached W&B

Do not report an experiment as running until this check passes.

1. The smoke job finishes as `COMPLETED` within a few minutes:
   `sacct -j <smoke_id> -X --format=JobID,State,Elapsed`.
2. The full job is `RUNNING` for more than a minute, not `FAILED`:
   `sacct -j <train_id> -X --format=JobID,State,Elapsed`.
3. The full job's logs show a run URL under the team entity (W&B usually
   writes it to the `.err` file):
   `grep -h -m1 "wandb.ai/ogrodowskijedrzej-put" <results>/experiments/hydra.*/train-<train_id>.{out,err}`.

Runs land in project `seg-opt-<dataset>` (for example `seg-opt-lunar`), group
`<dataset>_<method>`, with tags for dataset, method, student, teacher and run
kind. See "W&B run organization" in `experiments/README.md`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Full job `FAILED` after ~30 s, log ends with `No API key configured` | No W&B login on the cluster | Do the W&B login in step 1, then resubmit with `--full-only` (the smoke job already passed) |
| Run URL points to a personal account | `WANDB_ENTITY` not exported before submitting | Export it and resubmit; move or delete the stray run in W&B |
| `uv: command not found` | `~/.local/bin` not on `PATH` | `export PATH=$HOME/.local/bin:$PATH` |
| Only smoke runs exist, nothing in W&B | Smoke runs are always offline | Check the full job (step 3) |
| Teacher checkpoint not found | `OUTPUT_PATH` lacks the teacher | Point `OUTPUT_PATH` at the results root that holds it |
