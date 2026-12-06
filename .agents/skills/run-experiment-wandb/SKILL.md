---
name: run-experiment-wandb
description: Submit seg-opt training or distillation experiments on the Eagle Slurm cluster so their full runs log online to the team's W&B project. Use whenever launching, relaunching or debugging experiments on Eagle, or when runs are missing from W&B.
---

# Run an experiment that logs to W&B

Every experiment goes through `scripts/submit`. It submits a smoke job and,
after the smoke job succeeds, a full job:

- the smoke job runs with `WANDB_MODE=offline` and never appears in W&B;
- the full job runs with `WANDB_MODE=online` and appears in W&B, but only if
  the cluster account is logged in to W&B (step 1) and `WANDB_ENTITY` is
  exported (step 2).

Without the login, the full job fails within about 30 seconds with
`No API key configured`, even though the smoke job passed.

## 1. One-time setup

Connect to the Eagle login host over SSH (`ssh eagle` or
`scripts/connect_to_cluster.sh`).

### `uv`

`scripts/submit` composes configs with `uv`. Check with
`~/.local/bin/uv --version`. If it is missing, install the official binary
release (pip on the login host's Python 3.9 is broken):

```bash
tmp=$(mktemp -d) && cd "$tmp"
url=https://github.com/astral-sh/uv/releases/download/0.13.7/uv-x86_64-unknown-linux-gnu.tar.gz
curl -fsSLO "$url" && curl -fsSLO "$url.sha256" && sha256sum -c uv-*.tar.gz.sha256
tar xzf uv-*.tar.gz && mkdir -p ~/.local/bin && install -m 755 uv-*/uv uv-*/uvx ~/.local/bin/
cd && rm -rf "$tmp"
```

### W&B login

Jobs authenticate with the key in `~/.netrc` on the cluster. They never read
it from an env file. Check whether the login already exists:

```bash
grep -qs api.wandb.ai ~/.netrc && echo "W&B login present" || echo "no W&B login"
```

Rules for the API key:

- Each person uses the key of their own W&B account, never a teammate's.
  Create one at https://wandb.ai/authorize (or User settings → API keys).
- Never print a key, paste it into chat, or put it in the repository.
- An agent logs in for the user only when the user asks it to, and only with
  option B below.

Singularity is **not installed on the login host**, only on compute nodes, so
every container command below runs through a short CPU job:

```bash
image=$HOME/pl1200-01/project_data/containers/seg-opt/development/current.sif
cpu=(srun --account=pl1200-01 --partition=proxima-cpu --cpus-per-task=1 --mem=2G --time=00:05:00)
```

**Option A, interactive** (run on the login host; paste the key when asked;
nothing shows on screen while you paste):

```bash
"${cpu[@]}" --pty singularity exec "$image" wandb login
```

**Option B, from the user's own computer**, when the key is in the
git-ignored `.env` at the repository root as `WANDB_API_KEY`. Run it in Git
Bash or a Linux shell from the repository root. It copies the key to the
cluster without displaying it, and refuses if `~/.netrc` already has a W&B
entry. `.env` also holds a multi-line `SSH_KEY`: never `cat`, `grep` or
otherwise display `.env`; read only the `WANDB_API_KEY` line, as here.

```bash
sed -n 's/^WANDB_API_KEY=//p' .env | tr -d '\r"'"'" | ssh eagle '
  umask 077; read -r key; [ -n "$key" ] || { echo "no key read" >&2; exit 1; }
  if grep -qs "api.wandb.ai" ~/.netrc; then echo "~/.netrc already has a W&B entry" >&2; exit 1; fi
  printf "machine api.wandb.ai\n  login user\n  password %s\n" "$key" >> ~/.netrc
  chmod 600 ~/.netrc'
```

To replace an existing key, use option A with `wandb login --relogin`.

**Check the login** on the login host:

```bash
"${cpu[@]}" singularity exec "$image" \
  python -c "import wandb; print('RESULT', wandb.Api().viewer.username)" 2>&1 | grep RESULT
```

It must print the account's username. Messages about `/cache` being a
read-only file system come from running the container without the job's
mounts and can be ignored. The account must also be a member of the
`ogrodowskijedrzej-put` team: check that https://wandb.ai/ogrodowskijedrzej-put
opens for it. If either check fails, stop: full jobs would fail or log to the
wrong account.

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

Options for `scripts/submit` (`--full-only`, `--after-job ID`, `--smoke-only`,
...) go **before** the Hydra overrides. To rerun only the full job after its
smoke job passed, for example after fixing the login, repeat the same
overrides with `--full-only`. Each earlier job saved its resolved config in
its results directory.

Named campaigns may have a wrapper script under `experiments/`. Run it after
the exports above, but first check that it calls `scripts/submit`. A wrapper
that calls `sbatch` on its own job script does not get online mode from the
launcher and may default to `WANDB_MODE=offline`: its full runs then finish
but never reach W&B.

`--evaluate CHECKPOINT` submits a single job with no smoke stage, and
evaluation does not log to W&B. Step 3 does not apply to it; check its
results directory instead.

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
   `grep -h -m1 "wandb.ai/ogrodowskijedrzej-put" $OUTPUT_PATH/experiments/hydra.*/train-<train_id>.{out,err}`.

Runs land in project `seg-opt-<dataset>` (for example `seg-opt-lunar`), group
`<dataset>_<method>`, with tags for dataset, method, student, teacher and run
kind. See "W&B run organization" in `experiments/README.md`.

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Full job `FAILED` after ~30 s, log ends with `No API key configured` | No W&B login on the cluster | Do the W&B login in step 1, then resubmit with `--full-only` (the smoke job already passed) |
| `singularity: command not found` | Command run on the login host | Run it through `srun` on `proxima-cpu`, as in step 1 |
| Run URL points to a personal account | `WANDB_ENTITY` not exported before submitting | Export it and resubmit; move or delete the stray run in W&B |
| `uv: command not found` | `~/.local/bin` not on `PATH` | `export PATH=$HOME/.local/bin:$PATH` |
| Only smoke runs exist, nothing in W&B | Smoke runs are always offline | Check the full job (step 3) |
| Teacher checkpoint not found | `OUTPUT_PATH` lacks the teacher | Point `OUTPUT_PATH` at the results root that holds it |
| Full run finished but is not in W&B; its `wandb/` folder holds `offline-run-*` | Run was submitted with `WANDB_MODE=offline`, usually by a campaign wrapper that bypasses `scripts/submit` | After logging in, upload it: `"${cpu[@]}" --time=00:30:00 singularity exec "$image" wandb sync --entity ogrodowskijedrzej-put --project seg-opt-<dataset> <run>/wandb/offline-run-*`; submit future runs through `scripts/submit` |
