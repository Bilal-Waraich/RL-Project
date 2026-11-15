# Infra: on-demand cloud compute for the RL project

A thin, provider-specific wrapper around the provider-agnostic job queue we
already use (claim-based worker scripts + a git branch as the source of truth).
Design goals: **on request**, **cost-capped**, **CPU or GPU** (CPU now, GPU
template later), and **no new infrastructure to maintain**.

## How it works (Hetzner Cloud, CPU)

    python infra/run_cloud.py up --job kl_log --workers 4 --hours 12

1. Renders `user-data.yaml.tmpl` (cloud-init) with your tokens and job settings.
2. Creates a server (default `ccx43`: 16 dedicated vCPU / 64 GB RAM, ~EUR 0.08/h
   — check the printed price; Hetzner bills hourly, prices exclude VAT).
3. The server, on boot, with zero manual steps:
   - clones the **code branch** (default `feature/kl-diagnostics`) and the
     **results branch** (`kaggle-runs`),
   - installs a venv (torch CPU, gym 0.26.2 — the exact combination validated
     on Kaggle),
   - seeds finished runs from the results branch so no work is duplicated,
   - starts `--workers` copies of the claim-based worker
     (`train_mpe_spread_kl_worker.sh`), which pick up whatever is left in the
     queue — including jobs claimed-but-unfinished by Kaggle sessions,
   - pushes each finished run's CSVs to the results branch (with a
     pull-rebase retry, so multiple servers don't conflict),
   - **deletes itself** when the queue is empty, or after `--hours`
     (hard cost cap, enforced independently of the queue).

So "run the stop-mode phase" is one command:

    python infra/run_cloud.py up --job kl_stop --mode stop --threshold 0.02

and "scale up" is `--servers N` worth of the same command on more machines
(run `up` again). Two servers = ~2x throughput; the queue arbitrates.

## Why not an AI-focused platform for this?

For the CPU runs, AI-focused platforms (Modal, RunPod CPU, vast.ai) charge
roughly $0.10–0.15 per vCPU-hour; Hetzner dedicated vCPUs are ~EUR 0.005 per
vCPU-hour — a ~20x gap for a workload that is a plain long-running batch job.
The AI platforms earn their premium on GPU: when the group commits to
SMAX/JaxMARL, add a RunPod template to this same CLI (the queue needs nothing
but a machine that clones the repo and runs shells).

## Setup (one-time)

1. Create a Hetzner Cloud account, add payment, create a project, and generate
   an API token (read/write) under the project's Security settings.
2. `export HETZNER_TOKEN=...` and `export GITHUB_TOKEN=...` (fine-grained token
   with Contents: Read **and write** — servers push results back).
3. Your SSH public key (default `~/.ssh/id_ed25519.pub`) is registered on first
   `up` so you can log in to inspect a running server.

## Monitoring and cost control

    python infra/run_cloud.py list            # status + accumulated cost estimate
    python infra/run_cloud.py ssh --id ...    # inspect logs: /var/log/worker-*.log
    python infra/run_cloud.py destroy --all   # stop everything now

Built-in caps: the self-destruct after `--hours`, and the queue itself (a
server with nothing left to claim finishes in minutes and deletes itself).
Worst case per server is therefore `--hours` x hourly price.

## Notes and caveats

- Tokens are embedded in the cloud-init user data of each server (needed for
  the private clone and the self-destruct call). Servers are short-lived; use
  narrowly-scoped tokens and rotate them if in doubt.
- If two workers start the same job before either result is pushed, the job
  runs twice (cheap); the push conflict is resolved with `-X theirs`.
- `--hours` uses `sleep` from boot — it caps wall time, not GPU/CPU time.
- Prices in Hetzner's API are net; VAT is added on the invoice.
