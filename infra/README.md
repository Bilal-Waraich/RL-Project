# Infra: on-demand cloud compute for the RL project

A thin, provider-specific wrapper around the provider-agnostic job queue we
already use (claim-based worker scripts + a git branch as the source of truth).
Design goals: **on request**, **cost-capped**, **CPU or GPU** (CPU now, GPU
template later), and **no new infrastructure to maintain**.

## How it works (Hetzner Cloud, CPU)

    python infra/run_cloud.py up --job kl_log --workers 4 --hours 12

1. Renders `user-data.yaml.tmpl` (cloud-init) with your tokens and job settings.
2. Creates a server (default `cx43`: 8 shared vCPU / 16 GB RAM, ~EUR 0.026/h —
   check the printed price; Hetzner bills hourly, prices exclude VAT). NOTE:
   legacy-type names (cpx31/ccx43/…) are rejected on new Hetzner accounts with
   a misleading "unsupported location" error, and dedicated (ccx) types need a
   support-requested quota increase (403 resource_limit_exceeded). One 60k–20M
   spread_kl run needs ~13 GB RAM, so one run per cx43; for 4 parallel runs
   use `cx53` (16 vCPU / 32 GB, ~EUR 0.047/h) or two cx43 servers. Hetzner
   also 412s (`error during placement`) when a location is temporarily out of
   capacity; `up` retries across fsn1/nbg1/hel1 automatically.
3. The server, on boot, with zero manual steps:
   - clones the **code branch** (default `feature/kl-diagnostics`) and the
     **results branch** (`kaggle-runs`),
   - installs a venv (torch CPU, gym 0.26.2, numpy<2 — numpy 2.x breaks
     gym 0.26.2's np.bool8; Ubuntu 24.04's pip would otherwise resolve 2.x),
   - seeds finished runs from the results branch so no work is duplicated,
   - starts `--workers` copies of the claim-based worker
     (`train_mpe_spread_kl_worker.sh`), which pick up whatever is left in the
     queue — including jobs claimed-but-unfinished by Kaggle sessions,
   - pushes each finished run's CSVs to the results branch (with a
     pull-rebase retry, so multiple servers don't conflict),
   - **deletes itself** when the queue is empty *and* this session pushed at
     least one result — a drained queue with nothing pushed keeps the server
     up until `--hours` so failures can be inspected — or after `--hours`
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
