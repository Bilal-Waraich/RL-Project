#!/usr/bin/env python
"""
sweep_mpe.py - resumable sweep over PPO epochs / mini-batches for marlbenchmark/on-policy (MPE).

Why this exists: free Colab/Kaggle sessions can die at any time, and the repo cannot resume a run
half-way. So the unit of work here is ONE finished run. Finished runs leave a DONE.json marker and
are skipped on re-launch. Seeds are the outermost loop, so a cut-off session still yields every
configuration for the seeds that did finish.

Usage (from a notebook cell):
  python sweep_mpe.py --repo /content/on-policy --out /content/drive/MyDrive/rl_runs \
      --scenarios spread --configs A,B,C,D,E --seeds 1,2,3 --envs 128 --shard 0/4
  python sweep_mpe.py --out /content/drive/MyDrive/rl_runs --summarize
"""
import argparse, json, os, shutil, statistics, subprocess, sys, time
from pathlib import Path

# ---- Block 1: the five configurations of the group plan (name -> (ppo_epoch, num_mini_batch)) ----
CONFIGS = {"A": (5, 1), "B": (10, 1), "C": (15, 1), "D": (10, 2), "E": (10, 4)}

# ---- Block 2: per-scenario settings (paper Table 16 + step counts of the shipped train_mpe_*.sh) ----
# tanh=True      -> we pass --use_ReLU, because that flag is store_false in config.py: passing it SWITCHES TO TANH.
# separate=True  -> we pass --share_policy, which is also store_false: passing it DISABLES parameter sharing.
# NOTE: the shipped train_mpe_comm.sh omits --use_ReLU (=> ReLU) while paper Table 16 lists Tanh for Comm.
#       We follow the paper here; change tanh to False to follow the shipped script. Record the choice.
SCENARIOS = {
    "spread":    dict(name="simple_spread",           agents=3, landmarks=3, steps=20_000_000, tanh=True,  separate=False),
    "reference": dict(name="simple_reference",        agents=2, landmarks=3, steps=3_000_000,  tanh=False, separate=False),
    "comm":      dict(name="simple_speaker_listener", agents=2, landmarks=3, steps=2_000_000,  tanh=True,  separate=True),
}
EPISODE_LENGTH = 25  # MPE episode length used in the paper; batch size = envs * 25 per agent


def final_return(summary_json: Path) -> float:
    """Mean of the last 10% of logged training 'average_episode_rewards' points (robust to curve noise)."""
    data = json.loads(summary_json.read_text())
    key = sorted(k for k in data if "average_episode_rewards" in k)[0]   # agent0's key for separate policies
    values = [point[2] for point in data[key]]                          # point = [wall_time, step, value]
    tail = values[-max(1, len(values) // 10):]
    return sum(tail) / len(tail)


def run_one(repo: Path, out: Path, scen_key: str, cfg_key: str, seed: int, envs: int, scale: float):
    """Run one (scenario, config, seed) job unless it is already DONE; archive log, curve, models, metadata."""
    scen, (epochs, minibatch) = SCENARIOS[scen_key], CONFIGS[cfg_key]
    tag = f"{scen_key}_{cfg_key}_seed{seed}"
    job_dir = out / tag
    if (job_dir / "DONE.json").exists():
        print(f"[skip] {tag} already done"); return
    job_dir.mkdir(parents=True, exist_ok=True)
    steps = max(envs * EPISODE_LENGTH, int(scen["steps"] * scale))
    cmd = [sys.executable, "train/train_mpe.py", "--env_name", "MPE", "--algorithm_name", "rmappo",
           "--experiment_name", tag, "--scenario_name", scen["name"],
           "--num_agents", str(scen["agents"]), "--num_landmarks", str(scen["landmarks"]),
           "--seed", str(seed), "--n_training_threads", "1", "--n_rollout_threads", str(envs),
           "--num_mini_batch", str(minibatch), "--episode_length", str(EPISODE_LENGTH),
           "--num_env_steps", str(steps), "--ppo_epoch", str(epochs),
           "--gain", "0.01", "--lr", "7e-4", "--critic_lr", "7e-4",
           "--use_wandb"]                      # inverted flag: passing it means "log to TensorBoard, not wandb"
    if scen["tanh"]:
        cmd.append("--use_ReLU")
    if scen["separate"]:
        cmd.append("--share_policy")
    env = dict(os.environ, PYTHONPATH=str(repo), WANDB_MODE="disabled")
    print(f"[run ] {tag}: epochs={epochs} minibatches={minibatch} steps={steps} envs={envs}", flush=True)
    start = time.time()
    with open(job_dir / "train.log", "w") as log:
        returncode = subprocess.run(cmd, cwd=repo / "onpolicy" / "scripts", env=env,
                                    stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.time() - start
    # The repo writes to onpolicy/scripts/results/MPE/<scenario>/rmappo/<tag>/run<N>/; take the newest run<N>.
    runs = sorted((repo / "onpolicy/scripts/results/MPE" / scen["name"] / "rmappo" / tag).glob("run*"),
                  key=os.path.getmtime)
    summary = runs[-1] / "logs" / "summary.json" if runs else None
    if returncode != 0 or summary is None or not summary.exists():
        (job_dir / "FAILED.json").write_text(json.dumps({"returncode": returncode, "wall_s": wall}))
        print(f"[FAIL] {tag} (see {job_dir/'train.log'})"); return
    shutil.copy(summary, job_dir / "summary.json")
    shutil.copytree(runs[-1] / "models", job_dir / "models", dirs_exist_ok=True)
    import numpy, torch, gym                    # versions go into the metadata for the reproducibility package
    commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    (job_dir / "DONE.json").write_text(json.dumps({
        "tag": tag, "scenario": scen_key, "config": cfg_key, "seed": seed, "epochs": epochs,
        "minibatches": minibatch, "steps": steps, "envs": envs, "tanh": scen["tanh"],
        "final_return": final_return(job_dir / "summary.json"), "wall_s": round(wall, 1),
        "cmd": cmd, "repo_commit": commit, "python": sys.version.split()[0],
        "torch": torch.__version__, "numpy": numpy.__version__, "gym": gym.__version__}, indent=1))
    print(f"[done] {tag} in {wall/60:.1f} min", flush=True)


def summarize(out: Path):
    """Print mean +- std (over seeds) of the final return for every scenario x configuration."""
    table = {}
    for done in out.glob("*/DONE.json"):
        d = json.loads(done.read_text())
        table.setdefault((d["scenario"], d["config"]), []).append((d["final_return"], d["wall_s"]))
    print(f"{'scenario':10s}{'config':8s}{'n_seeds':8s}{'final return (mean +- std)':28s}{'mean wall (h)'}")
    for (scen, cfg), rows in sorted(table.items()):
        rets = [r for r, _ in rows]
        std = statistics.stdev(rets) if len(rets) > 1 else float("nan")
        print(f"{scen:10s}{cfg:8s}{len(rets):<8d}{statistics.mean(rets):10.2f} +- {std:<10.2f}"
              f"{statistics.mean(w for _, w in rows)/3600:12.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", type=Path, default=Path("on-policy"))
    ap.add_argument("--out", type=Path, required=True, help="persistent dir (Drive / /kaggle/working)")
    ap.add_argument("--scenarios", default="spread")
    ap.add_argument("--configs", default="A,B,C,D,E")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--envs", type=int, default=128, help="paper uses 128; changing it changes the batch size")
    ap.add_argument("--steps_scale", type=float, default=1.0, help="<1 only for smoke tests / documented reductions")
    ap.add_argument("--shard", default="0/1", help="i/n: this account runs every n-th job (split work across members)")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.summarize:
        summarize(a.out); sys.exit()
    # Block 3: build the job list seed-major, then keep only this member's shard.
    jobs = [(s, c, int(seed)) for seed in a.seeds.split(",") for s in a.scenarios.split(",") for c in a.configs.split(",")]
    i, n = map(int, a.shard.split("/"))
    for scen_key, cfg_key, seed in jobs[i::n]:
        run_one(a.repo.resolve(), a.out.resolve(), scen_key, cfg_key, seed, a.envs, a.steps_scale)
