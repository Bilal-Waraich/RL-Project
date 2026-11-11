#!/usr/bin/env python
"""Cross-play evaluation for the competitive simple_tag sweep.

Self-play curves cannot say which team got better: if touches go down, the prey
may have improved or the predators may have got worse. Cross-play fixes this by
pitting the predators of one run against the prey of another run.

For every pair (predator run, prey run) we play N episodes with frozen actors and
record touches per episode (MADDPG's metric), predator return and prey return.
Runs = 5 configs x 3 seeds, so the full matrix is 15 x 15 = 225 matchups.
Uniformly random predators and prey are added as anchors (each learned run vs
random, plus random vs random): 31 more matchups, 256 in total.
A "touch" is one predator overlapping the prey for one step (a contact lasting k
steps counts k times), exactly as in training's touches_per_episode and MADDPG's
benchmark. predator_return is always 10 x touches.

Uncertainty: touches_se is the Monte Carlo error of one matchup only. Because all
matchups share the same start states, cells are correlated, so do not combine
these SEs across cells; compare configs over the 3 training seeds instead.

Fairness: every matchup sees the same sequence of initial positions (the env
only draws randomness in reset(), from numpy's global RNG, which is re-seeded per
matchup), so differences between matchups are not due to easier start states.

Stochastic actions (sampled from the policy, as during training) are the primary
mode, so the diagonal (same run vs itself) should be consistent with the end of
the training curve (not identical: the training value averages the last 10% of
updates of a still-changing policy, the eval uses the final weights only).
--deterministic evaluates the argmax policies instead.

Run from this directory:
  python eval_tag_crossplay.py [--episodes 2000] [--deterministic] [--workers 8]
Writes ../results/tag_sweep/crossplay/crossplay_<mode>.csv (one row per matchup).
"""
import argparse
import itertools
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..", "..")))

from onpolicy.config import get_config  # noqa: E402
from onpolicy.envs.mpe.MPE_env import MPEEnv  # noqa: E402
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor  # noqa: E402

RESULTS = os.path.join(HERE, "..", "results")
MODELS = os.path.join(RESULTS, "MPE", "simple_tag", "rmappo")
OUT_DIR = os.path.join(RESULTS, "tag_sweep", "crossplay")

CONFIGS = {"A": (5, 1), "B": (10, 1), "C": (15, 1), "D": (10, 2), "E": (10, 4)}
SEEDS = [1, 2, 3]
N_ADV = 3        # predators = agents 0..2, prey = agent 3
N_AGENTS = 4
EP_LEN = 25
RANDOM = "random"

# same flags as train_mpe_tag_worker.sh (VARIANT=ippo); only the actor matters here
TRAIN_FLAGS = ["--env_name", "MPE", "--algorithm_name", "rmappo", "--experiment_name", "eval",
               "--scenario_name", "simple_tag", "--num_agents", "4", "--num_landmarks", "2",
               "--episode_length", str(EP_LEN), "--use_ReLU", "--gain", "0.01",
               "--share_policy", "--use_centralized_V", "--use_wandb"]


def make_args():
    parser = get_config()
    parser.add_argument("--scenario_name", type=str, default="simple_tag")
    parser.add_argument("--num_landmarks", type=int, default=2)
    parser.add_argument("--num_agents", type=int, default=4)
    parser.add_argument("--num_adversaries", type=int, default=N_ADV)
    parser.add_argument("--num_good_agents", type=int, default=N_AGENTS - N_ADV)
    args = parser.parse_args(TRAIN_FLAGS)
    # train_mpe.py forces these for rmappo; set them explicitly instead of relying on defaults
    args.use_recurrent_policy = True
    args.use_naive_recurrent_policy = False
    assert args.use_ReLU is False, "--use_ReLU is inverted: passing it must select tanh"
    assert args.share_policy is False and args.use_centralized_V is False
    return args


def run_name(cfg, seed):
    ep, mb = CONFIGS[cfg]
    return "tag_ippo_%s_ep%d_mb%d_seed%d" % (cfg, ep, mb, seed)


def model_dir(cfg, seed):
    runs = sorted(r for r in os.listdir(os.path.join(MODELS, run_name(cfg, seed))) if r.startswith("run"))
    assert runs == ["run1"], "%s has %s; pick the run whose curve is in tag_sweep/" % (run_name(cfg, seed), runs)
    d = os.path.join(MODELS, run_name(cfg, seed), "run1", "models")
    if not os.path.isfile(os.path.join(d, "actor_agent0.pt")):
        raise FileNotFoundError(d)
    return d


def load_actor(args, env, agent_id, run):
    """run = (cfg, seed) or RANDOM. Returns an R_Actor or None for random."""
    if run == RANDOM:
        return None
    actor = R_Actor(args, env.observation_space[agent_id], env.action_space[agent_id])
    path = os.path.join(model_dir(*run), "actor_agent%d.pt" % agent_id)
    actor.load_state_dict(torch.load(path, map_location="cpu"))
    actor.eval()
    return actor


def play(job):
    """One matchup: predators of run `pred` vs prey of run `prey`."""
    pred, prey, episodes, batch, deterministic, seed = job
    torch.set_num_threads(1)
    args = make_args()
    envs = [MPEEnv(args) for _ in range(batch)]
    n_act = envs[0].action_space[0].n
    # common random numbers rely on the env drawing randomness only in reset()
    assert all(not ag.u_noise and not ag.c_noise for ag in envs[0].world.agents)
    assert all(sp.__class__.__name__ == "Discrete" and sp.n == n_act for sp in envs[0].action_space)

    actors = [load_actor(args, envs[0], a, pred if a < N_ADV else prey) for a in range(N_AGENTS)]

    # common random numbers: identical start states for every matchup;
    # separate generators for env resets, action sampling and random agents
    np.random.seed(seed)
    torch.manual_seed(seed)
    rand_actions = np.random.RandomState(seed + 1)

    touches, pred_ret, prey_ret = [], [], []
    done_eps = 0
    with torch.no_grad():
        while done_eps < episodes:
            b = min(batch, episodes - done_eps)
            obs = [envs[i].reset() for i in range(b)]          # [b][agent] -> obs vector
            rnn = np.zeros((N_AGENTS, b, args.recurrent_N, args.hidden_size), dtype=np.float32)
            masks = np.ones((b, 1), dtype=np.float32)
            ep_touch = np.zeros(b)
            ep_rew = np.zeros((b, N_AGENTS))
            for t in range(EP_LEN):
                acts = np.zeros((N_AGENTS, b), dtype=np.int64)
                for a in range(N_AGENTS):
                    if actors[a] is None:
                        acts[a] = rand_actions.randint(n_act, size=b)
                        continue
                    o = np.stack([obs[i][a] for i in range(b)]).astype(np.float32)
                    act, _, h = actors[a](o, rnn[a], masks, deterministic=deterministic)
                    acts[a] = act.numpy()[:, 0]
                    rnn[a] = h.numpy()
                eye = np.eye(n_act)
                for i in range(b):
                    o, r, d, info = envs[i].step([eye[acts[a, i]] for a in range(N_AGENTS)])
                    obs[i] = o
                    ep_rew[i] += np.array([x[0] for x in r])
                    ep_touch[i] += sum(info[a].get("collisions", 0) for a in range(N_ADV))
                    if t == EP_LEN - 1:
                        assert all(d), "episode should end after %d steps" % EP_LEN
                    else:
                        assert not any(d)
            touches.extend(ep_touch)
            pred_ret.extend(ep_rew[:, :N_ADV].mean(axis=1))
            prey_ret.extend(ep_rew[:, N_ADV])
            done_eps += b

    touches, pred_ret, prey_ret = map(np.asarray, (touches, pred_ret, prey_ret))
    label = lambda run: (RANDOM, 0) if run == RANDOM else run
    return {
        "pred_cfg": label(pred)[0], "pred_seed": label(pred)[1],
        "prey_cfg": label(prey)[0], "prey_seed": label(prey)[1],
        "episodes": len(touches),
        "touches": touches.mean(), "touches_se": touches.std(ddof=1) / np.sqrt(len(touches)),
        "predator_return": pred_ret.mean(), "prey_return": prey_ret.mean(),
        "prey_return_se": prey_ret.std(ddof=1) / np.sqrt(len(prey_ret)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=2000)
    p.add_argument("--batch", type=int, default=250, help="envs stepped together")
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=12345, help="env seed shared by all matchups")
    p.add_argument("--limit", type=int, default=0, help="only run the first N matchups (testing)")
    opts = p.parse_args()

    runs = [(c, s) for c in CONFIGS for s in SEEDS]
    for r in runs:
        model_dir(*r)  # fail early if a model is missing
    pairs = list(itertools.product(runs, runs))                     # 225 learned vs learned
    pairs += [(RANDOM, r) for r in runs] + [(r, RANDOM) for r in runs] + [(RANDOM, RANDOM)]
    if opts.limit:
        pairs = pairs[:opts.limit]
    jobs = [(pr, py, opts.episodes, opts.batch, opts.deterministic, opts.seed) for pr, py in pairs]

    mode = "deterministic" if opts.deterministic else "stochastic"
    os.makedirs(OUT_DIR, exist_ok=True)
    out = os.path.join(OUT_DIR, "crossplay_%s%s.csv" % (mode, "_test" if opts.limit else ""))
    print("%d matchups x %d episodes (%s actions), %d workers -> %s"
          % (len(jobs), opts.episodes, mode, opts.workers, out), flush=True)

    import pandas as pd
    start = time.time()
    rows = []
    with Pool(opts.workers) as pool:
        for k, row in enumerate(pool.imap_unordered(play, jobs), 1):
            rows.append(row)
            if k % 10 == 0 or k == len(jobs):
                print("  %d/%d done, %.0fs" % (k, len(jobs), time.time() - start), flush=True)
    df = pd.DataFrame(rows).sort_values(["pred_cfg", "pred_seed", "prey_cfg", "prey_seed"])
    df.to_csv(out, index=False)
    print("wrote %s in %.0fs" % (out, time.time() - start))


if __name__ == "__main__":
    main()
