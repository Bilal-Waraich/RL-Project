"""Game engine for the MPE viewer: model catalog, custom start states and rollouts.

Everything runs on the project's own on-policy MPE code (the `onpolicy` package
of this repo, installed with `pip install -e on-policy`), so what you watch is
the environment the models were trained in. Each model's network is rebuilt from the exact command line it
was trained with (DONE.json for the Kaggle runs, the worker flags for simple_tag).
"""
import functools
import json
import os
import re
import threading
from pathlib import Path

import numpy as np
import torch

from onpolicy.config import get_config
from onpolicy.envs.mpe.MPE_env import MPEEnv
from onpolicy.algorithms.r_mappo.algorithm.r_actor_critic import R_Actor

HERE = Path(__file__).resolve().parent
KAGGLE_MODELS = HERE / "models"
TAG_RESULTS = (HERE.parent / "on-policy" / "onpolicy" / "scripts" / "results"
               / "MPE" / "simple_tag" / "rmappo")

CONFIG_LABELS = {"A": "A · 5 epochs, 1 mini-batch", "B": "B · 10 epochs, 1 mini-batch",
                 "C": "C · 15 epochs, 1 mini-batch", "D": "D · 10 epochs, 2 mini-batches",
                 "E": "E · 10 epochs, 4 mini-batches"}

# Flags of train_mpe_tag_worker.sh (VARIANT=ippo); only actor-relevant ones matter.
TAG_FLAGS = ["--env_name", "MPE", "--algorithm_name", "rmappo", "--scenario_name", "simple_tag",
             "--num_agents", "4", "--num_landmarks", "2", "--num_adversaries", "3",
             "--num_good_agents", "1", "--episode_length", "25", "--use_ReLU", "--gain", "0.01",
             "--share_policy", "--use_centralized_V", "--use_wandb"]

# discrete movement index -> meaning (environment.py: u_x += a[1] - a[2], u_y += a[3] - a[4])
MOVES = ["stay", "right", "left", "up", "down"]
_ROLLOUT_LOCK = threading.Lock()

# Per game: env scenario, roles (which agents a selected model drives) and labels.
GAMES = {
    "spread": {
        "title": "Spread", "scenario": "simple_spread", "kaggle": "spread",
        "blurb": "3 agents must cover 3 targets between them without bumping into each other. "
                 "They share one policy and one team reward (minus the distance from each target "
                 "to its closest agent, minus 1 per collision).",
        "agents": ["Agent 1", "Agent 2", "Agent 3"], "landmarks": ["Target 1", "Target 2", "Target 3"],
        "roles": [{"key": "team", "label": "Team policy (shared by all agents)", "agents": [0, 1, 2]}],
        "goals": [],
    },
    "reference": {
        "title": "Reference", "scenario": "simple_reference", "kaggle": "reference",
        "blurb": "Each agent knows which landmark the OTHER agent must reach, but not its own. "
                 "They have to tell each other with a 10-symbol channel while moving. "
                 "Team reward: minus the squared distance of each agent to its target.",
        "agents": ["Agent 1", "Agent 2"], "landmarks": ["Red landmark", "Green landmark", "Blue landmark"],
        "roles": [{"key": "team", "label": "Team policy (shared by both agents)", "agents": [0, 1]}],
        "goals": [{"key": "target0", "label": "Agent 1 must reach"},
                  {"key": "target1", "label": "Agent 2 must reach"}],
    },
    "comm": {
        "title": "Comm (speaker–listener)", "scenario": "simple_speaker_listener", "kaggle": "comm",
        "blurb": "The speaker cannot move but knows the target colour; the listener can move but "
                 "does not know the target. The speaker sends one of 3 symbols per step. "
                 "Team reward: minus the squared distance of the listener to the target.",
        "agents": ["Speaker", "Listener"], "landmarks": ["Red landmark", "Green landmark", "Blue landmark"],
        "roles": [{"key": "speaker", "label": "Speaker policy", "agents": [0]},
                  {"key": "listener", "label": "Listener policy", "agents": [1]}],
        "goals": [{"key": "target", "label": "Listener must reach"}],
    },
    "tag": {
        "title": "Tag (predator–prey)", "scenario": "simple_tag", "kaggle": None,
        "blurb": "3 slower predators chase 1 faster prey around 2 obstacles. Predators get +10 per "
                 "touch; the prey gets -10 per touch and is penalised for leaving the area. "
                 "Each agent has its own policy (IPPO); predators and prey can come from different runs.",
        "agents": ["Predator 1", "Predator 2", "Predator 3", "Prey"], "landmarks": ["Obstacle 1", "Obstacle 2"],
        "roles": [{"key": "predators", "label": "Predator policies", "agents": [0, 1, 2]},
                  {"key": "prey", "label": "Prey policy", "agents": [3]}],
        "goals": [],
    },
}


# ---------------------------------------------------------------- args ----------
def parse_train_args(flags):
    """Training args exactly as train_mpe.py builds them (incl. the rmappo override)."""
    parser = get_config()
    parser.add_argument("--scenario_name", type=str, default="simple_spread")
    parser.add_argument("--num_landmarks", type=int, default=3)
    parser.add_argument("--num_agents", type=int, default=2)
    parser.add_argument("--num_adversaries", type=int, default=3)
    parser.add_argument("--num_good_agents", type=int, default=1)
    parser.add_argument("--snapshot_interval", type=int, default=0)
    args = parser.parse_known_args(flags)[0]
    if args.algorithm_name == "rmappo":
        args.use_recurrent_policy = True
        args.use_naive_recurrent_policy = False
    return args


# ---------------------------------------------------------------- catalog -------
@functools.lru_cache(maxsize=1)
def catalog():
    """All playable models per game: {game: [run, ...]}, run = dict(id, config, seed, ...)."""
    out = {g: [] for g in GAMES}
    for done in sorted(KAGGLE_MODELS.glob("*/DONE.json")):
        meta = json.loads(done.read_text())
        game = {"spread": "spread", "reference": "reference", "comm": "comm"}.get(meta["scenario"])
        if game is None:
            continue
        flags = meta["cmd"][2:]   # drop python + script
        out[game].append({
            "id": "kaggle/" + meta["tag"], "family": "Kaggle sweep (Bilal)", "config": meta["config"],
            "seed": meta["seed"], "final_return": round(meta["final_return"], 2),
            "checkpoints": [{"id": "final", "label": "final (%.1fM steps)" % (meta["steps"] / 1e6)}],
            "_dir": str(done.parent / "models"), "_flags": flags, "_shared": "--share_policy" not in flags,
        })
    pat = re.compile(r"^(tag(?:\d+M)?)_(ippo|mappo)_([A-E])_ep\d+_mb\d+_seed(\d+)$")
    if TAG_RESULTS.is_dir():
        for exp in sorted(TAG_RESULTS.iterdir()):
            m = pat.match(exp.name)
            if not m:
                continue
            prefix, variant, cfg, seed = m.group(1), m.group(2), m.group(3), int(m.group(4))
            for run in sorted(exp.glob("run*")):
                models = run / "models"
                if not (models / "actor_agent0.pt").exists():
                    continue
                snaps = sorted((int(p.name) for p in (models / "snapshots").glob("*")
                                if p.name.isdigit() and (p / "actor_agent0.pt").exists()))
                curve = run / "learning_curve.csv"
                last_step = None
                if curve.exists():
                    tail = curve.read_text().strip().splitlines()[-1].split(",")
                    last_step = int(tail[0]) if tail[0].isdigit() else None
                final_label = "latest (%.1fM steps)" % (last_step / 1e6) if last_step else "latest"
                cps = [{"id": "final", "label": final_label}] + [
                    {"id": "snap%d" % s, "label": "%.1fM steps" % (s / 1e6)} for s in reversed(snaps)]
                family = {"tag": "2M-step sweep"}.get(prefix, prefix[3:] + " run (stopped early)")
                if variant != "ippo":
                    family += " · " + variant.upper()
                flags = list(TAG_FLAGS)
                if variant == "mappo":
                    flags.remove("--use_centralized_V")
                out["tag"].append({
                    "id": "tag/%s/%s" % (exp.name, run.name), "family": family, "config": cfg, "seed": seed,
                    "checkpoints": cps, "_dir": str(models), "_flags": flags, "_shared": False,
                })
    return out


def public_catalog():
    games = []
    for key, g in GAMES.items():
        runs = [{k: v for k, v in r.items() if not k.startswith("_")} for r in catalog()[key]]
        games.append({"key": key, "title": g["title"], "blurb": g["blurb"], "agents": g["agents"],
                      "landmarks": g["landmarks"], "roles": g["roles"], "goals": g["goals"],
                      "runs": runs, "config_labels": CONFIG_LABELS})
    return games


def find_run(game, run_id):
    for r in catalog()[game]:
        if r["id"] == run_id:
            return r
    raise KeyError("unknown model %s for %s" % (run_id, game))


# ---------------------------------------------------------------- env -----------
def make_env(game, steps):
    g = GAMES[game]
    if game == "tag":
        flags = list(TAG_FLAGS)
    else:
        runs = catalog()[game]
        flags = runs[0]["_flags"] if runs else ["--scenario_name", g["scenario"]]
    args = parse_train_args(flags)
    args.episode_length = int(steps)
    return MPEEnv(args)


def random_setup(game, seed):
    with _ROLLOUT_LOCK:
        return _random_setup(game, seed)


def _random_setup(game, seed):
    """A start state drawn exactly like the scenario's own reset_world."""
    np.random.seed(seed)
    env = make_env(game, 25)
    env.reset()
    w = env.world
    setup = {"agents": [a.state.p_pos.round(3).tolist() for a in w.agents],
             "landmarks": [l.state.p_pos.round(3).tolist() for l in w.landmarks], "goals": {}}
    idx = {id(l): i for i, l in enumerate(w.landmarks)}
    if game == "reference":
        # agent i's target is known by the other agent: target_i = other.goal_b
        setup["goals"] = {"target0": idx[id(w.agents[1].goal_b)], "target1": idx[id(w.agents[0].goal_b)]}
    elif game == "comm":
        setup["goals"] = {"target": idx[id(w.agents[0].goal_b)]}
    return setup


def apply_setup(env, game, setup):
    """Overwrite the state after reset() with the user's start state."""
    w = env.world
    agents, landmarks = setup["agents"], setup["landmarks"]
    assert len(agents) == len(w.agents) and len(landmarks) == len(w.landmarks), "wrong number of entities"
    for a, p in zip(w.agents, agents):
        a.state.p_pos = np.array(p, dtype=float)
        a.state.p_vel = np.zeros(w.dim_p)
        a.state.c = np.zeros(w.dim_c)
    for l, p in zip(w.landmarks, landmarks):
        l.state.p_pos = np.array(p, dtype=float)
        l.state.p_vel = np.zeros(w.dim_p)
    goals = setup.get("goals", {})
    if game == "reference":
        t0, t1 = int(goals.get("target0", 0)), int(goals.get("target1", 1))
        w.agents[1].goal_b = w.landmarks[t0]          # agent 2 knows agent 1's target
        w.agents[0].goal_b = w.landmarks[t1]
        w.agents[0].color = w.landmarks[t0].color      # as in reset_world: agent coloured by its target
        w.agents[1].color = w.landmarks[t1].color
    elif game == "comm":
        t = int(goals.get("target", 0))
        w.agents[0].goal_b = w.landmarks[t]
        w.agents[1].color = w.landmarks[t].color + np.array([0.45, 0.45, 0.45])
    env.current_step = 0
    return [env._get_obs(a) for a in env.agents]


# ---------------------------------------------------------------- policies ------
@functools.lru_cache(maxsize=256)
def load_actor(game, run_id, checkpoint, agent_id):
    run = find_run(game, run_id)
    args = parse_train_args(run["_flags"])
    env = make_env(game, 25)
    model_dir = Path(run["_dir"])
    if checkpoint != "final":
        model_dir = model_dir / "snapshots" / checkpoint[len("snap"):]
    if run["_shared"]:
        path, space_id = model_dir / "actor.pt", 0
    else:
        path, space_id = model_dir / ("actor_agent%d.pt" % agent_id), agent_id
    actor = R_Actor(args, env.observation_space[space_id], env.action_space[space_id])
    actor.load_state_dict(torch.load(path, map_location="cpu"))
    actor.eval()
    return actor, args.recurrent_N, args.hidden_size


def action_dims(space):
    """List of discrete sizes per action dimension (Discrete -> [n], MultiDiscrete -> [n1, n2])."""
    if space.__class__.__name__ == "MultiDiscrete":
        return [int(h) + 1 for h in space.high]
    return [int(space.n)]


def to_env_action(space, act):
    dims = action_dims(space)
    return np.concatenate([np.eye(n)[int(a)] for n, a in zip(dims, act)])


def describe_action(env, agent_id, act):
    agent = env.world.agents[agent_id]
    dims = action_dims(env.action_space[agent_id])
    parts, k = {}, 0
    if agent.movable:
        parts["move"] = MOVES[int(act[k])] if dims[k] == 5 else int(act[k])
        k += 1
    if not agent.silent and k < len(act):
        parts["say"] = int(act[k])
    return parts


# ---------------------------------------------------------------- rollout -------
def rollout(game, policies, setup, steps=25, deterministic=True, seed=0):
    """policies: {role_key: {"run": id | "random", "checkpoint": id}}. Returns all frames."""
    with _ROLLOUT_LOCK:   # global RNG seeding must not interleave between concurrent requests
        return _rollout(game, policies, setup, steps, deterministic, seed)


def _rollout(game, policies, setup, steps, deterministic, seed):
    g = GAMES[game]
    steps = int(max(1, min(steps, 200)))
    env = make_env(game, steps)
    env.reset()
    obs = apply_setup(env, game, setup)
    w = env.world
    n = len(w.agents)

    drivers = [None] * n           # (actor, rnn_N, hidden) or None for random
    for role in g["roles"]:
        sel = policies.get(role["key"]) or {"run": "random"}
        for a in role["agents"]:
            if sel.get("run", "random") != "random":
                drivers[a] = load_actor(game, sel["run"], sel.get("checkpoint", "final"), a)
    # seed only after loading: building a network consumes torch random numbers,
    # which would make the first sampled episode of a newly loaded model differ
    np.random.seed(seed)
    torch.manual_seed(seed)
    rng = np.random.RandomState(seed + 7)
    rnn =[np.zeros((1, d[1], d[2]), dtype=np.float32) if d else None for d in drivers]
    masks = np.ones((1, 1), dtype=np.float32)

    def snapshot():
        return {"agents": [a.state.p_pos.round(4).tolist() for a in w.agents],
                "vel": [a.state.p_vel.round(4).tolist() for a in w.agents],
                "comm": [None if a.silent else a.state.c.round(3).tolist() for a in w.agents]}

    frames = [dict(snapshot(), t=0, rewards=[0.0] * n, actions=[None] * n, touches=0)]
    with torch.no_grad():
        for t in range(1, steps + 1):
            acts = []
            for i in range(n):
                dims = action_dims(env.action_space[i])
                if drivers[i] is None:
                    act = [rng.randint(d) for d in dims]
                else:
                    actor = drivers[i][0]
                    o = np.asarray(obs[i], dtype=np.float32)[None]
                    a_t, _, h = actor(o, rnn[i], masks, deterministic=deterministic)
                    rnn[i] = h.numpy()
                    act = a_t.numpy()[0].astype(int).tolist()
                acts.append(act)
            env_actions = [to_env_action(env.action_space[i], acts[i]) for i in range(n)]
            obs, rew, done, info = env.step(env_actions)
            touches = sum(int(inf.get("collisions", 0)) for inf in info[:3]) if game == "tag" else 0
            frames.append(dict(snapshot(), t=t, rewards=[float(r[0]) for r in rew],
                               actions=[describe_action(env, i, acts[i]) for i in range(n)],
                               touches=touches))

    return {
        "frames": frames,
        "landmarks": [l.state.p_pos.round(4).tolist() for l in w.landmarks],
        "style": style(env, game),
        "trained_steps": 25,
    }


def style(env, game):
    """Sizes and colours for drawing, taken from the env itself."""
    w = env.world
    col = lambda c: "#%02x%02x%02x" % tuple(int(255 * min(1.0, max(0.0, x))) for x in np.asarray(c)[:3])
    return {"agents": [{"size": float(a.size), "color": col(a.color), "movable": bool(a.movable)}
                       for a in w.agents],
            "landmarks": [{"size": float(l.size), "color": col(l.color), "collide": bool(l.collide)}
                          for l in w.landmarks]}


def setup_style(game, setup):
    env = make_env(game, 25)
    env.reset()
    apply_setup(env, game, setup)
    return style(env, game)
