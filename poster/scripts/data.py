"""Load every number the poster shows from the raw run files in this repo.

The 5x4 runs (all tasks) are only on the branch `meow-runs` until it is merged. RUNS can point to an
export of that branch, see ../README.md.
"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
RUNS = Path(os.environ.get("RUNS", REPO / "reproduction_runs"))
PAPER = json.load(open(REPO / "report/notes/paper_curves.json"))
NAME = {(5,1):"A",(10,1):"B",(15,1):"C",(10,2):"D",(10,4):"E",(5,2):"5x2",(5,4):"5x4",(15,2):"15x2",(15,4):"15x4"}
ENVS = {"spread":("spread","spread"),"reference":("reference","reference"),"comm":("comm/relu","comm_relu")}
THR = {"spread":-120.0,"reference":-11.0,"comm":-14.0}

def run_dir(env, cfg, seed):
    sub, pre = ENVS[env]; n = f"{pre}_{NAME[cfg]}_seed{seed}"
    for d in (RUNS/sub/n, RUNS/sub/"ablation_epochs_x_minibatches"/n):
        if d.exists(): return d
    raise FileNotFoundError(f"{env} {cfg} seed {seed} under {RUNS}")

def series(summ, tag):
    k = [k for k in summ if k.endswith(f"/{tag}/{tag}")]
    shared = [x for x in k if "/agent" not in x.split("/logs/")[-1]] or None
    if shared: a = np.array([p[1:] for p in summ[shared[0]]]); return a[:,0], a[:,1]
    ks = sorted(x for x in summ if "/logs/agent" in x and x.split("/")[-1] == tag)
    arr = [np.array([p[1:] for p in summ[x]]) for x in ks]
    return arr[0][:,0], np.mean([a[:,1] for a in arr], axis=0)

def load(env, cfg):
    out = dict(final=[], curves=[], move=[], ent=[], reach=[])
    for s in range(1, 11):
        d = run_dir(env, cfg, s); summ = json.load(open(d/"summary.json"))
        out["final"].append(json.load(open(d/"DONE.json"))["final_return"])
        st, v = series(summ, "average_episode_rewards"); out["steps"] = st; out["curves"].append(v)
        try:
            _, r = series(summ, "ratio"); out["move"].append(np.abs(r-1).mean())
            _, e = series(summ, "dist_entropy"); out["ent"].append(e[-max(1,len(e)//10):].mean())
        except Exception: out["move"].append(np.nan); out["ent"].append(np.nan)
        sm = pd.Series(v).rolling(5, min_periods=1).mean().values; b = np.where(sm < THR[env])[0]
        out["reach"].append(st[0] if not len(b) else (np.inf if b[-1]==len(v)-1 else st[b[-1]+1]))
    for k in ("final","curves","move","ent","reach"): out[k] = np.array(out[k], float)
    return out
