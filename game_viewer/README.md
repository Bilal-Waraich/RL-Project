# MPE game viewer

A small local web app to watch our trained models play the four MPE games:
Spread, Reference, Comm (speaker–listener) and the competitive Tag (predator–prey).
Pick the models, place the agents and landmarks, press play, and watch one step per second.

## Setup (once)

Use the Python environment you train with (it needs this repo's `onpolicy` package with the
modern-Python patch, as on this branch, plus torch):

```bash
pip install -e on-policy          # from the repo root, if not done already
sh game_viewer/fetch_models.sh    # Spread / Reference / Comm models from the kaggle-runs branch (~53 MB)
```

Tag models are not in git (`*.pt` is ignored). The viewer picks up every simple_tag run you have
trained locally in `on-policy/onpolicy/scripts/results/MPE/simple_tag/rmappo/`
(e.g. with `train_mpe_tag_worker.sh`), including snapshots saved with `SNAPSHOT=...`.

## Start

```bash
python game_viewer/server.py
```

Then open http://localhost:8790 (Ctrl+C stops it; `--port` or `PORT=...` picks another port).

## What you can do

- Pick a game (tabs at the top).
- Pick the models per role: config A–E, seed, and for Tag also the training run and checkpoint.
  For Tag, predators and prey can come from different runs (as in the cross-play).
  Comm has separate speaker and listener policies, so those can be mixed too.
  "Random actions" plays an untrained, uniformly random agent.
- Set the start state: drag agents and landmarks on the board (at step 0), or type exact
  coordinates. For Reference and Comm, choose which landmark is the target. "Random start" draws a
  start state exactly as the game itself would.
- Press Play: one step per second by default (2 s to 0.2 s in the speed menu). Step back and forth
  with the buttons, the slider or the arrow keys; Space plays and pauses.
- Greedy plays each policy's most likely action. Sampled draws actions like during training
  (the same sample seed always gives the same episode).

## How it works

`server.py` (standard library only) serves the page and a small JSON API. `engine.py` runs the
episode with the repo's own on-policy MPE code, so you watch the environment the models were
trained in. Each network is rebuilt from the exact command it was trained with (`DONE.json` of
the Kaggle runs, the worker flags for Tag). The custom start state is written into the world after
the normal `reset()`.

Check: on random starts, the viewer reproduces the training returns
(B seed 1: Spread −111.7 vs −112.4 in training, Reference −9.8 vs −9.6, Comm −12.0 vs −12.2;
Tag 1.12 vs 1.13 touches per episode).

## Limits

- The number of agents, targets and obstacles is fixed per game: the networks' input size
  depends on it. Positions can be anything within ±3.
- Training episodes were 25 steps. You can run up to 200, but later steps are out of distribution.
- Agents always start at rest, as in the game's own reset.
- In Tag, agents can push into and even through obstacles. That is the double acceleration
  scaling inherited from upstream on-policy (`environment.py` scales the action by `accel`,
  `core.py` multiplies by `mass * accel` again), not a viewer bug.
