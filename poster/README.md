# Poster (group P59)

A0 portrait poster for the poster session on 15 December 2026.

| File | What it is |
|---|---|
| `P59_poster_A0.pdf` | The poster as a PDF (841 × 1189 mm) |
| `P59_poster_A0.pptx` | The same poster in PowerPoint. All text is editable, the charts are images |
| `P59_poster_A0_alternative.pdf`, `.pptx` | Alternative version with our main finding as the headline |
| `figures/` | The charts and task sketches on the poster |
| `scripts/` | The code that draws the charts and builds the PowerPoint file |

## Change the poster

**Text or layout:** edit `P59_poster_A0.pptx` in PowerPoint, then export it as a PDF and commit both files.
Do not run `build_poster.js` afterwards: it overwrites the PowerPoint file.

**Charts or numbers:** rebuild from the repo root.

```bash
# 1. Get the 5×4 runs. They are only on the branch meow-runs until it is merged.
mkdir -p /tmp/poster-runs
git archive origin/meow-runs reproduction_runs | tar -x -C /tmp/poster-runs

# 2. Draw the charts (needs numpy, pandas and matplotlib)
RUNS=/tmp/poster-runs/reproduction_runs python poster/scripts/figures.py

# 3. Build the PowerPoint file (needs Node.js)
cd poster && npm install && npm run build
```

Once `meow-runs` is merged, skip step 1 and leave out `RUNS=...`.

## The alternative version

It has the same charts and sections as `P59_poster_A0`, with these differences:

- The headline is our main finding on a blue banner. The paper's title is in small print below our names.
- The three result boxes at the top are gone, and some text is shorter.
- The BenchMARL text compares only the runs with normalization to the authors' code, and the caption of Figure 4 says
  that 15×4 has 2 BenchMARL seeds.

`scripts/build_poster_alternative.js` builds it (`node scripts/build_poster_alternative.js`, after `npm install`).
`bench_alternative.png` is `bench.png` with the number labels moved away from the markers. No script in this repo draws it.
Print from the PDF: the PowerPoint file needs the font Latin Modern Roman.

## Where the numbers come from

"5×1" means 5 epochs and 1 mini-batch. The final return is the mean of the last 10% of training.

| Section | Data | Seeds |
|---|---|---|
| 2 and 3: Spread, Reference, Comm | `reproduction_runs/` (Comm with ReLU) | 10 |
| 2: paper values | `report/notes/paper_curves.json`, read off Figure 6 of the paper | 10 (paper) |
| 4: policy movement | training logs in `reproduction_runs/spread/` | 10 |
| 4: KL limit | `on-policy/onpolicy/scripts/results/spread_kl/summary.csv` | 3 |
| 5: BenchMARL on Comm | `benchmarl_runs/MPE/simple_speaker_listener/` | 3 (15×4: 2) |
| 5: authors' code at each setting | `reproduction_runs/runs_index.csv` (Comm Tanh); 15×2 and 15×4 from `meow-runs` (`reproduction_runs/comm/tanh/`) | seeds 1–3 |
| 6: Tag with fixed prey | `report/data/tagfixprey_sweep/baseline/` | 3 (5 for 10×1) |

In section 5, the paper's values in the left chart are read off its Figure 1 and written directly in `figures.py`. The right chart compares BenchMARL with our runs of the authors' code (mean ± SD), not with the paper, whose values have no spread over seeds.
The text on the poster, including its numbers, is written in `build_poster.js` and does not update with the data.

## Good to know

- **The KL runs used ReLU, not Tanh.** `kaggle/make_kl_kernels.py` does not pass `--use_ReLU`, and in this code
  passing that flag is what selects Tanh. Replaying the first iterations with ReLU gives exactly the logged returns.
  The poster says ReLU. `report/main.tex` still says Tanh, and the `spread_kl` README lists `--use_ReLU`. Runs with
  and without the limit both used ReLU, so comparing them is fair.
- **Policy movement** is the mean over all updates of |mean probability ratio − 1|, not the mean of |ratio − 1|.
- **The PDF was exported from Keynote.** Export the version for printing from PowerPoint.
