# Learning to Fly: Neuroevolution of Flappy Bird Agents with a Genetic Algorithm

![All 50 birds of generations 1, 10, 20, 30, 40 and 50](figures/evolution.gif)

*All 50 birds of generations 1, 10, 20, 30, 40 and 50 fly the same unseen game, then the best bird of generation 50 flies on alone. Generation 1 crashes almost straight away; later generations get through the pipes.*

COSC 3P71 final poster project.

A **genetic algorithm (GA)** evolves the weights of a small **neural network** that plays Flappy Bird. No backpropagation and no training data are used. As the TA requested, we run a **hyperparameter study** and an **ablation study** to find the best GA settings, and compare the GA against a **random search** baseline.

Everything is written from scratch in Python + NumPy.

---

## Setup (Windows + VS Code, about 10 minutes)

1. Install **Python 3.11 or newer** from https://www.python.org/downloads/. Tick **"Add python.exe to PATH"** in the installer.
2. Install **VS Code** from https://code.visualstudio.com/.
3. Double-click **`setup_windows.bat`** in this folder. It creates a private environment (`.venv`), installs all the libraries and runs a quick check. You should see "All good!" at the end.
4. In VS Code, use **File > Open Folder** and pick this folder. Click **Install** when it suggests the Python extensions.

**Running things in VS Code**
- **Run and Debug** panel (Ctrl+Shift+D): pick a script from the dropdown (check setup, experiments, figures, GIF, poster, watch) and press F5. You can set breakpoints to step through the GA.
- Or use **Terminal > Run Task…**. "Rebuild figures + poster" runs figures, GIF and poster in order.
- Or use the VS Code terminal, which uses `.venv` automatically: `python src/make_poster.py`

**Mac/Linux:** `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`

## Commands

| Command | What it does | Time |
|---|---|---|
| `python src/experiments.py` | Runs all experiments (252 GA runs). Safe to stop and restart. | ~1.5 hrs on 2 cores; faster with `--workers 4` |
| `python src/make_figures.py` | Graphs + tables + `findings.json` in `figures/` | ~10 s |
| `python src/make_evolution_video.py` | `figures/evolution.gif` + `.mp4`: all 50 birds of generations 1, 10, ..., 50, then the best bird | ~20 s |
| `python src/make_gif.py` | `figures/learning.gif` (generation 1 vs 12 vs 50) + still images for the poster | ~30 s |
| `python src/make_latex_poster.py` | **Main poster:** `poster/poster_latex.pdf` (36 x 24 in, LaTeX, same style as the course example). Needs pdflatex (MiKTeX/TeX Live), or upload `poster/latex/` to Overleaf. | ~20 s |
| `python src/make_poster.py` | Simpler backup poster `poster/poster.pdf` (no LaTeX needed) | ~5 s |
| `python src/watch.py` | Watch the best bird play live (good for the poster session) | - |
| `python src/check_setup.py` | Checks that everything is installed | ~5 s |

The results already in `results/runs/` are the real ones used for the poster. Running `experiments.py` again only fills in anything missing.

## How it works

**Game (`game.py`):** Flappy Bird physics with no graphics so it runs fast. The whole population plays the *same* pipe layout at the same time, which keeps the comparison fair.

**Network (`network.py`):** 4 inputs (bird height, vertical speed, distance to the next pipe, offset from the gap centre) → 6 hidden neurons (tanh) → 1 output (flap if > 0.5). 37 weights in total = the bird's "genome".

**GA (`ga.py`):**
1. 50 random genomes
2. Fitness = distance flown (in pipes), averaged over 3 games; new games each generation
3. Elitism: the best 2 are copied unchanged
4. Tournament selection (k = 3)
5. Uniform crossover (rate 0.7)
6. Gaussian mutation: each weight changes with probability 0.1 by N(0, 0.5²)
7. Repeat until 2,500 birds have been evaluated (50 generations)

**Testing:** after training, the best bird plays 20 games it has never seen (max 100 pipes). The **test score** = average pipes passed.

## Experiments (`experiments.py`)

| Stage | What | Seeds |
|---|---|---|
| 1. Hyperparameter sweeps | One setting changed at a time from the default: mutation rate, mutation size σ, population size, selection method, tournament size, crossover type, number of elites, hidden neurons | 5 each |
| 1. Grid | Mutation rate × mutation size (5 × 4) | 3 each |
| 1. Ablation | Full GA vs. no crossover / no mutation / no elitism / no selection / random search | 5 each |
| 2. Combinations | The default, the "one-at-a-time tuned" config (best value from each sweep) and 5 sensible combinations, tested on *validation* seeds | 5 each (seeds 200-204) |
| 3. Confirmation | Default vs. one-at-a-time tuned vs. random search, on *held-out* seeds never used to choose anything | 10 each (seeds 100-109) |

Fairness rules:
- Every configuration gets the **same budget** of 2,500 evaluations. A population of 10 runs for 250 generations, a population of 100 for 25.
- All configurations use the same seeds.
- Significance is tested with the Mann-Whitney U test.

## Results (what we found)

- **The GA learns:** 47.5 pipes on unseen games vs. 3.6 for random search with the same budget (p = 0.0001).
- **Ablation:** mutation and selection are essential (score drops from 53 to 15 and 12 without them). Crossover (56) and elitism (48) made little difference.
- **Population size:** at a fixed budget, more generations beat bigger populations (100 birds × 25 generations scored 34).
- **Network size:** even a perceptron with no hidden layer scored 52, so the task is nearly linear.
- **Tuning:** settings that looked best one at a time didn't hold up on new seeds (mutation 0.2: 55 → 44). Their combination didn't beat the default (42.9 vs 47.5, p = 0.68). In Stage 2 the **default config won**, so the most fitting settings are: population 50, tournament k = 3, uniform crossover 0.7, mutation rate 0.1, σ = 0.5, 2 elites, 6 hidden neurons.
- **Lesson:** GA results are noisy, so differences under about 10 pipes with 5 seeds aren't reliable. Use more seeds and separate validation and test seeds.

Exact numbers are in `figures/*_table.csv` and `figures/findings.json`.

## Files

```
src/game.py          Flappy Bird physics
src/network.py       neural network (numpy)
src/ga.py            genetic algorithm + random search
src/experiments.py   hyperparameter + ablation studies
src/make_figures.py  graphs, tables, findings.json
src/render.py        draws game frames
src/make_gif.py      learning GIF + poster stills
src/watch.py         live demo window (pygame)
src/make_latex_poster.py + src/poster_template.tex   main LaTeX poster
src/make_poster.py   backup poster PDF (reportlab)
src/check_setup.py   environment check
setup_windows.bat    one-click Windows setup
.vscode/             VS Code settings, run/debug configs and tasks
results/runs/        one JSON per GA run (config, learning curve, test scores, best genome)
figures/             all graphs, tables, GIF
poster/poster.pdf    the poster
```

## Before printing

- [ ] Fill in names, email and links at the top of `src/make_latex_poster.py` (`AUTHORS`, `EMAIL`, `WEBSITE`, `VIDEO_URL`, `CODE_URL`). Setting the URLs puts real QR codes on the poster. Or open `poster/latex/poster_latex.tex` in Overleaf and edit it there.
- [ ] Upload `figures/learning.gif` (to GitHub or YouTube), make a QR code for the link (e.g. at qr-code-generator.com) and stick it on the poster. The "It Learns!" panel mentions it.
- [ ] Read the Findings box and put it in your own words. Check that each number matches `figures/findings.json`.
- [ ] Practise explaining: what a genome is, how fitness works, why random search is the baseline, and what the ablation shows.

## Suggested split for presenting / understanding

| Person | Explains |
|---|---|
| A | The game, the network, the fitness function (`game.py`, `network.py`) |
| B | The GA: selection, crossover, mutation, elitism (`ga.py`) |
| C | The experiments and results: sweeps, grid, ablation, tuned vs default (`experiments.py`, figures) |
