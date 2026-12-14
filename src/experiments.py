"""Hyperparameter study + ablation study.

    python src/experiments.py            # run everything (resumes if stopped)
    python src/experiments.py --workers 4

Phase 1: change ONE setting at a time from the default config (5 seeds each),
         a mutation-rate x mutation-size grid (3 seeds each), and the ablation
         study (turn off one GA component at a time).
Phase 2: combine the best value from each phase-1 sweep ("one-at-a-time tuned")
         and compare it with the default and random search on 10 NEW seeds.
Phase 3: settings interact, so also try a few COMBINATIONS on separate
         validation seeds, pick the best one there, and confirm it on the same
         10 held-out seeds as phase 2 (the held-out seeds are never used to choose).

Every run is saved as results/runs/<id>.json, so stopping and restarting is safe.
Each run: train with the GA, then test the best bird on 20 unseen games (max 100 pipes).
"""
import argparse
import hashlib
import json
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from ga import GAConfig, run
from game import play
from network import make_policy

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "results" / "runs"
DEFAULT = GAConfig()
SEEDS = list(range(5))
GRID_SEEDS = list(range(3))
FINAL_SEEDS = list(range(100, 110))
VAL_SEEDS = list(range(200, 205))
TEST_GAMES, TEST_MAX_PIPES = 20, 100

SWEEPS = {
    "mutation_rate": [0.01, 0.05, 0.1, 0.2, 0.5],
    "mutation_sigma": [0.1, 0.25, 0.5, 1.0, 2.0],
    "pop_size": [10, 25, 50, 100],
    "selection": ["tournament", "roulette", "truncation"],
    "tournament_k": [2, 3, 5, 10],
    "crossover": ["uniform", "one_point", "arithmetic"],
    "elites": [0, 1, 2, 5],
    "hidden": [0, 2, 6, 12],
}

ABLATION = {
    "Full GA": DEFAULT,
    "No crossover": replace(DEFAULT, crossover="none"),
    "No mutation": replace(DEFAULT, mutation_rate=0.0),
    "No elitism": replace(DEFAULT, elites=0),
    "No selection": replace(DEFAULT, selection="random"),
    "Random search": replace(DEFAULT, random_search=True),
}

GRID_RATES = [0.02, 0.05, 0.1, 0.2, 0.4]
GRID_SIGMAS = [0.1, 0.25, 0.5, 1.0]


def run_id(cfg, seed):
    h = hashlib.md5(json.dumps(cfg.as_dict(), sort_keys=True).encode()).hexdigest()[:10]
    return f"{h}_s{seed}"


def test_genome(genome, hidden):
    policy = make_policy(genome[None, :], hidden)
    return [int(play(policy, 1, 1_000_000 + g, TEST_MAX_PIPES)[1][0]) for g in range(TEST_GAMES)]


def do_run(job):
    cfg, seed = job
    path = RUNS / f"{run_id(cfg, seed)}.json"
    if path.exists():
        return
    log, best, _ = run(cfg, seed)
    scores = test_genome(best, cfg.hidden)
    path.write_text(json.dumps({
        "config": cfg.as_dict(), "seed": seed, "log": log,
        "test_scores": scores, "best_genome": best.tolist(),
    }))


def phase1_jobs():
    jobs = []
    for param, values in SWEEPS.items():
        for v in values:
            jobs += [(replace(DEFAULT, **{param: v}), s) for s in SEEDS]
    jobs += [(cfg, s) for cfg in ABLATION.values() for s in SEEDS]
    jobs += [(replace(DEFAULT, mutation_rate=r, mutation_sigma=g), s)
             for r in GRID_RATES for g in GRID_SIGMAS for s in GRID_SEEDS]
    # remove duplicates (the default config appears in many sweeps)
    seen, unique = set(), []
    for cfg, s in jobs:
        k = run_id(cfg, s)
        if k not in seen:
            seen.add(k)
            unique.append((cfg, s))
    return unique


def load(cfg, seeds):
    out = []
    for s in seeds:
        p = RUNS / f"{run_id(cfg, s)}.json"
        if p.exists():
            out.append(json.loads(p.read_text()))
    return out


def summarize(runs):
    """Mean test score and how fast the training cap was first reached."""
    test = [np.mean(r["test_scores"]) for r in runs]
    cap = runs[0]["config"]["max_pipes"]
    budget = runs[0]["config"]["budget"]
    to_solve = []
    for r in runs:
        hit = [row["evaluations"] for row in r["log"] if row["best_pipes"] >= cap]
        to_solve.append(hit[0] if hit else budget)
    return {
        "test_mean": float(np.mean(test)), "test_std": float(np.std(test)),
        "solve_evals": float(np.mean(to_solve)), "runs": len(runs),
    }


def pick_best(param):
    """Best value of one sweep: highest test score; near-ties broken by speed."""
    rows = []
    for v in SWEEPS[param]:
        runs = load(replace(DEFAULT, **{param: v}), SEEDS)
        if runs:
            rows.append((v, summarize(runs)))
    top = max(r[1]["test_mean"] for r in rows)
    close = [r for r in rows if r[1]["test_mean"] >= top - 2.0]
    return min(close, key=lambda r: r[1]["solve_evals"])[0]


def tuned_config():
    best = {p: pick_best(p) for p in SWEEPS}
    return replace(DEFAULT, **best), best


def combos(tuned):
    return {
        "Default": DEFAULT,
        "One-at-a-time tuned": tuned,
        "Mutation 0.2": replace(DEFAULT, mutation_rate=0.2),
        "Mutation 0.2 + truncation": replace(DEFAULT, mutation_rate=0.2, selection="truncation"),
        "Mutation 0.2 + truncation + pop 25": replace(DEFAULT, mutation_rate=0.2, selection="truncation",
                                                      pop_size=25),
        "Mutation 0.2 + no crossover": replace(DEFAULT, mutation_rate=0.2, crossover="none"),
        "Truncation + pop 25 + hidden 2": replace(DEFAULT, selection="truncation", pop_size=25, hidden=2),
    }


def best_combo(tuned):
    scores = {n: summarize(load(c, VAL_SEEDS))["test_mean"] for n, c in combos(tuned).items()}
    name = max(scores, key=scores.get)
    return name, combos(tuned)[name], scores


def _pool_run(jobs, workers, title):
    todo = [j for j in jobs if not (RUNS / f"{run_id(*j)}.json").exists()]
    print(f"{title}: {len(jobs)} runs, {len(todo)} to do")
    with Pool(workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(do_run, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)

    jobs = phase1_jobs()
    todo = [j for j in jobs if not (RUNS / f"{run_id(*j)}.json").exists()]
    print(f"Phase 1: {len(jobs)} runs, {len(todo)} to do")
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(do_run, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)

    tuned, best = tuned_config()
    print("Tuned settings:", best)
    (ROOT / "results" / "tuned_config.json").write_text(json.dumps(tuned.as_dict(), indent=2))
    final = [(c, s) for c in (DEFAULT, tuned, replace(DEFAULT, random_search=True)) for s in FINAL_SEEDS]
    todo = [j for j in final if not (RUNS / f"{run_id(*j)}.json").exists()]
    print(f"Phase 2: {len(final)} runs, {len(todo)} to do")
    with Pool(args.workers) as pool:
        for i, _ in enumerate(pool.imap_unordered(do_run, todo), 1):
            if i % 10 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)

    _pool_run([(c, s) for c in combos(tuned).values() for s in VAL_SEEDS], args.workers, "Phase 3 (validation)")
    name, best, scores = best_combo(tuned)
    print("Validation scores:", {k: round(v, 1) for k, v in scores.items()})
    print("Best combination:", name)
    (ROOT / "results" / "best_config.json").write_text(json.dumps({"name": name, **best.as_dict()}, indent=2))
    _pool_run([(best, s) for s in FINAL_SEEDS], args.workers, "Phase 3 (confirm on held-out seeds)")
    print("All experiments done.")


if __name__ == "__main__":
    main()
