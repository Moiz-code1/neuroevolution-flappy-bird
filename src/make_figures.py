"""Turns results/runs/*.json into the poster figures, tables and findings.

    python src/make_figures.py
Outputs go to figures/
"""
import json
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle
from scipy.stats import mannwhitneyu

from experiments import (ABLATION, DEFAULT, FINAL_SEEDS, GRID_RATES, GRID_SEEDS, GRID_SIGMAS,
                         SEEDS, SWEEPS, VAL_SEEDS, combos, load, summarize)
from ga import GAConfig

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "figures"
EXT = "png"  # make_latex_poster.py switches this to "pdf"
ECOLOR = "black"  # error-bar colour (light grey on the dark poster)
C = ["#2a6fdb", "#e0861a", "#2f9e72", "#8e5bd1", "#d64550", "#1aa6b7"]
plt.rcParams.update({
    "font.size": 13, "axes.titlesize": 14, "axes.labelsize": 13,
    "axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 200,
})

FINAL_COLORS = [C[0], C[1], C[2], "black"]  # replaced per run in main()

NICE = {
    "mutation_rate": "Mutation rate", "mutation_sigma": "Mutation size (σ)",
    "pop_size": "Population size", "selection": "Selection method",
    "tournament_k": "Tournament size k", "crossover": "Crossover type",
    "elites": "Elites kept", "hidden": "Hidden neurons",
}


def curves(runs, key="best_so_far"):
    """(evaluations, mean, std) of a log column across runs."""
    m = np.array([[row[key] for row in r["log"]] for r in runs])
    ev = np.array([row["evaluations"] for row in runs[0]["log"]])
    return ev, m.mean(0), m.std(0)


def label(param, v):
    if param == "pop_size":
        return f"{v} (x{DEFAULT.budget // v} gens)"
    if param == "hidden" and v == 0:
        return "0 (perceptron)"
    if param == "crossover":
        return {"one_point": "1-point", "arithmetic": "arithm."}.get(v, v)
    if param == "selection":
        return {"tournament": "tourn."}.get(v, v)
    return str(v).replace("_", "-")


# ------------------------------------------------------------------ figures
def fig_learning(final):
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for (name, runs), col in zip(final.items(), FINAL_COLORS):
        if name == "One-at-a-time tuned":
            continue
        ev, mu, sd = curves(runs)
        ax.plot(ev, mu, color=col, lw=2.5, label=f"{name} (best)")
        ax.fill_between(ev, mu - sd, mu + sd, color=col, alpha=.15)
        if name != "Random search":
            ev, mu, _ = curves(runs, "mean_fitness")
            ax.plot(ev, mu, color=col, lw=1.5, ls="--", label=f"{name} (population avg)")
    ax.set_xlabel("Birds evaluated")
    ax.set_ylabel("Fitness (pipes of distance flown)")
    ax.set_ylim(0, None)
    ax.legend(frameon=False, fontsize=11, loc="upper left")
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_learning.{EXT}")
    plt.close(fig)


def fig_sweeps(table, figsize=(17, 8.2)):
    params = list(SWEEPS)
    fig, axes = plt.subplots(2, 4, figsize=figsize)
    for ax, p in zip(axes.flat, params):
        t = table[table.param == p]
        cols = [C[2] if b else "#9db7e0" for b in t.is_best]
        ax.bar(range(len(t)), t.test_mean, yerr=t.test_std, color=cols, capsize=4,
               error_kw={"lw": 1, "ecolor": ECOLOR})
        ax.set_xticks(range(len(t)), [label(p, v) for v in t.value], rotation=25 if p in ("pop_size", "hidden") else 0,
                      fontsize=15, ha="right" if p in ("pop_size", "hidden") else "center")
        ax.tick_params(axis="y", labelsize=14)
        ax.set_title(NICE[p], fontweight="bold", fontsize=19)
        ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=.3)
        if p in ("mutation_rate", "tournament_k"):
            ax.set_ylabel("Test score (pipes)", fontsize=16)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_sweeps.{EXT}")
    plt.close(fig)


def fig_mutation_curves():
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for v, col in zip(SWEEPS["mutation_rate"], C):
        runs = load(replace(DEFAULT, mutation_rate=v), SEEDS)
        ev, mu, _ = curves(runs)
        ax.plot(ev, mu, lw=2.2, color=col, label=f"rate {v}")
    ax.set_xlabel("Birds evaluated")
    ax.set_ylabel("Best fitness so far")
    ax.legend(frameon=False, fontsize=11)
    ax.grid(alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_mutation_curves.{EXT}")
    plt.close(fig)


def fig_grid():
    m = np.full((len(GRID_RATES), len(GRID_SIGMAS)), np.nan)
    for i, r in enumerate(GRID_RATES):
        for j, s in enumerate(GRID_SIGMAS):
            runs = load(replace(DEFAULT, mutation_rate=r, mutation_sigma=s), GRID_SEEDS)
            if runs:
                m[i, j] = summarize(runs)["test_mean"]
    fig, ax = plt.subplots(figsize=(8, 3.9))
    im = ax.imshow(m, cmap="YlGn", vmin=0, vmax=100, origin="lower", aspect="auto")
    ax.set_xticks(range(len(GRID_SIGMAS)), GRID_SIGMAS)
    ax.set_yticks(range(len(GRID_RATES)), GRID_RATES)
    ax.set_xlabel("Mutation size (σ)")
    ax.set_ylabel("Mutation rate")
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if not np.isnan(m[i, j]):
                ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=17,
                        color="white" if m[i, j] > 65 else "black")
    ax.spines[:].set_visible(False)
    fig.colorbar(im, ax=ax, fraction=.045, label="Test score (pipes)")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_grid.{EXT}")
    plt.close(fig)
    return m


def fig_ablation(abl):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    y = np.arange(len(abl))[::-1]
    cols = [C[0] if n == "Full GA" else ("black" if n == "Random search" else C[4]) for n in abl.name]
    ax.barh(y, abl.test_mean, xerr=abl.test_std, color=cols, capsize=4, error_kw={"lw": 1})
    ax.set_yticks(y, abl.name)
    for yi, v, sd in zip(y, abl.test_mean, abl.test_std):
        ax.text(v + sd + 2, yi, f"{v:.0f}", va="center", fontsize=12, fontweight="bold")
    ax.set_xlim(0, 112)
    ax.set_xlabel("Test score (pipes passed, max 100)")
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_ablation.{EXT}")
    plt.close(fig)


def fig_combos(scores, chosen):
    names = sorted(scores, key=scores.get)
    fig, ax = plt.subplots(figsize=(8, 4.4))
    cols = [C[2] if n == chosen else "#9db7e0" for n in names]
    ax.barh(range(len(names)), [scores[n] for n in names], color=cols)
    ax.set_yticks(range(len(names)), names, fontsize=15)
    for i, n in enumerate(names):
        ax.text(scores[n] + 1, i, f"{scores[n]:.0f}", va="center", fontsize=15, fontweight="bold")
    ax.set_xlabel("Validation test score (pipes, 5 seeds)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_combos.{EXT}")
    plt.close(fig)


def fig_final(final):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    names = list(final)
    data = [[np.mean(r["test_scores"]) for r in final[n]] for n in names]
    ax.boxplot(data, widths=.5, showfliers=False, medianprops={"color": "black"})
    rng = np.random.default_rng(0)
    for i, (d, col) in enumerate(zip(data, FINAL_COLORS), 1):
        ax.scatter(i + rng.uniform(-.12, .12, len(d)), d, color=col, s=45, zorder=3, alpha=.85)
    ax.set_xticks(range(1, len(names) + 1), [n.replace(" ", "\n", 1) for n in names])
    ax.set_ylabel("Test score per run (pipes)")
    ax.set_ylim(0, 105)
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_final.{EXT}")
    plt.close(fig)


def fig_network(hidden=6, fs=12):
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.axis("off")
    ins = ["Bird height", "Vertical speed", "Distance to pipe", "Gap offset"]
    lx, hx, ox = 0.22, 0.55, 0.85
    iy = np.linspace(.85, .15, 4)
    hy = np.linspace(.92, .08, hidden)
    for a in iy:
        for b in hy:
            ax.plot([lx, hx], [a, b], color="#bbb", lw=.8, zorder=1)
    for b in hy:
        ax.plot([hx, ox], [b, .5], color="#bbb", lw=.8, zorder=1)
    for a, t in zip(iy, ins):
        ax.add_patch(Circle((lx, a), .035, color=C[0], zorder=2))
        ax.text(lx - .05, a, t, ha="right", va="center", fontsize=fs)
    for b in hy:
        ax.add_patch(Circle((hx, b), .03, color=C[3], zorder=2))
    ax.add_patch(Circle((ox, .5), .04, color=C[2], zorder=2))
    ax.text(ox, .38, "Flap?\n(> 0.5)", ha="center", va="top", fontsize=fs)
    ax.text(lx, .99, "Inputs", ha="center", va="bottom", fontsize=fs, fontweight="bold")
    ax.text(hx, .99, f"Hidden\n({hidden}, tanh)", ha="center", va="bottom", fontsize=fs, fontweight="bold",
            linespacing=1.0)
    ax.text(ox, .99, "Output", ha="center", va="bottom", fontsize=fs, fontweight="bold")
    ax.set_xlim(-.2, 1)
    ax.set_ylim(0, 1.15)
    ax.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(OUT / f"fig_network.{EXT}")
    plt.close(fig)


# ------------------------------------------------------------------ main
def main():
    OUT.mkdir(exist_ok=True)

    rows = []
    for p, values in SWEEPS.items():
        stats = []
        for v in values:
            runs = load(replace(DEFAULT, **{p: v}), SEEDS)
            if runs:
                stats.append({"param": p, "value": v, **summarize(runs)})
        top = max(s["test_mean"] for s in stats)
        close = [s for s in stats if s["test_mean"] >= top - 2.0]
        best = min(close, key=lambda s: s["solve_evals"])
        for s in stats:
            s["is_best"] = s is best
            s["is_default"] = s["value"] == getattr(DEFAULT, p)
        rows += stats
    sweep = pd.DataFrame(rows)
    sweep.to_csv(OUT / "sweep_table.csv", index=False)

    abl = pd.DataFrame([{"name": n, **summarize(load(c, SEEDS))} for n, c in ABLATION.items()])
    abl.to_csv(OUT / "ablation_table.csv", index=False)

    tuned = GAConfig(**json.loads((ROOT / "results" / "tuned_config.json").read_text()))
    bc = json.loads((ROOT / "results" / "best_config.json").read_text())
    best_name = bc.pop("name")
    best = GAConfig(**bc)
    val_scores = {n: summarize(load(c, VAL_SEEDS))["test_mean"] for n, c in combos(tuned).items()}
    final = {
        "Default GA": load(DEFAULT, FINAL_SEEDS),
        "One-at-a-time tuned": load(tuned, FINAL_SEEDS),
        "Best combination": load(best, FINAL_SEEDS),
        "Random search": load(replace(DEFAULT, random_search=True), FINAL_SEEDS),
    }
    if best == DEFAULT:  # the default won the validation stage: don't list it twice
        del final["Best combination"]
    final_rows = []
    for n, runs in final.items():
        s = summarize(runs)
        all_games = np.concatenate([r["test_scores"] for r in runs])
        s["perfect_games_pct"] = float((all_games >= 100).mean() * 100)
        final_rows.append({"name": n, **s})
    fin = pd.DataFrame(final_rows)
    fin.to_csv(OUT / "final_table.csv", index=False)

    def scores(n):
        return [np.mean(r["test_scores"]) for r in final[n]]

    dd, rd = scores("Default GA"), scores("Random search")
    p_tuned = float(mannwhitneyu(scores("One-at-a-time tuned"), dd, alternative="two-sided").pvalue)
    p_best = (float(mannwhitneyu(scores("Best combination"), dd, alternative="two-sided").pvalue)
              if "Best combination" in final else 1.0)
    p_random = float(mannwhitneyu(dd, rd, alternative="greater").pvalue)

    global FINAL_COLORS
    FINAL_COLORS = [{"Default GA": C[0], "One-at-a-time tuned": C[1], "Best combination": C[2],
                     "Random search": "black"}[n] for n in final]
    fig_learning(final)
    fig_sweeps(sweep)
    fig_mutation_curves()
    grid = fig_grid()
    fig_ablation(abl)
    fig_final(final)
    fig_combos(val_scores, best_name)
    fig_network(best.hidden)

    gi = np.unravel_index(np.nanargmax(grid), grid.shape)
    changed = {k: v for k, v in tuned.as_dict().items() if v != DEFAULT.as_dict()[k]}
    findings = {
        "n_runs": len(list((ROOT / "results" / "runs").glob("*.json"))),
        "tuned_changes": changed,
        "tuned": tuned.as_dict(),
        "best_name": best_name,
        "best_is_default": best == DEFAULT,
        "best": best.as_dict(),
        "best_changes": {k: v for k, v in best.as_dict().items() if v != DEFAULT.as_dict()[k]},
        "val_scores": val_scores,
        "p_best_vs_default": p_best,
        "final": fin.set_index("name").to_dict("index"),
        "p_tuned_vs_default": p_tuned,
        "p_default_vs_random": p_random,
        "grid_best": {"rate": GRID_RATES[gi[0]], "sigma": GRID_SIGMAS[gi[1]], "score": float(grid[gi])},
        "ablation": abl.set_index("name")[["test_mean", "test_std", "solve_evals"]].to_dict("index"),
        "sweep_best": {p: sweep[(sweep.param == p) & sweep.is_best].iloc[0][["value", "test_mean"]].to_dict()
                       for p in SWEEPS},
    }
    (OUT / "findings.json").write_text(json.dumps(findings, indent=2, default=str))
    print(sweep.round(1).to_string(index=False))
    print()
    print(abl.round(1).to_string(index=False))
    print()
    print(fin.round(1).to_string(index=False))
    print(f"\np tuned vs default = {p_tuned:.4f}, p best vs default = {p_best:.4f}, p default>random = {p_random:.4f}")
    print("validation:", {k: round(v, 1) for k, v in val_scores.items()}, "->", best_name)
    print(f"Saved figures and tables in {OUT}")


if __name__ == "__main__":
    main()
