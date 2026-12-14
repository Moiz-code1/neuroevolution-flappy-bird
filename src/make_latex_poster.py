"""Builds the LaTeX version of the poster (same layout style as the course example).

    python src/make_latex_poster.py        ->  poster/poster_latex.pdf (+ poster_latex.tex)

Needs a LaTeX install with pdflatex (TeX Live / MiKTeX), or upload poster/latex/
to Overleaf and compile there. Every number is read from results/runs, so the
poster always matches the data.

Fill in the blanks below (names, email, links) before printing.
"""
import json
import shutil
import subprocess
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

import make_figures as mf
from experiments import (ABLATION, DEFAULT, FINAL_SEEDS, SEEDS, VAL_SEEDS, combos, load, summarize)
from ga import GAConfig

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "poster" / "latex"

# ---------------------------------------------------------------- fill these in
AUTHORS = ["Moiz Khan", "Haider Bdaiwi", "Omar Bdaiwi"]
EMAIL = "mk22xg@brocku.ca"
WEBSITE = "github.com/Moiz-code1/neuroevolution-flappy-bird"
VIDEO_URL = "https://github.com/Moiz-code1/neuroevolution-flappy-bird/blob/main/figures/learning.gif"   # link to learning.gif / video  -> QR code (leave "" for a blank box)
CODE_URL = "https://github.com/Moiz-code1/neuroevolution-flappy-bird"    # link to the GitHub repo       -> QR code
# -----------------------------------------------------------------------------


def make_figures():
    """Poster figures as vector PDFs with a Times-like serif font, matching LaTeX."""
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42,
    })
    mf.OUT, mf.EXT = OUT, "pdf"
    OUT.mkdir(parents=True, exist_ok=True)
    import pandas as pd
    sweep = pd.read_csv(ROOT / "figures" / "sweep_table.csv")
    sweep["value"] = [v if p in ("selection", "crossover") else (float(v) if "." in str(v) else int(v))
                      for p, v in zip(sweep.param, sweep.value)]
    mf.fig_sweeps(sweep, figsize=(14, 7.2))
    mf.fig_grid()
    mf.fig_network(DEFAULT.hidden, fs=17)
    tuned = GAConfig(**json.loads((ROOT / "results" / "tuned_config.json").read_text()))
    final = {
        "Default GA": load(DEFAULT, FINAL_SEEDS),
        "One-at-a-time tuned": load(tuned, FINAL_SEEDS),
        "Random search": load(replace(DEFAULT, random_search=True), FINAL_SEEDS),
    }
    mf.FINAL_COLORS = [mf.C[0], mf.C[1], "black"]
    mf.fig_learning(final)
    shutil.copy(ROOT / "figures" / "fig_filmstrip.png", OUT / "fig_filmstrip.png")
    return tuned, final


def stats(runs):
    s = summarize(runs)
    games = np.concatenate([r["test_scores"] for r in runs])
    s["perfect"] = float((games >= 100).mean() * 100)
    return s


def row(name, s, best, colour=None, bold_name=False):
    cells = [f"{s['test_mean']:.1f}", f"{s['test_std']:.1f}", f"{s['perfect']:.0f}", f"{s['solve_evals']:.0f}"]
    keys = ["test_mean", None, "perfect", "solve_evals"]
    for i, k in enumerate(keys):
        if k and best.get(k) is not None and np.isclose(s[k], best[k]):
            cells[i] = r"\textbf{" + cells[i] + "}"
    nm = r"\textbf{" + name + "}" if bold_name else name
    pre = rf"\rowcolor{{{colour}}}" if colour else ""
    return pre + " & ".join([nm] + cells) + r" \\"


def section(title, items):
    """items: list of (name, stats, colour, bold_name). Bold = best value in the section."""
    best = {
        "test_mean": max(s["test_mean"] for _, s, _, _ in items),
        "perfect": max(s["perfect"] for _, s, _, _ in items),
        "solve_evals": min(s["solve_evals"] for _, s, _, _ in items),
    }
    lines = [r"\midrule", rf"\multicolumn{{5}}{{c}}{{\textbf{{{title}}}}} \\", r"\midrule"]
    lines += [row(n, s, best, c, b) for n, s, c, b in items]
    return "\n".join(lines)


def results_table(final):
    conf = [("Random search", stats(final["Random search"]), None, False),
            ("One-at-a-time tuned", stats(final["One-at-a-time tuned"]), None, False),
            ("Default GA (ours)", stats(final["Default GA"]), "rowblue", True)]
    abl = []
    for n, c in ABLATION.items():
        abl.append((n if n != "Full GA" else "Full GA (ours)", stats(load(c, SEEDS)),
                    "rowblue" if n == "Full GA" else None, n == "Full GA"))
    sw = []
    for label, kw in [("Population 10 ($G{=}250$)", {"pop_size": 10}), ("Population 100 ($G{=}25$)", {"pop_size": 100}),
                      ("Mutation rate $p{=}0.01$", {"mutation_rate": 0.01}), ("Mutation rate $p{=}0.5$", {"mutation_rate": 0.5}),
                      ("Hidden 0 (perceptron)", {"hidden": 0}), ("Hidden 12", {"hidden": 12}),
                      ("Roulette selection", {"selection": "roulette"}), ("Truncation selection", {"selection": "truncation"})]:
        sw.append((label, stats(load(replace(DEFAULT, **kw), SEEDS)), "rowpurple", False))
    sw.insert(0, ("Default GA (ours)", stats(load(DEFAULT, SEEDS)), "rowblue", True))
    return "\n".join([section("Held-out confirmation (10 seeds)", conf),
                      section("Ablation study (5 seeds)", abl),
                      section("Hyperparameter study (5 seeds)", sw)])


def qr_or_box(url):
    if url:
        return rf"\qrcode[height=1.5in]{{{url}}}"
    return (r"\tikz\draw[dashed,line width=2pt,gray] (0,0) rectangle (1.5in,1.5in) "
            r"node[midway,align=center,font=\sffamily\large,text=gray]{QR\\code};")


def main():
    tuned, final = make_figures()
    f = json.loads((ROOT / "figures" / "findings.json").read_text())
    d, r = f["final"]["Default GA"], f["final"]["Random search"]
    t = f["final"]["One-at-a-time tuned"]
    abl = f["ablation"]
    full = abl["Full GA"]["test_mean"]
    sweep = {(p, str(v)): s for p, v, s in
             [(x["param"], x["value"], x["test_mean"]) for x in
              __import__("pandas").read_csv(ROOT / "figures" / "sweep_table.csv").to_dict("records")]}
    val = f["val_scores"]

    tex = (Path(__file__).parent / "poster_template.tex").read_text()
    subs = {
        "AUTHORS": r"$^{1,*}$, ".join(AUTHORS[:1]) + r"$^{1,*}$, " + r"$^{1}$, ".join(AUTHORS[1:]) + r"$^{1}$",
        "EMAIL": EMAIL, "WEBSITE": WEBSITE,
        "NRUNS": str(f["n_runs"]),
        "TABLE": results_table(final),
        "QRVIDEO": qr_or_box(VIDEO_URL), "QRCODE": qr_or_box(CODE_URL),
        "DEF": f"{d['test_mean']:.1f}", "RAND": f"{r['test_mean']:.1f}",
        "PRAND": f"{f['p_default_vs_random']:.4f}",
        "FULL": f"{full:.0f}", "NOMUT": f"{abl['No mutation']['test_mean']:.0f}",
        "NOSEL": f"{abl['No selection']['test_mean']:.0f}", "NOCX": f"{abl['No crossover']['test_mean']:.0f}",
        "NOEL": f"{abl['No elitism']['test_mean']:.0f}",
        "POP100": f"{sweep[('pop_size', '100')]:.0f}", "POP10": f"{sweep[('pop_size', '10')]:.0f}",
        "PERC": f"{sweep[('hidden', '0')]:.0f}",
        "MUT02S": f"{sweep[('mutation_rate', '0.2')]:.0f}", "MUT02V": f"{val['Mutation 0.2']:.0f}",
        "TUNED": f"{t['test_mean']:.1f}", "PTUNED": f"{f['p_tuned_vs_default']:.2f}",
        "VALWIN": f["best_name"], "NCOMBO": str(len(val)),
        "GRIDBEST": f"$p{{=}}{f['grid_best']['rate']}$, $\\sigma{{=}}{f['grid_best']['sigma']}$",
    }
    for k, v in subs.items():
        tex = tex.replace(f"<<{k}>>", v)
    assert "<<" not in tex, tex[tex.index("<<"):tex.index("<<") + 40]
    (OUT / "poster_latex.tex").write_text(tex)

    if shutil.which("pdflatex") is None:
        print(f"Wrote {OUT / 'poster_latex.tex'}. No pdflatex found: upload the poster/latex folder to Overleaf.")
        return
    for _ in range(2):
        res = subprocess.run(["pdflatex", "-interaction=nonstopmode", "poster_latex.tex"],
                             cwd=OUT, capture_output=True, text=True)
    if res.returncode != 0:
        print(res.stdout[-3000:])
        raise SystemExit("LaTeX failed")
    shutil.copy(OUT / "poster_latex.pdf", ROOT / "poster" / "poster_latex.pdf")
    print(f"Poster saved to {ROOT / 'poster' / 'poster_latex.pdf'}")


if __name__ == "__main__":
    main()
