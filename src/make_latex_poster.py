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
OUT = ROOT / "poster" / "latex"  # set per theme in main()

# ---------------------------------------------------------------- fill these in
AUTHORS = [("Moiz Khan", "7566870"), ("Haider Bdaiwi", "7494578"), ("Omar Bdaiwi", "7493919")]
CONTACT = -1     # index of the contact author to mark with *, or -1 for none
EMAIL = "mk22xg@brocku.ca"
REPO_URL = "https://github.com/Moiz-code1/neuroevolution-flappy-bird"   # QR code + link ("" = blank box)
THEME = "dark"   # "dark" or "light"
# -----------------------------------------------------------------------------

THEMES = {
    "light": dict(bg="CC0000", panelbg="FFFFFF", fg="1B1B1B", muted="808080", navy="1F3864", brand="CC0000",
                  accent="D7261E", gold="E8A317", calloutY="FFF4D1", calloutG="E4F2E7", rowblue="E3ECFA",
                  rowpurple="F1E8F8", gfill="E6F4E8", gline="2E7D32", rfill="FCE8E8", rline="C62828",
                  yfill="FFF3D6", yline="D39E00", cfill="E8F0FB", cline="C0504D"),
    "dark": dict(bg="0B1220", panelbg="15213A", fg="E8EEF6", muted="94A3B8", navy="8EC5FF", brand="FF5A5F",
                 accent="FF6B6B", gold="F5B841", calloutY="3B2F10", calloutG="0F3B2C", rowblue="1F3A63",
                 rowpurple="2E2650", gfill="0F3B2C", gline="4ADE80", rfill="3D171B", rline="FF6B6B",
                 yfill="3B2F10", yline="F5B841", cfill="1A3354", cline="8EC5FF"),
}


def colors_block(theme):
    return "\n".join(rf"\definecolor{{{k}}}{{HTML}}{{{v}}}" for k, v in THEMES[theme].items())


def make_figures():
    """Poster figures as vector PDFs with a Times-like serif font, matching LaTeX."""
    matplotlib.rcParams.update({
        "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "stix", "pdf.fonttype": 42,
    })
    if THEME == "dark":
        fg = "#" + THEMES["dark"]["fg"]
        matplotlib.rcParams.update({
            "text.color": fg, "axes.labelcolor": fg, "xtick.color": fg, "ytick.color": fg,
            "axes.edgecolor": "#94A3B8", "figure.facecolor": "none", "axes.facecolor": "none",
            "savefig.transparent": True, "grid.color": "#94A3B8",
        })
        mf.ECOLOR = "#CBD5E1"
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
    mf.FINAL_COLORS = [mf.C[0], mf.C[1], "#CBD5E1" if THEME == "dark" else "black"]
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
                      ("Mutation rate $p{=}0.5$", {"mutation_rate": 0.5}),
                      ("Hidden 0 (perceptron)", {"hidden": 0}), ("Truncation selection", {"selection": "truncation"})]:
        sw.append((label, stats(load(replace(DEFAULT, **kw), SEEDS)), "rowpurple", False))
    sw.insert(0, ("Default GA (ours)", stats(load(DEFAULT, SEEDS)), "rowblue", True))
    return "\n".join([section("Held-out confirmation (10 seeds)", conf),
                      section("Ablation study (5 seeds)", abl),
                      section("Hyperparameter study (5 seeds)", sw)])


def qr_or_box(url):
    if url:
        return rf"\qrcode[height=1.5in]{{{url}}}"
    return (r"\tikz\draw[dashed,line width=2pt,gray] (0,0) rectangle (1.55in,1.55in) "
            r"node[midway,align=center,font=\sffamily\large,text=gray]{QR\\code};")


def author_block():
    names = " & ".join(
        r"{\sffamily\fontsize{32}{38}\selectfont " + n + (r"$^{*}$" if i == CONTACT else "") + "}"
        for i, (n, _) in enumerate(AUTHORS))
    nums = " & ".join(r"{\sffamily\fontsize{20}{24}\selectfont\textcolor{gray}{" + (sn or "") + "}}"
                      for _, sn in AUTHORS)
    return names + r" \\[2pt] " + nums


def contact_line():
    star = r"$^{*}$\," if CONTACT >= 0 else ""
    return (star + r"\ding{41}\; " + EMAIL) if EMAIL else ""


def main():
    import argparse
    global THEME, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--theme", choices=list(THEMES), default=THEME)
    THEME = ap.parse_args().theme
    OUT = ROOT / "poster" / ("latex" if THEME == "light" else f"latex_{THEME}")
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
        "COLORS": colors_block(THEME),
        "AUTHORBLOCK": author_block(),
        "CONTACT": contact_line(),
        "NRUNS": str(f["n_runs"]),
        "TABLE": results_table(final),
        "QRCODE": qr_or_box(REPO_URL),
        "RESH": "10.0in", "FINDH": "5.98in", "REFH": "2.86in",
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
    name = "poster_latex.pdf" if THEME == "light" else f"poster_{THEME}.pdf"
    shutil.copy(OUT / "poster_latex.pdf", ROOT / "poster" / name)
    print(f"Poster saved to {ROOT / 'poster' / name}")


if __name__ == "__main__":
    main()
