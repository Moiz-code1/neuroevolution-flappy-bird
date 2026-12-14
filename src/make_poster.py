"""Builds the 36 x 24 inch poster PDF from figures/ and findings.json.

    python src/make_poster.py      ->  poster/poster.pdf

Fill in the names (AUTHORS) and the QR code link before printing.
The Findings text is written from your numbers; reword it in your own voice.
"""
import json
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import Frame, Image, KeepInFrame, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"

TITLE = "Learning to Fly: Neuroevolution of Flappy Bird Agents with a Genetic Algorithm"
AUTHORS = "Name: ____________________ &nbsp;&nbsp; Name: ____________________ &nbsp;&nbsp; Name: ____________________"
AFFIL = ("Department of Computer Science, Brock University, St. Catharines, ON, Canada "
         "&nbsp;&middot;&nbsp; COSC 3P71: Introduction to Artificial Intelligence")

W, H = 36 * inch, 24 * inch
RED = colors.HexColor("#c8102e")
INK = colors.HexColor("#1b1b1b")
YELLOW = colors.HexColor("#fdf6dc")
GREEN = colors.HexColor("#e7f5ec")
BLUE = colors.HexColor("#e8f0fb")

body = ParagraphStyle("body", fontName="Helvetica", fontSize=21, leading=28, textColor=INK, spaceAfter=9)
small = ParagraphStyle("small", parent=body, fontSize=18, leading=23)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=30, bulletIndent=4, spaceAfter=5, bulletFontSize=24)
sbullet = ParagraphStyle("sbullet", parent=bullet, fontSize=19, leading=25)
head = ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=34, leading=40, alignment=TA_CENTER, spaceAfter=14)
cap = ParagraphStyle("cap", parent=body, fontSize=18, leading=23, alignment=TA_CENTER, textColor=colors.HexColor("#444"))
box = ParagraphStyle("box", parent=body, alignment=TA_CENTER, backColor=YELLOW, borderPadding=12, spaceBefore=10)
gbox = ParagraphStyle("gbox", parent=box, backColor=GREEN)
mono = ParagraphStyle("mono", parent=body, fontName="Courier", fontSize=18, leading=23, backColor=BLUE,
                      borderPadding=12, spaceBefore=8, spaceAfter=14)

NICE = {
    "mutation_rate": "Mutation rate", "mutation_sigma": "Mutation size σ",
    "pop_size": "Population size", "selection": "Selection", "tournament_k": "Tournament k",
    "crossover": "Crossover", "elites": "Elites", "hidden": "Hidden neurons",
}


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items, style=bullet):
    return [Paragraph(t, style, bulletText="•") for t in items]


def img(name, width):
    path = FIG / name
    iw, ih = ImageReader(str(path)).getSize()
    return Image(str(path), width=width, height=width * ih / iw)


def panel(c, x, y, w, h, flow):
    c.setFillColor(colors.white)
    c.roundRect(x, y, w, h, 28, fill=1, stroke=0)
    pad = 0.35 * inch
    f = Frame(x + pad, y + pad * 0.6, w - 2 * pad, h - 1.3 * pad, showBoundary=0,
              leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    f.addFromList([KeepInFrame(w - 2 * pad, h - 1.3 * pad, flow, mode="shrink")], c)


def table(rows, widths, highlight=None, header_rows=1):
    t = Table(rows, colWidths=widths)
    style = [
        ("FONT", (0, 0), (-1, -1), "Helvetica", 19, 24),
        ("FONT", (0, 0), (-1, header_rows - 1), "Helvetica-Bold", 19, 24),
        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LINEABOVE", (0, 0), (-1, 0), 2, INK),
        ("LINEBELOW", (0, header_rows - 1), (-1, header_rows - 1), 1, INK),
        ("LINEBELOW", (0, -1), (-1, -1), 2, INK),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]
    for r in highlight or []:
        style += [("BACKGROUND", (0, r), (-1, r), GREEN), ("FONT", (0, r), (-1, r), "Helvetica-Bold", 19, 24)]
    t.setStyle(TableStyle(style))
    return t


def fmt(v):
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    return str(v).replace("_", "-")


def main():
    f = json.loads((FIG / "findings.json").read_text())
    sweep = pd.read_csv(FIG / "sweep_table.csv")
    fin = f["final"]
    d, r = fin["Default GA"], fin["Random search"]
    abl = f["ablation"]
    full = abl["Full GA"]["test_mean"]

    out_dir = ROOT / "poster"
    out_dir.mkdir(exist_ok=True)
    c = canvas.Canvas(str(out_dir / "poster.pdf"), pagesize=(W, H))
    c.setTitle(TITLE)
    c.setFillColor(RED)
    c.rect(0, 0, W, H, fill=1, stroke=0)

    m, hh, gap = 0.45 * inch, 3.0 * inch, 0.4 * inch
    c.setFillColor(colors.white)
    c.roundRect(m, H - m - hh, W - 2 * m, hh, 28, fill=1, stroke=0)
    Frame(m + 0.6 * inch, H - m - hh, W - 2 * m - 1.2 * inch, hh - 0.25 * inch, showBoundary=0).addFromList([
        P(TITLE, ParagraphStyle("t", fontName="Helvetica-Bold", fontSize=56, leading=64, alignment=TA_CENTER)),
        Spacer(1, 10),
        P(AUTHORS, ParagraphStyle("a", fontName="Helvetica", fontSize=26, leading=34, alignment=TA_CENTER)),
        P(AFFIL, ParagraphStyle("af", fontName="Helvetica", fontSize=22, leading=30, alignment=TA_CENTER)),
    ], c)

    top = H - m - hh - gap
    colw = (W - 2 * m - 2 * gap) / 3
    xs = [m + i * (colw + gap) for i in range(3)]
    iw = colw - 0.7 * inch
    avail = top - m

    best_name = f["best_name"]
    bcfg = f["best"]
    genes = (4 * bcfg["hidden"] + 2 * bcfg["hidden"] + 1) if bcfg["hidden"] else 5

    # ---------------- column 1: problem, agent, GA
    a1, b1 = 4.8 * inch, 7.3 * inch
    c1 = avail - a1 - b1 - 2 * gap
    panel(c, xs[0], top - a1, colw, a1, [
        P("Problem", head),
        P("Can a computer learn to play a game <b>with no training data and no backpropagation</b>? "
          "<b>Neuroevolution</b> uses a <b>genetic algorithm (GA)</b> to evolve the weights of a neural network: "
          "birds that fly further are more likely to \"reproduce\"."),
        *bullets([
            "Task: Flappy Bird. Every frame, decide to flap or not, to fly through the gaps between pipes.",
            "A GA has many <b>hyperparameters</b>. Which ones matter, and which settings fit this problem best?",
        ]),
        P("<b>Goal:</b> a hyperparameter study + an ablation study of the GA, compared against "
          "a random-search baseline.", box),
    ])
    panel(c, xs[0], top - a1 - gap - b1, colw, b1, [
        P("Agent &amp; Fitness", head),
        img("fig_network.png", iw * 0.66),
        *bullets([
            f"Each bird = a small network (4 inputs → {bcfg['hidden']} tanh → 1 output). "
            f"Its <b>genome</b> = all {genes} weights as one vector.",
            "<b>Fitness</b> = distance flown (in pipes), averaged over 3 games; new random games every "
            "generation, so birds can't memorise a level.",
            "<b>Test score</b> = pipes passed by the best bird on 20 <b>unseen</b> games (max 100).",
        ], sbullet),
    ])
    panel(c, xs[0], m, colw, c1, [
        P("Genetic Algorithm &amp; Protocol", head),
        P("1. Create 50 random genomes<br/>"
          "2. Each bird plays 3 games → fitness<br/>"
          "3. Copy the best 2 unchanged (elitism)<br/>"
          "4. Pick parents by tournament (k = 3)<br/>"
          "5. Uniform crossover (rate 0.7)<br/>"
          "6. Mutate: each weight, prob. 0.1, + N(0, 0.5²)<br/>"
          "7. Repeat until 2,500 birds evaluated", mono),
        *bullets([
            f"<b>{f['n_runs']} GA runs</b>, all at the <b>same budget</b> (2,500 evaluations) and the same seeds.",
            "<b>Stage 1:</b> change one setting at a time (5 seeds) + ablation. "
            "<b>Stage 2:</b> test combinations on <i>validation</i> seeds. "
            "<b>Stage 3:</b> confirm on 10 <i>held-out</i> seeds. Mann-Whitney U test.",
            "Written from scratch in Python + NumPy.",
        ], sbullet),
    ])

    # ---------------- column 2: learning, hyperparameter study, grid
    a2, b2 = 7.9 * inch, 6.95 * inch
    c2 = avail - a2 - b2 - 2 * gap
    panel(c, xs[1], top - a2, colw, a2, [
        P("It Learns!", head),
        img("fig_filmstrip.png", iw * 0.48),
        P("Best bird at generation 1, 12 and 50 on an unseen game. Scan the QR code for the video.", cap),
        img("fig_learning.png", iw * 0.52),
        P("Best fitness so far (mean ± std, 10 seeds). Random search, given the same budget, barely improves.", cap),
    ])
    panel(c, xs[1], top - a2 - gap - b2, colw, b2, [
        P("Hyperparameter Study", head),
        img("fig_sweeps.png", iw),
        P("One setting changed at a time from the default (5 seeds, ± 1 std). "
          "<font color='#2f9e72'><b>Green</b></font> = highest score. Most differences are within the error bars.", cap),
    ])
    panel(c, xs[1], m, colw, c2, [
        P("Mutation Rate × Mutation Size", head),
        img("fig_grid.png", iw * 0.5),
        P("Test score, 3 seeds per cell. Most pairs score 45–60 pipes; "
          "frequent but tiny mutations (rate 0.2, σ = 0.1) do worst.", cap),
    ])

    # ---------------- column 3: ablation, best settings, findings
    a3, b3 = 5.7 * inch, 7.2 * inch
    c3 = avail - a3 - b3 - 2 * gap
    panel(c, xs[2], top - a3, colw, a3, [
        P("Ablation Study", head),
        img("fig_ablation.png", iw * 0.86),
        P("One GA component removed at a time (5 seeds, ± 1 std).", cap),
    ])
    rows = [["Method (10 held-out seeds)", "Test score\n(pipes) ↑", "Perfect\ngames ↑"]]
    for name, v in fin.items():
        rows.append([name, f"{v['test_mean']:.1f} ± {v['test_std']:.1f}", f"{v['perfect_games_pct']:.0f}%"])
    hl = [i + 1 for i, n in enumerate(fin) if n == "Default GA"] if f["best_is_default"] else \
         [i + 1 for i, n in enumerate(fin) if n == "Best combination"]
    panel(c, xs[2], top - a3 - gap - b3, colw, b3, [
        P("Finding the Best Settings", head),
        img("fig_combos.png", iw * 0.66),
        P(f"Stage 2: combinations on validation seeds. Winner: <b>{best_name}</b>.", cap),
        Spacer(1, 6),
        table(rows, [iw * .48, iw * .30, iw * .22], highlight=hl),
        P("Stage 3: perfect game = all 100 pipes passed.", cap),
    ])

    def sweep_score(param, value):
        hit = sweep[(sweep.param == param) & (sweep.value.astype(str) == str(value))]
        return float(hit.test_mean.iloc[0]) if len(hit) else None

    mut02_sweep = sweep_score("mutation_rate", 0.2)
    mut02_val = f["val_scores"].get("Mutation 0.2")
    pop100 = sweep_score("pop_size", 100)
    perceptron = sweep_score("hidden", 0)
    nm, ns = abl["No mutation"]["test_mean"], abl["No selection"]["test_mean"]
    nc, ne = abl["No crossover"]["test_mean"], abl["No elitism"]["test_mean"]
    find = [
        f"<b>The GA really learns:</b> {d['test_mean']:.0f} pipes on unseen games vs. {r['test_mean']:.0f} "
        f"for random search with the same budget (p = {f['p_default_vs_random']:.4f}).",
        f"<b>Mutation + selection are essential:</b> removing them dropped the score from {full:.0f} to "
        f"{nm:.0f} and {ns:.0f}. Crossover ({nc:.0f}) and elitism ({ne:.0f}) mattered much less.",
        f"<b>More generations beat bigger populations:</b> at a fixed budget, 100 birds × 25 generations "
        f"scored only {pop100:.0f}.",
        f"<b>A tiny brain is enough:</b> even a perceptron (no hidden layer) scored {perceptron:.0f}.",
    ]
    if mut02_sweep is not None and mut02_val is not None:
        find.append(
            f"<b>Beware of noise:</b> mutation 0.2 looked best in stage 1 ({mut02_sweep:.0f}) but scored "
            f"{mut02_val:.0f} on new seeds. Combining single-setting \"winners\" did not beat the default "
            f"({fin['One-at-a-time tuned']['test_mean']:.0f} vs {d['test_mean']:.0f}, p = {f['p_tuned_vs_default']:.2f}).")
    if f["best_is_default"]:
        best_box = ("<b>Most fitting settings:</b> population 50, tournament k = 3, uniform crossover 0.7, "
                    "mutation rate 0.1, σ = 0.5, 2 elites, 6 hidden neurons. "
                    "It was robust: no change gave a reliable improvement.")
    else:
        best_box = f"<b>Most fitting settings:</b> {best_name}."
    panel(c, xs[2], m, colw, c3, [
        P("Findings", head),
        *bullets(find, sbullet),
        P(best_box, gbox),
    ])

    c.showPage()
    c.save()
    print(f"Poster saved to {out_dir / 'poster.pdf'}")


if __name__ == "__main__":
    main()
