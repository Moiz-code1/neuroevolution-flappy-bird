"""Makes figures/learning.gif: the best bird at generation 1, a middle generation
and the last generation of one GA run, so you can SEE it learn.

    python src/make_gif.py
"""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image

from ga import GAConfig, run
from game import play
from network import make_policy
from render import draw_frame

ROOT = Path(__file__).resolve().parent.parent
GAME_SEED = 2_000_000          # a game none of the birds trained on
MAX_FRAMES = 700               # length of each clip
STEP = 2                       # keep every 2nd frame (smaller file)


def clip(genome, hidden, label, stills):
    policy = make_policy(genome[None, :], hidden)
    _, _, hist = play(policy, 1, GAME_SEED, max_pipes=12, record=True)
    # a still image for the printed poster: just before the crash, or mid-flight
    k = max(0, len(hist) - 8) if len(hist) < MAX_FRAMES else int(MAX_FRAMES * 0.8)
    y, alive, xs, gaps, pipes = hist[k]
    stills.append(draw_frame(y[0], alive[0], xs, gaps, int(pipes[0]), label))
    frames = []
    for y, alive, xs, gaps, pipes in hist[:MAX_FRAMES:STEP]:
        frames.append(np.asarray(draw_frame(y[0], alive[0], xs, gaps, int(pipes[0]), label)))
    last = draw_frame(hist[-1][0][0], hist[-1][1][0], hist[-1][2], hist[-1][3], int(hist[-1][4][0]), label)
    frames += [np.asarray(last)] * 25  # pause at the end of each clip
    return frames


def main():
    cfg = GAConfig()
    gens = (1, 12, cfg.generations)
    _, _, snaps = run(cfg, seed=0, log_genomes_at=gens)
    frames, stills = [], []
    for g in gens:
        frames += clip(snaps[g], cfg.hidden, f"Generation {g}", stills)
    out = ROOT / "figures"
    out.mkdir(exist_ok=True)
    imageio.mimsave(out / "learning.gif", frames, duration=1 / 30, loop=0)
    w, h = stills[0].size
    strip = Image.new("RGB", (w * 3 + 40, h), "white")
    for i, im in enumerate(stills):
        strip.paste(im, (i * (w + 20), 0))
    strip.save(out / "fig_filmstrip.png")
    print(f"Saved {out / 'learning.gif'} ({len(frames)} frames) and fig_filmstrip.png")


if __name__ == "__main__":
    main()
