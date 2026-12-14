"""Makes figures/evolution.gif (and .mp4): all 50 birds of a generation flying
together on the same unseen game, for generations 1, 10, 20, ... 50 (see SHOW_GENS),
then the best bird of the last generation flying on alone.

    python src/make_evolution_video.py
"""
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from ga import GAConfig, run
from game import BIRD_R, BIRD_X, HEIGHT, PIPE_GAP, PIPE_W, WIDTH, play
from network import make_policy
from render import BIRD, FONT_BIG, FONT_SMALL, PIPE, PIPE_EDGE, SKY

ROOT = Path(__file__).resolve().parent.parent
SHOW_SEED = 2_000_000      # the same unseen game for every generation, so they can be compared
STEP = 8                   # keep every 8th frame (plays faster)
PIPES_PER_GEN = 4          # each generation plays until 4 pipes are passed (or all birds crash)
FINALE_PIPES = 30          # the best bird of the last generation then flies this far
SHOW_GENS = [1, 10, 20, 30, 40, 50]   # which generations to show (use range(1, 51) for all)
HOLD_SECONDS = 0.6         # pause at the end of each generation
HOLD = 4                   # frames to pause at the end of each generation
SCALE = 0.5                # output size (smaller file)
FPS = 40


def frame(y, alive, xs, gaps, pipes, gen, total, finale=False):
    img = Image.new("RGB", (WIDTH, HEIGHT), SKY)
    d = ImageDraw.Draw(img)
    for x, g in zip(xs, gaps):
        d.rectangle([x, 0, x + PIPE_W, g - PIPE_GAP / 2], fill=PIPE, outline=PIPE_EDGE, width=3)
        d.rectangle([x, g + PIPE_GAP / 2, x + PIPE_W, HEIGHT], fill=PIPE, outline=PIPE_EDGE, width=3)
    for yi in y[alive]:
        d.ellipse([BIRD_X - BIRD_R, yi - BIRD_R, BIRD_X + BIRD_R, yi + BIRD_R],
                  fill=BIRD, outline=(60, 40, 0), width=2)
    best = int(pipes[alive].max()) if alive.any() else int(pipes.max())
    d.text((WIDTH / 2, 40), str(best), font=FONT_BIG, fill="white", anchor="mm", stroke_width=3, stroke_fill="black")
    d.rectangle([0, HEIGHT - 34, WIDTH, HEIGHT], fill=(40, 40, 40))
    label = (f"Best bird of generation {gen}" if finale
             else f"Generation {gen}/{total}   Alive {int(alive.sum())}/{len(alive)}")
    d.text((WIDTH / 2, HEIGHT - 17), label, font=FONT_SMALL, fill="white", anchor="mm")
    img = img.resize((int(WIDTH * SCALE), int(HEIGHT * SCALE)), Image.LANCZOS)
    return np.asarray(img)


def main():
    cfg = GAConfig()
    pops = {}
    run(cfg, seed=0, on_generation=lambda g, p: pops.__setitem__(g, p))
    out = ROOT / "figures"
    gif = imageio.get_writer(out / "evolution.gif", mode="I", duration=1000 / FPS, loop=0)
    try:
        mp4 = imageio.get_writer(out / "evolution.mp4", fps=FPS, quality=8, macro_block_size=8)
    except Exception as e:  # no ffmpeg: the GIF is still made
        print("mp4 skipped:", e)
        mp4 = None
    n = 0
    for g in SHOW_GENS:
        policy = make_policy(pops[g], cfg.hidden)
        _, _, hist = play(policy, cfg.pop_size, SHOW_SEED, max_pipes=PIPES_PER_GEN, record=True)
        clip = [frame(y, alive, xs, gaps, pipes, g, cfg.generations) for y, alive, xs, gaps, pipes in hist[::STEP]]
        clip += [clip[-1]] * int(HOLD_SECONDS * FPS)
        for f in clip:
            gif.append_data(f)
            if mp4:
                mp4.append_data(f)
        n += len(clip)
    # finale: the best bird of the last generation flies on, alone
    from ga import evaluate
    import numpy as _np
    last = pops[cfg.generations]
    # pick the best bird on 10 separate games (not the game shown), so the choice is fair
    fit, _ = evaluate(last, cfg.hidden, list(range(2_100_000, 2_100_010)), 100)
    best = last[[int(_np.argmax(fit))]]
    _, _, hist = play(make_policy(best, cfg.hidden), 1, SHOW_SEED, max_pipes=FINALE_PIPES, record=True)
    clip = [frame(y, alive, xs, gaps, pipes, cfg.generations, cfg.generations, finale=True)
            for y, alive, xs, gaps, pipes in hist[::STEP]]
    clip += [clip[-1]] * (FPS * 2)
    for f in clip:
        gif.append_data(f)
        if mp4:
            mp4.append_data(f)
    n += len(clip)
    gif.close()
    if mp4:
        mp4.close()
    # shrink the GIF (smaller palette) so it loads quickly on GitHub
    if mp4:
        try:
            import subprocess
            import imageio_ffmpeg
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(out / "evolution.mp4"),
                            "-vf", "fps=25,scale=200:-1:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=32[p];"
                                   "[s1][p]paletteuse=dither=none", "-loop", "0", str(out / "evolution.gif")], check=True)
        except Exception as e:
            print("GIF compression skipped:", e)
    print(f"Saved figures/evolution.gif ({n} frames, {n / FPS:.0f} s)")


if __name__ == "__main__":
    main()
