"""Watch the best evolved bird play in a window (good for the poster session demo).

    pip install pygame
    python src/watch.py               # best bird from the best config
    python src/watch.py --seed 7      # a different game layout

Close the window or press Esc to quit.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pygame

from game import HEIGHT, WIDTH, play
from network import make_policy
from render import draw_frame

ROOT = Path(__file__).resolve().parent.parent


def best_saved_bird():
    """Pick the saved bird with the highest test score (from the best config)."""
    path = ROOT / "results" / "best_config.json"
    tuned = json.loads(path.read_text()) if path.exists() else None
    if tuned:
        tuned.pop("name", None)
    best = None
    for p in (ROOT / "results" / "runs").glob("*.json"):
        r = json.loads(p.read_text())
        if tuned and r["config"] != tuned:
            continue
        score = np.mean(r["test_scores"])
        if best is None or score > best[0]:
            best = (score, r)
    if best is None:
        raise SystemExit("No saved birds found. Run:  python src/experiments.py")
    r = best[1]
    return np.array(r["best_genome"]), r["config"]["hidden"], best[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=3_000_000)
    ap.add_argument("--fps", type=int, default=60)
    args = ap.parse_args()

    genome, hidden, score = best_saved_bird()
    print(f"Loaded bird (average test score {score:.1f} pipes). Simulating game...")
    _, pipes, hist = play(make_policy(genome[None, :], hidden), 1, args.seed, max_pipes=200, record=True)
    print(f"This game: {int(pipes[0])} pipes")

    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Neuroevolution Flappy Bird")
    clock = pygame.time.Clock()
    for y, alive, xs, gaps, p in hist:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                pygame.quit()
                return
        img = draw_frame(y[0], alive[0], xs, gaps, int(p[0]), "Best evolved bird")
        screen.blit(pygame.image.frombytes(img.tobytes(), img.size, "RGB"), (0, 0))
        pygame.display.flip()
        clock.tick(args.fps)
    pygame.time.wait(2000)
    pygame.quit()


if __name__ == "__main__":
    main()
