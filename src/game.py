"""Flappy Bird physics with no graphics, so training is fast.

The whole population plays the SAME pipe layout at the same time (fair
comparison), using numpy arrays: one entry per bird.
"""
import numpy as np

# World settings (in pixels / frames)
WIDTH, HEIGHT = 400, 600
BIRD_X, BIRD_R = 80, 12
GRAVITY, FLAP_VY, MAX_VY = 0.5, -8.0, 10.0
PIPE_W, PIPE_GAP, PIPE_SPACING, PIPE_SPEED = 60, 130, 220, 3.0
GAP_MIN, GAP_MAX = 120, HEIGHT - 120
FRAMES_PER_PIPE = PIPE_SPACING / PIPE_SPEED
N_INPUTS = 4


class PipeTrack:
    """An endless list of pipes generated from a seed."""

    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.xs = [WIDTH + 100.0]
        self.gaps = [self._gap()]
        self.first_id = 0  # id of self.xs[0]; pipes are numbered 0, 1, 2, ...

    def _gap(self):
        return float(self.rng.uniform(GAP_MIN, GAP_MAX))

    def step(self):
        self.xs = [x - PIPE_SPEED for x in self.xs]
        if self.xs[-1] < WIDTH - PIPE_SPACING:
            self.xs.append(self.xs[-1] + PIPE_SPACING)
            self.gaps.append(self._gap())
        if self.xs[0] + PIPE_W < 0:
            self.xs.pop(0)
            self.gaps.pop(0)
            self.first_id += 1
            return True  # a pipe left the screen
        return False

    def next_pipe(self):
        """The first pipe whose right edge is still ahead of the bird."""
        for i, (x, g) in enumerate(zip(self.xs, self.gaps)):
            if x + PIPE_W >= BIRD_X - BIRD_R:
                return x, g, self.first_id + i
        return self.xs[-1], self.gaps[-1], self.first_id + len(self.xs) - 1


def observe(y, vy, pipe_x, gap_y):
    """The 4 inputs each bird's neural network sees (all roughly in [-1, 1])."""
    return np.stack([
        (y - HEIGHT / 2) / (HEIGHT / 2),                  # height of the bird
        vy / MAX_VY,                                       # vertical speed
        np.full_like(y, (pipe_x - BIRD_X) / WIDTH),        # distance to next pipe
        (gap_y - y) / (HEIGHT / 2),                        # how far above/below the gap centre
    ], axis=1)


def play(policy, n_birds, seed, max_pipes=50, record=False):
    """Run one episode for n_birds birds.

    policy(inputs) -> boolean array (True = flap) for the birds still alive.
    Returns (fitness, pipes_passed[, frames]) where fitness = distance flown,
    measured in pipes (so 10.0 = survived as long as it takes to pass 10 pipes).
    """
    track = PipeTrack(seed)
    y = np.full(n_birds, HEIGHT / 2.0)
    vy = np.zeros(n_birds)
    alive = np.ones(n_birds, bool)
    frames_alive = np.zeros(n_birds)
    pipes = np.zeros(n_birds, int)
    max_frames = int(max_pipes * FRAMES_PER_PIPE + (WIDTH + 100 - BIRD_X) / PIPE_SPEED)
    history = [] if record else None

    for _ in range(max_frames):
        if not alive.any():
            break
        px, gap, _ = track.next_pipe()
        idx = np.flatnonzero(alive)
        flap = policy(observe(y[idx], vy[idx], px, gap), idx)
        vy[idx] = np.where(flap, FLAP_VY, np.minimum(vy[idx] + GRAVITY, MAX_VY))
        y[idx] += vy[idx]
        track.step()
        frames_alive[idx] += 1

        # collisions
        px, gap, pipe_id = track.next_pipe()
        out = (y - BIRD_R < 0) | (y + BIRD_R > HEIGHT)
        in_pipe_x = (BIRD_X + BIRD_R > px) & (BIRD_X - BIRD_R < px + PIPE_W)
        hit = in_pipe_x & ((y - BIRD_R < gap - PIPE_GAP / 2) | (y + BIRD_R > gap + PIPE_GAP / 2))
        alive &= ~(out | hit)

        # scoring: the id of the next pipe = number of pipes already passed
        pipes[alive] = pipe_id
        if record:
            history.append((y.copy(), alive.copy(), list(track.xs), list(track.gaps), pipes.copy()))

    fitness = frames_alive / FRAMES_PER_PIPE
    if record:
        return fitness, pipes, history
    return fitness, pipes
