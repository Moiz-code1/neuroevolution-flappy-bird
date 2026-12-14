"""The genetic algorithm (plus a random-search baseline).

Every part can be switched or turned off, which is what the hyperparameter
and ablation studies need:

selection : "tournament" | "roulette" | "truncation" | "random" (no selection pressure)
crossover : "uniform" | "one_point" | "arithmetic" | "none"
mutation  : Gaussian noise added to each weight with probability mutation_rate
elitism   : the best `elites` genomes are copied unchanged into the next generation
"""
from dataclasses import asdict, dataclass

import numpy as np

from game import play
from network import make_policy, n_weights


@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 50
    budget: int = 2500          # total genome evaluations (pop_size x generations)
    selection: str = "tournament"
    tournament_k: int = 3
    truncation_frac: float = 0.2
    crossover: str = "uniform"
    crossover_rate: float = 0.7
    mutation_rate: float = 0.1  # chance each weight is mutated
    mutation_sigma: float = 0.5  # size of a mutation
    elites: int = 2
    hidden: int = 6
    init_sigma: float = 1.0
    episodes: int = 3           # games played per evaluation (averaged)
    max_pipes: int = 50         # fitness cap during training
    random_search: bool = False

    @property
    def generations(self):
        return self.budget // self.pop_size

    def as_dict(self):
        return asdict(self)


def evaluate(genomes, hidden, seeds, max_pipes):
    """Average fitness over several games. Everyone plays the same games."""
    policy = make_policy(genomes, hidden)
    fit = np.zeros(len(genomes))
    pipes = np.zeros(len(genomes))
    for s in seeds:
        f, p = play(policy, len(genomes), int(s), max_pipes)
        fit += f
        pipes += p
    return fit / len(seeds), pipes / len(seeds)


# ---------------- selection ----------------
def select(fitness, n, cfg, rng):
    """Return indices of n parents."""
    p = len(fitness)
    if cfg.selection == "tournament":
        cand = rng.integers(0, p, size=(n, cfg.tournament_k))
        return cand[np.arange(n), np.argmax(fitness[cand], axis=1)]
    if cfg.selection == "roulette":
        w = fitness - fitness.min() + 1e-6
        return rng.choice(p, size=n, p=w / w.sum())
    if cfg.selection == "truncation":
        top = np.argsort(fitness)[::-1][: max(2, int(p * cfg.truncation_frac))]
        return rng.choice(top, size=n)
    if cfg.selection == "random":
        return rng.integers(0, p, size=n)
    raise ValueError(cfg.selection)


# ---------------- crossover ----------------
def crossover(a, b, cfg, rng):
    """a, b: (n, genes) parent matrices -> (n, genes) children."""
    n, g = a.shape
    do = rng.random(n) < cfg.crossover_rate
    if cfg.crossover == "none":
        return a.copy()
    if cfg.crossover == "uniform":
        mask = rng.random((n, g)) < 0.5
    elif cfg.crossover == "one_point":
        cut = rng.integers(1, g, size=n)
        mask = np.arange(g)[None, :] < cut[:, None]
    elif cfg.crossover == "arithmetic":
        alpha = rng.random((n, 1))
        child = alpha * a + (1 - alpha) * b
        return np.where(do[:, None], child, a)
    else:
        raise ValueError(cfg.crossover)
    child = np.where(mask, a, b)
    return np.where(do[:, None], child, a)


# ---------------- mutation ----------------
def mutate(x, cfg, rng):
    mask = rng.random(x.shape) < cfg.mutation_rate
    return x + mask * rng.normal(0, cfg.mutation_sigma, x.shape)


def run(cfg, seed, log_genomes_at=(), on_generation=None):
    """Run one GA (or random search). Returns per-generation log rows + best genome.

    on_generation(gen, population) is called once per generation (used for the video);
    it does not change the results.
    """
    rng = np.random.default_rng(seed)
    genes = n_weights(cfg.hidden)
    pop = rng.normal(0, cfg.init_sigma, (cfg.pop_size, genes))
    best_genome, best_fit = None, -np.inf
    log, snapshots = [], {}

    for gen in range(cfg.generations):
        seeds = rng.integers(0, 2**31, cfg.episodes)  # new games every generation
        fit, pipes = evaluate(pop, cfg.hidden, seeds, cfg.max_pipes)
        i = int(np.argmax(fit))
        if fit[i] >= best_fit:
            best_fit, best_genome = fit[i], pop[i].copy()
        log.append({
            "generation": gen + 1,
            "evaluations": (gen + 1) * cfg.pop_size,
            "best_fitness": float(fit.max()),
            "mean_fitness": float(fit.mean()),
            "best_pipes": float(pipes.max()),
            "mean_pipes": float(pipes.mean()),
            "best_so_far": float(best_fit),
        })
        if on_generation is not None:
            on_generation(gen + 1, pop.copy())
        if gen + 1 in log_genomes_at:
            snapshots[gen + 1] = pop[i].copy()

        if cfg.random_search:  # baseline: brand new random genomes every generation
            pop = rng.normal(0, cfg.init_sigma, (cfg.pop_size, genes))
            continue

        order = np.argsort(fit)[::-1]
        elites = pop[order[: cfg.elites]]
        n_kids = cfg.pop_size - cfg.elites
        pa = pop[select(fit, n_kids, cfg, rng)]
        pb = pop[select(fit, n_kids, cfg, rng)]
        kids = mutate(crossover(pa, pb, cfg, rng), cfg, rng)
        pop = np.vstack([elites, kids])

    return log, best_genome, snapshots
