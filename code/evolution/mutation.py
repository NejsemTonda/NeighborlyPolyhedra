import numpy as np

from evolution.agent import Simple


def gaussian(agent: Simple, rng: np.random.Generator, sigma: float = 0.1, rate: float = 0.2) -> Simple:
    """New agent with N(0, sigma) noise added to each gene with probability rate."""
    g = agent.genome
    return Simple(g + (rng.random(g.shape) < rate) * rng.normal(scale=sigma, size=g.shape))
