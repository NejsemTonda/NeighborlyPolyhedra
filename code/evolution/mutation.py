import numpy as np

from evolution.agent import Agent


def gaussian(agent: Agent, rng: np.random.Generator, sigma: float = 0.1, rate: float = 0.2) -> Agent:
    """New agent with N(0, sigma) noise added to each gene with probability rate."""
    g = agent.genome
    return agent.child(g + (rng.random(g.shape) < rate) * rng.normal(scale=sigma, size=g.shape))
