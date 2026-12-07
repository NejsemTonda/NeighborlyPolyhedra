import numpy as np

from evolution.agent import Agent


def uniform(a: Agent, b: Agent, rng: np.random.Generator) -> Agent:
    """New agent taking each row of the genome (a plane, or one gene) from either parent with equal probability."""
    pick = rng.random(len(a.genome)) < 0.5
    genome = a.genome.copy()
    genome[pick] = b.genome[pick]
    return a.child(genome)
