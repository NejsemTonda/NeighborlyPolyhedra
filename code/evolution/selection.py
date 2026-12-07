import numpy as np

from evolution.agent import Agent


def tournament(population: list[Agent], rng: np.random.Generator, k: int = 3) -> Agent:
    """Best of k individuals drawn at random."""
    return max(population[i] for i in rng.choice(len(population), size=k))
