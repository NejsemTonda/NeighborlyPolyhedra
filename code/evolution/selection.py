import numpy as np

from evolution.agent import Simple


def tournament(population: list[Simple], rng: np.random.Generator, k: int = 3) -> Simple:
    """Best of k individuals drawn at random."""
    return max(population[i] for i in rng.choice(len(population), size=k))
