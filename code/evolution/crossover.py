import numpy as np

from evolution.agent import Simple


def uniform(a: Simple, b: Simple, rng: np.random.Generator) -> Simple:
    """New agent taking each row (gene group) from either parent with equal probability."""
    pick = rng.random(len(a.genome)) < 0.5
    return Simple(np.where(pick[:, None], a.genome, b.genome))
