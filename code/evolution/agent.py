from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

Genome = NDArray[np.float64]

class Agent:
    def __init__(self, genome: Genome):
        self.genome = genome
        self.fitness = float("-inf")  # unevaluated counts as worst

    def eval(self, fitness: Callable[[Genome], float]) -> float:
        self.fitness = fitness(self.genome)
        return self.fitness

    def __lt__(self, other: Agent) -> bool:
        return self.fitness < other.fitness


class Simple(Agent):
    """One individual: a real-valued genome and its fitness (higher is better)."""
    @staticmethod
    def new(size: int, rng: np.random.Generator) -> "Simple":
        return Simple(rng.normal(size=(size,3)))

   
