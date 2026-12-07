import numpy as np
from numpy.typing import NDArray

from evolution.fitness import Fitness
from evolution.symmetry import Symmetry

Genome = NDArray[np.float64]


class Agent:
    """One individual: a genome, the n planes it decodes to, and its fitness (higher is better)."""
    def __init__(self, genome: Genome):
        self.genome = genome
        self.fitness = float("-inf")  # unevaluated counts as worst
        self.defects: int | None = None

    def planes(self) -> NDArray[np.float64]:
        raise NotImplementedError

    def child(self, genome: Genome) -> "Agent":
        """A new agent of the same kind with another genome."""
        raise NotImplementedError

    def __lt__(self, other: "Agent") -> bool:
        return self.fitness < other.fitness


class Simple(Agent):
    """The genome is the planes themselves, shape (n, 3)."""
    def planes(self) -> NDArray[np.float64]:
        return self.genome

    def child(self, genome: Genome) -> "Simple":
        return Simple(genome)


class Symmetric(Agent):
    """The genome holds one plane per orbit of a symmetry group, so the decoded
    polyhedron is symmetric by construction (see evolution/symmetry.py)."""
    def __init__(self, genome: Genome, sym: Symmetry):
        super().__init__(genome)
        self.sym = sym

    def planes(self) -> NDArray[np.float64]:
        return self.sym.planes(self.genome)

    def child(self, genome: Genome) -> "Symmetric":
        return Symmetric(genome, self.sym)


def new_agent(sym: Symmetry, rng: np.random.Generator, planes: NDArray[np.float64] | None = None) -> Agent:
    """Random agent with this symmetry, or the one closest to the given planes."""
    if sym.order == 1:
        return Simple(rng.normal(size=(sym.n, 3)) if planes is None else planes)
    return Symmetric(rng.normal(size=sym.dim) if planes is None else sym.genome(planes), sym)


def evaluate(agents: list[Agent], fitness: Fitness) -> None:
    """Set fitness and defects of all agents in one batch call of the fitness."""
    values, defects = fitness(np.array([a.planes() for a in agents]))
    for a, f, d in zip(agents, values, defects):
        a.fitness, a.defects = float(f), int(d)
