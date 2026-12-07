from collections.abc import Callable

import numpy as np

from evolution.agent import Genome
from polyhedra.defects import count_crossings, count_intersections
from polyhedra.geometry import vertices
from polyhedra.topology import load_triangulation, polyhedron


def defects(n: int, index: int = 0, cached: bool = False) -> Callable[[Genome], float]:
    """Fitness for genomes of shape (n, 3): minus the number of defects of the decoded solution (0 is perfect)."""
    spec = load_triangulation(n, index, cached)
    faces, edges = polyhedron(spec, n)

    def fitness(genome: Genome) -> float:
        try:
            pts = vertices(genome, spec)
        except np.linalg.LinAlgError:
            return float("-inf")  # degenerate genome cannot be decoded
        return -count_crossings(pts, genome, faces) - count_intersections(pts, genome, faces, edges)

    return fitness
