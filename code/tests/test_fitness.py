"""The numba fitness counts exactly like polyhedra.defects (on scale-normalized planes)."""
import numpy as np

from evolution.fitness import compile_topology, evaluate
from polyhedra.defects import count_crossings, count_intersections
from polyhedra.geometry import vertices
from polyhedra.topology import load_triangulation, polyhedron


def test_fitness_matches_reference() -> None:
    for n in (7, 12):
        tris = load_triangulation(n, 0, cached=True)
        faces, edges = polyhedron(tris, n)
        topo = compile_topology(tris, faces, edges)
        rng = np.random.default_rng(n)
        for _ in range(30):
            planes = rng.normal(size=(n, 3))
            v = vertices(planes, tris)
            planes = planes * np.sqrt(((v - v.mean(0)) ** 2).sum() / len(v))  # unit RMS spread
            v = vertices(planes, tris)
            if min(np.linalg.norm(v[k] - v[l]) for k, l in edges) <= 1e-3:
                continue  # fitness.py also counts short sides; defects.py does not
            c, i, _ = evaluate(planes, topo)
            assert (c, i) == (count_crossings(v, planes, faces), count_intersections(v, planes, faces, edges))
