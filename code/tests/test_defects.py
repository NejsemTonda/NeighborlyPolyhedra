"""Run from code/: python3 -m pytest tests (or python3 -m tests.test_defects)."""
import numpy as np

from polyhedra.defects import count_crossings, count_intersections
from polyhedra.geometry import random_planes, vertices
from polyhedra.topology import load_triangulation, polyhedron


def test_tetrahedron_has_no_defects() -> None:
    tris = load_triangulation(4)
    faces, edges = polyhedron(tris, 4)
    for seed in range(50):  # any 4 generic planes bound a proper tetrahedron
        planes = random_planes(4, np.random.default_rng(seed))
        verts = vertices(planes, tris)
        assert count_crossings(verts, planes, faces) == 0
        assert count_intersections(verts, planes, faces, edges) == 0


def test_combinatorics_n7() -> None:
    faces, edges = polyhedron(load_triangulation(7), 7)
    assert all(len(f) == 6 for f in faces) and len(edges) == 21


if __name__ == "__main__":
    test_tetrahedron_has_no_defects()
    test_combinatorics_n7()
    print("ok")
