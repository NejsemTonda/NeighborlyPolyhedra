"""Automorphisms, symmetric decoding and the exact verifier."""
import numpy as np

from evolution.fast import compile_topology, evaluate
from evolution.symmetry import Symmetric, automorphisms, order, realizations
from polyhedra.topology import load_triangulation, polyhedron
from polyhedra.verify import problems

# A Szilassi polyhedron found by evolution.search (n=7, C2 symmetry), rounded to 6 digits.
SZILASSI = np.array([[0.0, 0.0, -0.911928], [-1.112383, -0.546935, 0.252139], [-0.612044, -1.769985, 1.501343],
                     [1.482634, -0.346603, -0.549815], [1.112383, 0.546935, 0.252139],
                     [0.612044, 1.769985, 1.501343], [-1.482634, 0.346603, -0.549815]])


def test_automorphism_group_orders() -> None:
    assert len(automorphisms(load_triangulation(4, 0, True), 4)) == 24   # S4
    assert len(automorphisms(load_triangulation(7, 0, True), 7)) == 42   # Möbius torus


def test_symmetric_planes_are_invariant() -> None:
    tris = load_triangulation(7, 0, True)
    for perm, pres in automorphisms(tris, 7):
        for R in realizations(perm, pres):
            S = Symmetric(perm, R)
            P = S.planes(np.random.default_rng(0).normal(size=S.dim))
            assert np.allclose(P[list(perm)], P @ R.T)


def test_szilassi_is_valid() -> None:
    tris = load_triangulation(7, 0, True)
    faces, edges = polyhedron(tris, 7)
    assert problems(SZILASSI, tris, faces, edges) == []
    assert evaluate(SZILASSI, *compile_topology(tris, faces, edges))[:2] == (0, 0)


def test_random_planes_are_invalid() -> None:
    tris = load_triangulation(7, 0, True)
    faces, edges = polyhedron(tris, 7)
    assert problems(np.random.default_rng(1).normal(size=(7, 3)), tris, faces, edges)


def test_symmetric_generator() -> None:
    from triangulations.neighborly import neighborly_triangulations, sample_triangulations
    for sym in [(0, 2, 3, 1, 5, 6, 4), (1, 2, 3, 4, 5, 6, 0)]:  # C3 fixing face 0, C7
        assert len(list(neighborly_triangulations(7, sym=sym))) == 1
    sym = (1, 2, 3, 0, 5, 6, 7, 4, 9, 10, 11, 8)  # order-4 rotoreflection type, n=12
    tris = next(sample_triangulations(12, seed=0, sym=sym, reversing=True))
    assert any(order(p) == 4 and not pres for p, pres in automorphisms(tris, 12))


def test_tetrahedral_group_n12() -> None:
    from evolution.search import repo_topology, symmetries
    S = symmetries(repo_topology(57), 12)[-1]  # automorphism group A4, realized by rotations
    assert S.order == 12 and S.dim == 3
    P = S.planes(np.random.default_rng(0).normal(size=3))
    assert len({tuple(np.round(p, 9)) for p in P}) == 12
