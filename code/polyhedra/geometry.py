"""Planes and vertices. Plane i is {p : planes[i] . p = 1} (polar form, d=3 numbers)."""
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]


def random_planes(n: int, rng: np.random.Generator, d: int = 3) -> Array:
    return rng.normal(size=(n, d))


def vertices(planes: Array, tris: Sequence[Sequence[int]]) -> Array:
    """Vertex k is the common point of the three planes of triangle k."""
    return np.array([np.linalg.solve(planes[list(t)], np.ones(3)) for t in tris])


def project(points: Array, normal: Array) -> Array:
    """2D coordinates of points in an orthonormal basis of the plane with this normal."""
    u = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u) / np.linalg.norm(normal)
    return points @ np.column_stack([u, v])
