"""Planes and vertices. Plane i is {p : planes[i] . p = 1} (polar form, d=3 numbers)."""
import numpy as np


def random_planes(n, rng, d=3):
    return rng.normal(size=(n, d))


def vertices(planes, tris):
    """Vertex k is the common point of the three planes of triangle k."""
    return np.array([np.linalg.solve(planes[list(t)], np.ones(3)) for t in tris])


def project(points, normal):
    """2D coordinates of points in an orthonormal basis of the plane with this normal."""
    u = np.cross(normal, [1.0, 0, 0] if abs(normal[0]) < 0.9 else [0, 1.0, 0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u) / np.linalg.norm(normal)
    return points @ np.column_stack([u, v])
