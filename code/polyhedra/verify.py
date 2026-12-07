"""Exact (rational arithmetic) check that planes realize the polyhedron without defects.

Independent of defects.py: no tolerances. The float planes are taken as exact rationals,
vertices are solved exactly, then
  1. every face polygon is simple (no two of its sides meet except adjacent ones at their
     common corner),
  2. no edge meets a face it does not belong to (no touching either).
Together these mean the faces form an embedded closed surface.
"""
from fractions import Fraction
from itertools import combinations

import numpy as np

from polyhedra.topology import Edge, Face, Triangle

Q = Fraction
Vec = tuple[Fraction, Fraction, Fraction]

def _dot(a: Vec, b: Vec) -> Fraction:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

def _cross(a: Vec, b: Vec) -> Vec:
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

def _vertex(p: list[Vec]) -> Vec:
    """Solve p[i] . x = 1 for i = 0, 1, 2 (Cramer)."""
    a, b, c = p
    det = _dot(a, _cross(b, c))
    if det == 0:
        raise ValueError("three planes without a common point")
    s = [_cross(b, c), _cross(c, a), _cross(a, b)]
    return tuple((s[0][i] + s[1][i] + s[2][i]) / det for i in range(3))  # type: ignore[return-value]

def _orient(a, b, c) -> int:
    d = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return (d > 0) - (d < 0)

def _on_seg(a, b, p) -> bool:
    return min(a[0], b[0]) <= p[0] <= max(a[0], b[0]) and min(a[1], b[1]) <= p[1] <= max(a[1], b[1])

def _seg_meet(a, b, c, d) -> bool:
    """Closed 2D segments ab and cd share a point."""
    o1, o2, o3, o4 = _orient(a, b, c), _orient(a, b, d), _orient(c, d, a), _orient(c, d, b)
    if o1 != o2 and o3 != o4:
        return True
    return ((o1 == 0 and _on_seg(a, b, c)) or (o2 == 0 and _on_seg(a, b, d))
            or (o3 == 0 and _on_seg(c, d, a)) or (o4 == 0 and _on_seg(c, d, b)))

def _drop(normal: Vec):
    """2D projection dropping the coordinate where the normal is largest (injective on the plane)."""
    k = max(range(3), key=lambda i: abs(normal[i]))
    keep = [i for i in range(3) if i != k]
    return lambda p: (p[keep[0]], p[keep[1]])

def _in_or_on(p, poly) -> bool:
    """Point in closed polygon (boundary counts)."""
    m = len(poly)
    if any(_orient(poly[j], poly[(j + 1) % m], p) == 0 and _on_seg(poly[j], poly[(j + 1) % m], p) for j in range(m)):
        return True
    inside = False
    for j in range(m):
        (x1, y1), (x2, y2) = poly[j], poly[(j + 1) % m]
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside

def problems(planes: np.ndarray, tris: list[Triangle], faces: list[Face], edges: list[Edge]) -> list[str]:
    """Empty list iff the realization is exactly valid."""
    P: list[Vec] = [tuple(Q(float(x)) for x in row) for row in planes]  # type: ignore[misc]
    V = [_vertex([P[i] for i in t]) for t in tris]
    out = []
    for f, face in enumerate(faces):
        pr = _drop(P[f])
        poly = [pr(V[k]) for k in face]
        m = len(poly)
        for i, j in combinations(range(m), 2):
            if j == i + 1 or (i == 0 and j == m - 1):
                continue
            if _seg_meet(poly[i], poly[(i + 1) % m], poly[j], poly[(j + 1) % m]):
                out.append(f"face {f}: sides {i} and {j} meet")
        on = set(face)
        for k, l in edges:
            if k in on or l in on:
                continue
            sk, sl = _dot(P[f], V[k]) - 1, _dot(P[f], V[l]) - 1
            if (sk > 0 and sl > 0) or (sk < 0 and sl < 0):
                continue
            if sk == sl == 0:  # edge lies in the plane
                if any(_seg_meet(pr(V[k]), pr(V[l]), poly[j], poly[(j + 1) % m]) for j in range(m)) \
                        or _in_or_on(pr(V[k]), poly):
                    out.append(f"edge {k}-{l} lies in face {f}")
                continue
            w = sk / (sk - sl)
            hit = tuple(V[k][i] + (V[l][i] - V[k][i]) * w for i in range(3))
            if _in_or_on(pr(hit), poly):
                out.append(f"edge {k}-{l} meets face {f}")
    return out
