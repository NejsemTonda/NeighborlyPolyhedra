"""Count crossings (a face polygon crossing itself) and intersections (an edge piercing a face)."""
import numpy as np

from polyhedra.geometry import Array, project
from polyhedra.topology import Edge, Face


def _segments_cross(a: Array, b: Array, c: Array, d: Array, eps: float = 1e-3) -> bool:
    """Like Razorcross's solver: near-touching segments (within eps) count as crossing."""
    da, db, ba = b - a, c - d, c - a
    det = da[0] * db[1] - da[1] * db[0]
    if det * det < 1e-10:  # parallel: crossing if the lines nearly coincide
        return bool(np.sum((ba - da * (ba @ da / (da @ da))) ** 2) < eps)
    t = (db[1] * ba[0] - db[0] * ba[1]) / det
    s = (da[0] * ba[1] - da[1] * ba[0]) / det
    return bool(-eps < t < 1 + eps and -eps < s < 1 + eps)


def _edge_hit(p: Array, poly: Array, tol: float = 1e-3, corner: float = 3e-3) -> int | None:
    """Index j if p lies on edge (j, j+1) of poly away from its corners, -1 if it lies
    on an edge near a corner, else None."""
    near = False
    for j, (a, b) in enumerate(zip(poly, np.roll(poly, -1, axis=0))):
        t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
        if np.linalg.norm(a + t * (b - a) - p) < tol:
            if min(np.linalg.norm(p - a), np.linalg.norm(p - b)) >= corner:
                return j
            near = True
    return -1 if near else None


def _inside(p: Array, poly: Array) -> bool:
    """Even-odd rule, so it also works for self-crossing polygons."""
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, list(poly[1:]) + [poly[0]]):
        if (y1 > p[1]) != (y2 > p[1]) and p[0] < x1 + (p[1] - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def count_crossings(verts: Array, planes: Array, faces: list[Face]) -> int:
    total = 0
    for normal, face in zip(planes, faces):
        p = project(verts[face], normal)
        m = len(p)
        for i in range(m):
            for j in range(i + 2, m):
                if i == 0 and j == m - 1:
                    continue  # adjacent edges share a vertex
                total += _segments_cross(p[i], p[(i + 1) % m], p[j], p[(j + 1) % m])
    return total


def count_intersections(verts: Array, planes: Array, faces: list[Face], edges: list[Edge]) -> int:
    """Edges piercing a face. A hit on the face's boundary counts too (too close),
    unless both edges lie in one other face: then it is that face's crossing.
    Differs from Razorcross's solver in one point: a hit near a face corner always counts."""
    face_sets = [set(f) for f in faces]
    total = 0
    for normal, face in zip(planes, faces):
        poly = project(verts[face], normal)
        on_face = set(face)
        for k, l in edges:
            if k in on_face or l in on_face:
                continue
            sk, sl = verts[k] @ normal - 1, verts[l] @ normal - 1
            if sk * sl >= 0:
                continue  # both endpoints on one side of the plane
            hit = verts[k] + (verts[l] - verts[k]) * (sk / (sk - sl))
            p = project(hit, normal)
            j = _edge_hit(p, poly)
            if j is None:
                total += _inside(p, poly)
            elif j == -1:
                # The hit is f∩g∩h, exactly on the line of a side, so the inside test here
                # is decided by rounding; an edge this close to a corner is a near-touch anyway.
                total += 1
            else:
                quad = {k, l, face[j], face[(j + 1) % len(face)]}
                total += not any(quad <= fs for fs in face_sets)
    return total
