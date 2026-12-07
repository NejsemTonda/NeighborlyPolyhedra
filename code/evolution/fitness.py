"""Fitness functions: how far a set of planes is from a valid polyhedron.

Defects are counted by the rules of polyhedra/defects.py (tests/test_fitness.py checks
this), compiled with numba, about 1000x faster. Two differences: the polyhedron is first
scaled to unit RMS spread around its centroid, so the tolerances are relative, and sides
shorter than EPS count as crossings. Each defect also has a continuous depth, how far the
geometry is from removing it, so a search sees progress on a plateau of equal counts.

Points are tuples, not numpy arrays: numba keeps tuples on the stack, while small
temporary arrays made it ~20x slower.
"""
from collections import namedtuple
from collections.abc import Callable

import numpy as np
from numba import njit, prange

from polyhedra.geometry import Array
from polyhedra.topology import Edge, Face, Triangle

EPS = 1e-3      # segments closer than this cross (reference rule), shorter sides are degenerate
TOL = 1e-3      # an edge hitting a face this close to its boundary is "on" it
CORNER = 3e-3   # ... and this close to a corner it always counts
DEGENERATE = (10**6, 10**6, 1e9)  # (crossings, intersections, depth) of planes with no polyhedron

# fitness(planes of shape (pop, n, 3)) -> (fitness, defects), both of shape (pop,); higher fitness is better
Fitness = Callable[[Array], tuple[Array, Array]]

# The polyhedron's combinatorics as arrays: tris (V,3), faces padded with -1 (n,m),
# their sizes (n,), edges (E,2), inface[f, k] = vertex k lies on face f.
Topology = namedtuple("Topology", "tris faces sizes edges inface")


def compile_topology(tris: list[Triangle], faces: list[Face], edges: list[Edge]) -> Topology:
    padded = np.full((len(faces), max(map(len, faces))), -1, np.int64)
    inface = np.zeros((len(faces), len(tris)), np.bool_)
    for i, f in enumerate(faces):
        padded[i, :len(f)] = f
        inface[i, f] = True
    sizes = np.array([len(f) for f in faces], np.int64)
    return Topology(np.array(tris, np.int64), padded, sizes, np.array(edges, np.int64), inface)


def defects(tris: list[Triangle], faces: list[Face], edges: list[Edge]) -> Fitness:
    """Fitness = minus the number of defects (crossings + intersections); 0 is a valid polyhedron."""
    topo = compile_topology(tris, faces, edges)

    def fitness(planes: Array) -> tuple[Array, Array]:
        count, _ = evaluate_many(planes, topo)
        return -count.astype(float), count

    return fitness


def smooth(tris: list[Triangle], faces: list[Face], edges: list[Edge], w: float = 1.0) -> Fitness:
    """Fitness = -(w * defects + depth). Still 0 exactly for a valid polyhedron, but also
    rewards getting closer to removing a defect."""
    topo = compile_topology(tris, faces, edges)

    def fitness(planes: Array) -> tuple[Array, Array]:
        count, depth = evaluate_many(planes, topo)
        return -(w * count + depth), count

    return fitness


@njit(cache=True, parallel=True, error_model="numpy")
def evaluate_many(planes, topo):
    """evaluate() for each planes[i], in parallel. Returns (defect counts, depths).
    Call it with a whole population: one call from Python costs ~200 us of overhead."""
    counts = np.empty(planes.shape[0], np.int64)
    depths = np.empty(planes.shape[0])
    for i in prange(planes.shape[0]):
        crossings, intersections, depths[i] = evaluate(planes[i], topo)
        counts[i] = crossings + intersections
    return counts, depths


@njit(cache=True, error_model="numpy")
def evaluate(planes, topo):
    """(crossings, intersections, depth) of the polyhedron with these planes."""
    verts = np.empty((topo.tris.shape[0], 3))
    if not vertices(planes, topo.tris, verts):
        return DEGENERATE
    r = spread(verts)
    if not np.isfinite(r) or r > 1e8:
        return DEGENERATE
    verts /= r
    poly = np.empty((topo.faces.shape[1], 2))  # the current face projected to its plane
    crossings, depth = short_sides(verts, topo.edges)
    intersections = 0
    for f in range(topo.faces.shape[0]):
        normal = mul(row(planes, f), r)  # the plane of face f after scaling by 1/r
        u, v = plane_basis(normal)
        size = topo.sizes[f]
        for i in range(size):
            p = row(verts, topo.faces[f, i])
            poly[i, 0], poly[i, 1] = dot(p, u), dot(p, v)
        c, d = polygon_crossings(poly, size)
        crossings += c
        depth += d
        c, d = piercings(f, normal, u, v, poly, verts, topo)
        intersections += c
        depth += d
    if not np.isfinite(depth):
        return DEGENERATE
    return crossings, intersections, depth


@njit(cache=True, error_model="numpy")
def vertices(planes, tris, out):
    """Vertex k = common point of the three planes of triangle k (Cramer's rule).
    Writes into out; False if some three planes have no single common point."""
    for k in range(tris.shape[0]):
        a, b, c = row(planes, tris[k, 0]), row(planes, tris[k, 1]), row(planes, tris[k, 2])
        bc, ca, ab = cross(b, c), cross(c, a), cross(a, b)
        det = dot(a, bc)
        if abs(det) < 1e-12:
            return False
        out[k, 0], out[k, 1], out[k, 2] = div(add(add(bc, ca), ab), det)
    return True


@njit(cache=True)
def spread(verts):
    """RMS distance of the vertices from their centroid. Not distance from the origin: a
    polyhedron collapsing to a point must not look regular (zero sides make every test NaN)."""
    c = verts.sum(axis=0) / verts.shape[0]
    return np.sqrt(((verts - c) ** 2).sum() / verts.shape[0])


@njit(cache=True)
def short_sides(verts, edges):
    """Sides shorter than EPS count as crossings of their polygon."""
    count, depth = 0, 0.0
    for e in range(edges.shape[0]):
        length = norm(sub(row(verts, edges[e, 0]), row(verts, edges[e, 1])))
        if not length > EPS:
            count += 1
            depth += EPS - length if length == length else EPS  # NaN length: full EPS
    return count, depth


@njit(cache=True, error_model="numpy")
def polygon_crossings(poly, size):
    """Pairs of non-adjacent sides of the polygon that cross or nearly touch (reference rule)."""
    count, depth = 0, 0.0
    for i in range(size):
        for j in range(i + 2, size):
            if i == 0 and j == size - 1:
                continue  # adjacent sides share a corner
            a, a2 = pt(poly, i), pt(poly, (i + 1) % size)
            b, b2 = pt(poly, j), pt(poly, (j + 1) % size)
            da, db, ba = sub2(a2, a), sub2(b, b2), sub2(b, a)
            det = cross2(da, db)
            if det * det < 1e-10:  # parallel: crossing if the lines nearly coincide
                off = sub2(ba, mul2(da, dot2(ba, da) / dot2(da, da)))
                if dot2(off, off) < EPS:
                    count += 1
                    depth += EPS
                continue
            t = cross2(ba, db) / det  # position of the crossing point along side a ...
            s = cross2(da, ba) / det  # ... and along side b
            if -EPS < t < 1 + EPS and -EPS < s < 1 + EPS:
                count += 1
                # distance to leaving the counted region (margin included), so it stays > 0
                depth += min(min(t + EPS, 1 + EPS - t) * norm2(da), min(s + EPS, 1 + EPS - s) * norm2(db))
    return count, depth


@njit(cache=True, error_model="numpy")
def piercings(f, normal, u, v, poly, verts, topo):
    """Edges of other faces piercing face f, by the rules of polyhedra.defects.count_intersections:
    a hit on the boundary counts too, unless both edges lie in one other face (then it is
    that face's crossing), and a hit near a corner always counts."""
    count, depth = 0, 0.0
    size = topo.sizes[f]
    nn = norm(normal)
    for e in range(topo.edges.shape[0]):
        k, l = topo.edges[e, 0], topo.edges[e, 1]
        if topo.inface[f, k] or topo.inface[f, l]:
            continue
        pk, pl = row(verts, k), row(verts, l)
        sk, sl = dot(pk, normal) - 1, dot(pl, normal) - 1  # signed, scaled distances to the plane
        if sk * sl >= 0:
            continue  # both endpoints on one side of the plane
        hit3 = add(pk, mul(sub(pl, pk), sk / (sk - sl)))
        hit = (dot(hit3, u), dot(hit3, v))
        side, near_corner, corner_dist, boundary_dist, inside = locate(hit, poly, size)
        to_plane = min(abs(sk), abs(sl)) / nn  # pull the nearer endpoint across the plane
        if side >= 0:
            a, b = topo.faces[f, side], topo.faces[f, (side + 1) % size]
            if not in_one_face(k, l, a, b, topo.inface):
                count += 1
                depth += to_plane
        elif near_corner:
            count += 1
            # leaving the corner zone resolves it; a crossing resolved in another face must pass here
            depth += min(to_plane, CORNER - corner_dist + 1e-4)
        elif inside:
            count += 1
            depth += min(boundary_dist, to_plane)  # or slide the hit out of the polygon
    return count, depth


@njit(cache=True, error_model="numpy")
def locate(h, poly, size):
    """Where point h lies relative to the polygon. Returns (side, near_corner, corner_dist,
    boundary_dist, inside): side = first side within TOL of h at least CORNER from its
    corners (-1 if none); near_corner = some side within TOL but h close to its corner,
    corner_dist = the smallest such corner distance; inside by the even-odd rule."""
    side, near_corner, corner_dist, boundary_dist, inside = -1, False, 1e18, 1e18, False
    for j in range(size):
        a, b = pt(poly, j), pt(poly, (j + 1) % size)
        ab = sub2(b, a)
        t = min(max(dot2(sub2(h, a), ab) / dot2(ab, ab), 0.0), 1.0)
        dist = norm2(sub2(add2(a, mul2(ab, t)), h))  # to the nearest point of side j
        boundary_dist = min(boundary_dist, dist)
        if side < 0 and dist < TOL:
            c = min(norm2(sub2(h, a)), norm2(sub2(h, b)))
            if c >= CORNER:
                side = j
            else:
                near_corner = True
                corner_dist = min(corner_dist, c)
        if (a[1] > h[1]) != (b[1] > h[1]) and h[0] < a[0] + (h[1] - a[1]) * ab[0] / ab[1]:
            inside = not inside
    return side, near_corner, corner_dist, boundary_dist, inside


@njit(cache=True)
def in_one_face(k, l, a, b, inface):
    for g in range(inface.shape[0]):
        if inface[g, k] and inface[g, l] and inface[g, a] and inface[g, b]:
            return True
    return False


@njit(cache=True)
def plane_basis(n):
    """Orthonormal basis (u, v) of the plane with normal n, the same as polyhedra.geometry.project."""
    u = cross(n, (1.0, 0.0, 0.0)) if abs(n[0]) < 0.9 else cross(n, (0.0, 1.0, 0.0))
    u = div(u, norm(u))
    return u, div(cross(n, u), norm(n))


# Vector algebra on tuples: 3D points and (the *2 versions) points in a face's plane.

@njit(inline="always")
def row(a, k):
    return (a[k, 0], a[k, 1], a[k, 2])


@njit(inline="always")
def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


@njit(inline="always")
def sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


@njit(inline="always")
def mul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


@njit(inline="always")
def div(a, s):
    return (a[0] / s, a[1] / s, a[2] / s)


@njit(inline="always")
def dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


@njit(inline="always")
def cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


@njit(inline="always")
def norm(a):
    return np.sqrt(dot(a, a))


@njit(inline="always")
def pt(a, k):
    return (a[k, 0], a[k, 1])


@njit(inline="always")
def add2(a, b):
    return (a[0] + b[0], a[1] + b[1])


@njit(inline="always")
def sub2(a, b):
    return (a[0] - b[0], a[1] - b[1])


@njit(inline="always")
def mul2(a, s):
    return (a[0] * s, a[1] * s)


@njit(inline="always")
def dot2(a, b):
    return a[0] * b[0] + a[1] * b[1]


@njit(inline="always")
def cross2(a, b):
    return a[0] * b[1] - a[1] * b[0]


@njit(inline="always")
def norm2(a):
    return np.sqrt(dot2(a, a))
