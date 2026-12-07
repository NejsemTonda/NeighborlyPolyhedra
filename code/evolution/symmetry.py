"""Symmetric plane arrangements: search only planes invariant under a triangulation automorphism.

An automorphism sigma of the triangulation (a permutation of faces) realized by an
orthogonal map R means planes[sigma(i)] = R planes[i] (plane {p : a.p = 1} maps to
{p : (R a).p = 1}). The genome then holds one plane per orbit of sigma, restricted to
the subspace R^len(orbit) leaves fixed. Orientation-preserving automorphisms of the
surface are realized by rotations, orientation-reversing ones by a mirror or -I.
"""
from collections import deque
from itertools import product

import numpy as np

Triangle = tuple[int, ...]


def orient(tris: list[Triangle]) -> list[Triangle]:
    """Coherently oriented copy of the triangles (adjacent ones traverse their edge oppositely)."""
    by_edge: dict[frozenset, list[int]] = {}
    for k, t in enumerate(tris):
        for j in range(3):
            by_edge.setdefault(frozenset((t[j], t[j - 1])), []).append(k)
    out: list[Triangle | None] = [None] * len(tris)
    out[0] = tuple(tris[0])
    todo = deque([0])
    while todo:
        k = todo.popleft()
        a, b, c = out[k]
        for x, y in ((a, b), (b, c), (c, a)):
            for m in by_edge[frozenset((x, y))]:
                if out[m] is None:
                    z = next(v for v in tris[m] if v not in (x, y))
                    out[m] = (y, x, z)  # neighbour runs the shared edge as y -> x
                    todo.append(m)
    return out


def _cyc(t: Triangle) -> Triangle:
    """Rotate an oriented triangle so its smallest vertex is first."""
    i = t.index(min(t))
    return t[i:] + t[:i]


def automorphisms(tris: list[Triangle], n: int) -> list[tuple[tuple[int, ...], bool]]:
    """All (perm, orientation_preserving) of a neighborly triangulation, identity included.

    In a neighborly triangulation the link of vertex 0 holds every other vertex, so a
    map is fixed by the image of 0, the image of one link neighbour and a direction.
    """
    ot = orient(tris)
    pos = {_cyc(t) for t in ot}
    neg = {_cyc(t[::-1]) for t in ot}

    def link(v: int) -> list[int]:
        nxt = {}
        for t in ot:
            if v in t:
                i = t.index(v)
                nxt[t[(i + 1) % 3]] = t[(i + 2) % 3]
        start = next(iter(nxt))
        cyc = [start]
        while nxt[cyc[-1]] != start:
            cyc.append(nxt[cyc[-1]])
        return cyc

    l0 = link(0)
    result = []
    for v in range(n):
        lv = link(v)
        for s in range(n - 1):
            for d in (1, -1):
                perm = [0] * n
                perm[0] = v
                for i, x in enumerate(l0):
                    perm[x] = lv[(s + d * i) % (n - 1)]
                img = {_cyc(tuple(perm[x] for x in t)) for t in ot}
                if img == pos:
                    result.append((tuple(perm), True))
                elif img == neg:
                    result.append((tuple(perm), False))
    return result


def order(perm: tuple[int, ...]) -> int:
    k, p = 1, list(perm)
    while p != list(range(len(perm))):
        p = [perm[x] for x in p]
        k += 1
    return k


def realizations(perm: tuple[int, ...], preserving: bool) -> list[np.ndarray]:
    """Orthogonal maps R that could realize the automorphism (R^order = I)."""
    k = order(perm)
    if preserving:
        a = 2 * np.pi / k
        return [np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])]
    if k == 2:
        return [np.diag([1.0, 1.0, -1.0]), -np.eye(3)]
    a = 2 * np.pi / k  # rotoreflection of even order k
    return [np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, -1]])]


def _rot(axis, angle: float) -> np.ndarray:
    x, y, z = np.asarray(axis, float) / np.linalg.norm(axis)
    c, s = np.cos(angle), np.sin(angle)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + s * K + (1 - c) * K @ K


def _closure(gens: list[np.ndarray]) -> list[np.ndarray]:
    out = [np.eye(3)]
    for g in out:  # out grows while iterating
        for h in gens:
            m = h @ g
            if not any(np.allclose(m, x) for x in out):
                out.append(m)
    return out


# Non-cyclic finite rotation groups that occur for n=12: D2, D3 and T (= A4).
ROTATION_GROUPS = [_closure([_rot([0, 0, 1], np.pi), _rot([1, 0, 0], np.pi)]),
                   _closure([_rot([0, 0, 1], 2 * np.pi / 3), _rot([1, 0, 0], np.pi)]),
                   _closure([_rot([1, 1, 1], 2 * np.pi / 3), _rot([0, 0, 1], np.pi)])]


def realize_group(perms: list[tuple[int, ...]]) -> list[tuple[tuple[int, ...], np.ndarray]] | None:
    """Pair every permutation of the group with a rotation so that products match, or None."""
    n = len(perms[0])
    ident = tuple(range(n))

    def mul(q, p):  # first p, then q
        return tuple(q[p[i]] for i in range(n))

    gens: list[tuple[int, ...]] = []
    span = {ident}
    for p in perms:  # greedy generating set
        if p not in span:
            gens.append(p)
            frontier, span = [ident], {ident}
            while frontier:
                x = frontier.pop()
                for g in gens:
                    y = mul(g, x)
                    if y not in span:
                        span.add(y)
                        frontier.append(y)
    for G in ROTATION_GROUPS:
        if len(G) != len(perms):
            continue
        for imgs in product(G, repeat=len(gens)):
            phi = {ident: np.eye(3)}
            frontier, ok = [ident], True
            while frontier and ok:
                x = frontier.pop()
                for g, R in zip(gens, imgs):
                    y, m = mul(g, x), R @ phi[x]
                    if y in phi:
                        ok = np.allclose(phi[y], m)
                        if not ok:
                            break
                    else:
                        phi[y] = m
                        frontier.append(y)
            mats = list(phi.values())
            injective = all(not np.allclose(a, b) for k, a in enumerate(mats) for b in mats[:k])
            if ok and len(phi) == len(perms) and injective:
                return list(phi.items())
    return None


class Symmetry:
    """Decode a short genome into n planes invariant under a group of (perm, R) pairs:
    planes[perm[i]] = R planes[i]. Symmetry(perm, R) uses the cyclic group they generate."""

    def __init__(self, perm: tuple[int, ...], R: np.ndarray, group=None):
        n = len(perm)
        self.n, self.perm, self.R = n, perm, R
        if group is None:  # powers of (perm, R)
            group, p, m = [], tuple(range(n)), np.eye(3)
            while True:
                group.append((p, m))
                p, m = tuple(perm[p[i]] for i in range(n)), R @ m
                if p == group[0][0]:
                    break
        self.order = len(group)
        seen: set[int] = set()
        self.orbits: list[tuple[list[int], np.ndarray]] = []  # (orbit, basis of allowed rep planes)
        cols = []
        for i in range(n):
            if i in seen:
                continue
            # a plane fixed by the stabilizer of face i, copied to the orbit by the group
            stab = np.vstack([m - np.eye(3) for p, m in group if p[i] == i])
            _, sv, vt = np.linalg.svd(stab)
            basis = vt[np.r_[sv, np.zeros(3 - len(sv))] < 1e-9]
            where = {}
            for p, m in group:
                where.setdefault(p[i], m)
            seen.update(where)
            self.orbits.append((list(where), basis))
            for b in basis:
                col = np.zeros(3 * n)
                for j, m in where.items():
                    col[3 * j:3 * j + 3] = m @ b
                cols.append(col)
        self.dim = len(cols)
        self.M = np.array(cols).T.reshape(3 * n, self.dim)  # planes.ravel() = M @ genome

    def planes(self, genomes: np.ndarray) -> np.ndarray:
        """(..., dim) genomes -> (..., n, 3) planes."""
        return (genomes @ self.M.T).reshape(*genomes.shape[:-1], self.n, 3)

    def genome(self, planes: np.ndarray) -> np.ndarray:
        """Genome of the symmetric plane set closest to planes (least squares)."""
        return np.linalg.lstsq(self.M, planes.ravel(), rcond=None)[0]


def symmetries(tris: list[Triangle], n: int) -> list[Symmetry]:
    """Identity first, then (automorphism, orthogonal map) with a usable genome, one
    automorphism per conjugacy class (conjugate ones give congruent searches; so do inverses)."""
    auts = automorphisms(tris, n)
    group = [p for p, _ in auts]

    def key(p):
        inv = tuple(sorted(range(n), key=lambda i: p[i]))
        return min(tuple(a[q[i]] for i in sorted(range(n), key=lambda i: a[i])) for a in group for q in (p, inv))

    out = [Symmetry(tuple(range(n)), np.eye(3))]
    seen = set()
    for perm, pres in auts:
        if order(perm) > 1 and key(perm) not in seen:
            seen.add(key(perm))
            for R in realizations(perm, pres):
                s = Symmetry(perm, R)
                if all(len(b) for _, b in s.orbits):  # a face fixed by -I cannot exist
                    out.append(s)
    cyclic_max = max(order(p) for p in group)
    if len(group) > cyclic_max:  # non-cyclic group: also offer the whole group
        g = realize_group(group)
        if g is not None:
            out.append(Symmetry(tuple(range(n)), np.eye(3), group=g))
    return out
