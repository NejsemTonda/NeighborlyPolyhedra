#!/usr/bin/python3
"""Enumerate orientable neighborly triangulations (triangular embeddings of K_n).

Each result is a sorted list of triangles (a, b, c) with a < b < c, in the same
form as the lines of topologies.txt. Only orientable surfaces are produced,
since only those can be realized as polyhedra in R^3.



"""
import itertools
from collections.abc import Iterator, Sequence
import random
import sys

DIGITS = "0123456789abcdefghijklmnopqrstuvwxyz"

# Known numbers of non-isomorphic orientable neighborly triangulations (n=12: Altshuler,
# Bokowski, Schuchert 1996). No complete count is known for n >= 15.
KNOWN_COUNTS = {4: 1, 7: 1, 12: 59}


def neighborly_triangulations(n: int, up_to_isomorphism: bool = True, seed: int | None = None,
                              sym: Sequence[int] | None = None,
                              reversing: bool = False) -> Iterator[list[tuple[int, ...]]]:
    """Yield every orientable neighborly triangulation on n vertices.

    Vertex 0's link is fixed to the cycle 1-2-...-(n-1); every neighborly
    triangulation can be relabeled that way, so nothing is lost. With
    up_to_isomorphism=True each class (relabeling or mirror image) is yielded once,
    in canonical form; duplicates are filtered on the go. A seed randomizes the
    branch order, so different seeds explore different parts of the search.
    If the count for n is in KNOWN_COUNTS, the generator stops as soon as all are
    found instead of exhausting the search tree (which takes far longer).

    With sym (a permutation of the vertices) only triangulations invariant under it
    are produced: triangles are added in whole orbits. reversing=True means sym flips
    the orientation (a mirror-type symmetry). Vertex 0's link is then not fixed, so
    the search is slower; the KNOWN_COUNTS early stop does not apply.
    """
    rng = random.Random(seed) if seed is not None else None
    seen: set[tuple[tuple[int, ...], ...]] = set()
    if n < 4 or (n - 3) * (n - 4) % 12:
        raise ValueError(f"no neighborly triangulation exists for n={n}")

    cnt = [[0] * n for _ in range(n)]        # cnt[a][b]: triangles on edge ab
    third: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(n)]  # third vertices on edge ab
    used = [[False] * n for _ in range(n)]   # oriented edge a->b already used
    tris: list[tuple[int, int, int]] = []
    open_edges: set[tuple[int, int]] = set()                       # edges with exactly one triangle

    def closes_bad_cycle(a: int, b: int, c: int) -> bool:
        # Adding edge b-c to link(a): fine unless it closes a cycle shorter than n-1.
        prev, cur, length = None, b, 0
        while True:
            nxt = [x for x in third[a][cur] if x != prev]
            if not nxt:
                return False
            prev, cur, length = cur, nxt[0], length + 1
            if cur == c:
                return length + 1 != n - 1

    def add(a: int, b: int, c: int) -> None:  # oriented triangle a->b->c
        tris.append((a, b, c))
        for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
            used[x][y] = True
            third[x][y].append(z)
            third[y][x].append(z)
            cnt[x][y] += 1
            cnt[y][x] = cnt[x][y]
            e = (min(x, y), max(x, y))
            (open_edges.add if cnt[x][y] == 1 else open_edges.discard)(e)

    def remove() -> None:
        a, b, c = tris.pop()
        for x, y, _ in ((a, b, c), (b, c, a), (c, a, b)):
            used[x][y] = False
            third[x][y].pop()
            third[y][x].pop()
            cnt[x][y] -= 1
            cnt[y][x] = cnt[x][y]
            e = (min(x, y), max(x, y))
            (open_edges.add if cnt[x][y] == 1 else open_edges.discard)(e)

    def valid(a: int, b: int, c: int) -> bool:  # oriented triangle can be added now
        return (not (used[a][b] or used[b][c] or used[c][a])
                and cnt[a][b] < 2 and cnt[b][c] < 2 and cnt[c][a] < 2
                and not (closes_bad_cycle(a, b, c) or closes_bad_cycle(b, a, c)
                         or closes_bad_cycle(c, a, b)))

    def image(t: tuple[int, int, int]) -> tuple[int, int, int]:
        a, b, c = sym[t[0]], sym[t[1]], sym[t[2]]
        return (a, c, b) if reversing else (a, b, c)

    def add_orbit(t: tuple[int, int, int]) -> int:
        """Add t and its images under sym; number added, or -1 (nothing added) if impossible."""
        orbit, seen_cyc, x = [], set(), t
        while True:
            i = x.index(min(x))
            key = x[i:] + x[:i]
            if key in seen_cyc:
                break
            seen_cyc.add(key)
            orbit.append(x)
            x = image(x)
        for k, x in enumerate(orbit):
            if not valid(*x):
                for _ in range(k):
                    remove()
                return -1
            add(*x)
        return len(orbit)

    def candidates(u: int, v: int) -> list[tuple[int, int, int]]:
        if not used[u][v]:
            u, v = v, u          # existing triangle uses u->v, new one must use v->u
        out: list[tuple[int, int, int]] = []
        for w in range(n):
            if w in (u, v) or cnt[u][w] == 2 or cnt[v][w] == 2:
                continue
            if used[u][w] or used[w][v]:   # new triangle v->u->w keeps orientation
                continue
            if (closes_bad_cycle(u, v, w) or closes_bad_cycle(v, u, w)
                    or closes_bad_cycle(w, u, v)):
                continue
            if sym is not None:  # keep only triangles whose whole orbit fits
                k = add_orbit((v, u, w))
                if k < 0:
                    continue
                for _ in range(k):
                    remove()
            out.append((v, u, w))
        return out

    def search() -> Iterator[list[tuple[int, ...]]]:
        if not open_edges:
            if len(tris) != n * (n - 1) // 3:
                return  # closed up without some vertices (possible only with sym)
            # Every link closed into a full (n-1)-cycle, so the surface is neighborly.
            result = sorted(tuple(sorted(t)) for t in tris)
            if up_to_isomorphism:
                result = canonical_form(result, n)
                if tuple(result) in seen:
                    return
                seen.add(tuple(result))
            yield result
            return
        best: list[tuple[int, int, int]] | None = None
        edges = list(open_edges)
        if rng:
            rng.shuffle(edges)   # random tie-break among equally constrained edges
        for e in edges:          # branch on the most constrained open edge
            c = candidates(*e)
            if best is None or len(c) < len(best):
                best = c
                if not c:
                    return
        assert best is not None
        if rng:
            rng.shuffle(best)
        for t in best:
            k = add_orbit(t) if sym is not None else (add(*t) or 1)
            yield from search()
            for _ in range(k):
                remove()

    if sym is None:
        for i in range(1, n):
            add(0, i, i % (n - 1) + 1)
        limit = KNOWN_COUNTS.get(n) if up_to_isomorphism else None
        yield from itertools.islice(search(), limit)
        return
    firsts = [(0, 1, w) for w in range(2, n)]  # some triangle runs 0 -> 1
    if rng:
        rng.shuffle(firsts)
    for t in firsts:
        k = add_orbit(t)
        if k > 0:
            yield from search()
            for _ in range(k):
                remove()


def sample_triangulations(n: int, seed: int = 0, sym: Sequence[int] | None = None,
                          reversing: bool = False) -> Iterator[list[tuple[int, ...]]]:
    """Endless stream of distinct triangulations, each from a fresh randomized search.

    Restarting per result spreads the sample over the whole search space instead of
    yielding near-identical neighbours from one branch.
    """
    rng = random.Random(seed)
    seen: set[tuple[tuple[int, ...], ...]] = set()
    while True:
        t = next(neighborly_triangulations(n, up_to_isomorphism=False, seed=rng.getrandbits(32),
                                           sym=sym, reversing=reversing), None)
        if t is None:
            return  # no triangulation with this symmetry
        c = tuple(canonical_form(t, n))
        if c not in seen:
            seen.add(c)
            yield list(c)


def canonical_form(tris: Sequence[Sequence[int]], n: int) -> list[tuple[int, ...]]:
    """Smallest sorted triangle list over relabelings that make some vertex's link 1..n-1."""
    third: list[list[list[int]]] = [[[] for _ in range(n)] for _ in range(n)]
    for t in tris:
        for x, y, z in ((t[0], t[1], t[2]), (t[1], t[2], t[0]), (t[2], t[0], t[1])):
            third[x][y].append(z)
            third[y][x].append(z)
    best: list[tuple[int, ...]] | None = None
    for v in range(n):
        for s in range(n):
            if s == v:
                continue
            for first in third[v][s]:        # two directions around the link
                order = [v, s]
                prev, cur = s, first
                while cur != s:
                    order.append(cur)
                    prev, cur = cur, next(x for x in third[v][cur] if x != prev)
                label = {old: new for new, old in enumerate(order)}
                form = sorted(tuple(sorted(label[x] for x in t)) for t in tris)
                if best is None or form < best:
                    best = form
    assert best is not None
    return best


def to_line(tris: Sequence[Sequence[int]], name: str = "no.01") -> str:
    """Format like a topologies.txt line (vertex labels 0-9, a, b, ...)."""
    return name + " " + " ".join("".join(DIGITS[x] for x in t) for t in tris)


if __name__ == "__main__":
    #assert sum(1 for _ in neighborly_triangulations(4)) == 1
    #assert sum(1 for _ in neighborly_triangulations(7)) == 1
    #assert sum(1 for _ in neighborly_triangulations(12)) == 59
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 7
    for i, result in enumerate(neighborly_triangulations(n), 1):
        print(" ".join("".join(DIGITS[x] for x in t) for t in result))
