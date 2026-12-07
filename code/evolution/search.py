#!/usr/bin/python3
"""CMA-ES restarts on plane arrangements of one topology, optionally symmetric.

Cost = w * (crossings + intersections) + depth (evolution/fast.py). Each restart starts
from random planes; the best result is saved as OBJ + .npy, and a zero-defect one is
checked exactly (polyhedra/verify.py) before it is reported as found.

Run from code/:  python3 -m evolution.search -n 7 --sym 1 -r 20
                 python3 -m evolution.search --repo 42 --list-sym
"""
import argparse
import time
from pathlib import Path

import cma
import numpy as np

from evolution.fast import compile_topology, evaluate_many
from evolution.symmetry import Symmetric, automorphisms, order, realize_group, realizations
from polyhedra.geometry import vertices
from polyhedra.objfile import save_obj
from polyhedra.topology import load_triangulation, polyhedron
from polyhedra.verify import problems

REPO_TOPOLOGIES = Path(__file__).parent.parent / "tmp/NeighborlyPolyhedra/topologies.txt"


def repo_topology(index: int, path: Path = REPO_TOPOLOGIES) -> list[tuple[int, ...]]:
    """index-th (0-based) line of a topologies.txt-style file (optional "no.XX" name first)."""
    line = [l for l in Path(path).read_text().splitlines() if l.strip()][index]
    return [tuple(int(c, 36) for c in t) for t in line.split() if len(t) == 3]


def symmetries(tris, n: int) -> list[Symmetric]:
    """Identity first, then (automorphism, orthogonal map) with a usable genome, one
    automorphism per conjugacy class (conjugate ones give congruent searches; so do inverses)."""
    auts = automorphisms(tris, n)
    group = [p for p, _ in auts]

    def key(p):
        inv = tuple(sorted(range(n), key=lambda i: p[i]))
        return min(tuple(a[q[i]] for i in sorted(range(n), key=lambda i: a[i])) for a in group for q in (p, inv))

    out = [Symmetric(tuple(range(n)), np.eye(3))]
    seen = set()
    for perm, pres in auts:
        if order(perm) > 1 and key(perm) not in seen:
            seen.add(key(perm))
            for R in realizations(perm, pres):
                s = Symmetric(perm, R)
                if all(len(b) for _, b in s.orbits):  # a face fixed by -I cannot exist
                    out.append(s)
    cyclic_max = max(order(p) for p in group)
    if len(group) > cyclic_max:  # non-cyclic group: also offer the whole group
        g = realize_group(group)
        if g is not None:
            out.append(Symmetric(tuple(range(n)), np.eye(3), group=g))
    return out


def run(topo, S: Symmetric, seed: int, budget: int, popsize: int, sigma: float, w: float, x0=None):
    """One CMA-ES run from x0 (random if None). Returns (best count, best planes, evaluations)."""
    rng = np.random.default_rng(seed)
    es = cma.CMAEvolutionStrategy(rng.normal(size=S.dim) if x0 is None else x0, sigma, {
        'seed': seed + 1, 'verbose': -9, 'maxfevals': budget, 'popsize': popsize,
        'tolfun': 0, 'tolx': 1e-9})
    best, best_planes = 10**9, None
    while not es.stop():
        X = np.array(es.ask())
        P = S.planes(X)
        c, d = evaluate_many(P, *topo)
        es.tell(list(X), list(w * c + d))
        i = c.argmin()
        if c[i] < best:
            best, best_planes = int(c[i]), P[i]
        if best == 0:
            break
    return best, best_planes, es.countevals


def main(args: argparse.Namespace) -> None:
    if args.file:
        tris = repo_topology(args.topology, args.file)
        n, name = max(map(max, tris)) + 1, f"{Path(args.file).stem}_{args.topology}"
    elif args.repo is not None:
        n, tris, name = 12, repo_topology(args.repo), f"repo{args.repo}"
    else:
        n, tris, name = args.n, load_triangulation(args.n, args.topology, True), f"n{args.n}t{args.topology}"
    faces, edges = polyhedron(tris, n)
    topo = compile_topology(tris, faces, edges)
    syms = symmetries(tris, n)
    if args.list_sym:
        for i, s in enumerate(syms):
            print(i, "order", s.order, "dim", s.dim, "perm", s.perm, "R diag", np.round(np.diag(s.R), 2))
        return
    S = syms[args.sym]
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    best_all, t0, x0 = 10**9, time.time(), None
    if args.init:  # basin hopping: every restart starts from the best planes so far
        x0 = np.linalg.lstsq(S.M, np.load(args.init).ravel(), rcond=None)[0]
    for r in range(args.restarts):
        seed = args.seed + r
        best, planes, evals = run(topo, S, seed, args.budget, args.pop, args.sigma, args.w, x0)
        if args.init and best <= best_all:
            x0 = np.linalg.lstsq(S.M, planes.ravel(), rcond=None)[0]
        print(f"{name} sym{args.sym} seed {seed}: {best} defects, {evals} evals, {time.time() - t0:.0f}s", flush=True)
        if best < best_all or best == 0:
            best_all = best
            stem = out / f"{name}_sym{args.sym}_d{best}_s{seed}"
            np.save(stem.with_suffix(".npy"), planes)
            save_obj(stem.with_suffix(".obj"), vertices(planes, tris), faces)
            if best == 0:
                bad = problems(planes, tris, faces, edges)
                print("  exact check:", "VALID" if not bad else bad, flush=True)
                if not bad and args.stop:
                    break
    print(f"{name} sym{args.sym}: best {best_all}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-n", type=int, default=7, help="faces; topology from triangulations/trian{n}.txt")
    p.add_argument("-t", "--topology", type=int, default=0, help="line of trian{n}.txt or --file")
    p.add_argument("--file", help="topologies file (lines of base-36 triples); -t picks the line")
    p.add_argument("--repo", type=int, help="use line REPO (0-based) of the reference repo's topologies.txt (n=12)")
    p.add_argument("--sym", type=int, default=0, help="symmetry index from --list-sym (0 = none)")
    p.add_argument("--list-sym", action="store_true")
    p.add_argument("-r", "--restarts", type=int, default=10)
    p.add_argument("-b", "--budget", type=int, default=10000, help="evaluations per restart")
    p.add_argument("-p", "--pop", type=int, default=64)
    p.add_argument("--sigma", type=float, default=0.5)
    p.add_argument("-w", type=float, default=1.0, help="weight of the defect count against depth")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--stop", action="store_true", help="stop at the first valid polyhedron")
    p.add_argument("--init", metavar="FILE.npy", help="refine saved planes instead of starting at random")
    p.add_argument("-o", "--out", default="results")
    main(p.parse_args())
