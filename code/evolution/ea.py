#!/usr/bin/python3
"""Search plane sets of one topology for a polyhedron without defects, optionally symmetric.

Restarts of CMA-ES (default) or of a generational EA, on the fitness evolution.fitness.smooth.
The best agent of each improving restart is saved as OBJ + .npy, and a zero-defect one is
checked exactly (polyhedra/verify.py) before it is reported as found.

Run from code/:  venv/bin/python -m evolution.ea -n 7 --sym 3 -r 20
                 venv/bin/python -m evolution.ea --repo 42 --list-sym
"""
import argparse
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import cma
import numpy as np

from evolution.agent import Agent, evaluate, new_agent
from evolution.crossover import uniform
from evolution.fitness import Fitness, smooth
from evolution.mutation import gaussian
from evolution.selection import tournament
from evolution.symmetry import symmetries
from polyhedra.geometry import vertices
from polyhedra.objfile import save_obj
from polyhedra.topology import load_triangulation, polyhedron, repo_topology
from polyhedra.verify import problems
from polyhedra.view import show


def evolve(fitness: Fitness, init: Callable, select: Callable, crossover: Callable,
           mutate: Callable, pop_size: int, generations: int) -> Agent:
    """Generational EA keeping the best individual; maximizes fitness. Returns the best individual."""
    population = [init() for _ in range(pop_size)]
    evaluate(population, fitness)
    for _ in range(generations):
        population.sort(reverse=True)
        if population[0].defects == 0:
            break
        children = [mutate(crossover(select(population), select(population))) for _ in range(pop_size - 1)]
        evaluate(children, fitness)
        population = population[:1] + children
    return max(population)


def cma_es(fitness: Fitness, start: Agent, sigma: float, budget: int, pop_size: int, seed: int) -> Agent:
    """CMA-ES from the start agent's genome. Returns the agent with the fewest defects seen."""
    es = cma.CMAEvolutionStrategy(start.genome.ravel(), sigma, {
        'seed': seed, 'verbose': -9, 'maxfevals': budget, 'popsize': pop_size,
        'tolfun': 0, 'tolx': 1e-9})
    best = None
    while not es.stop():
        X = es.ask()
        agents = [start.child(x.reshape(start.genome.shape)) for x in X]
        evaluate(agents, fitness)
        es.tell(X, [-a.fitness for a in agents])
        a = min(agents, key=lambda a: a.defects)
        if best is None or a.defects < best.defects:
            best = a
        if best.defects == 0:
            break
    return best


def main(args: argparse.Namespace) -> None:
    if args.file:
        tris = repo_topology(args.topology, args.file)
        n, name = max(map(max, tris)) + 1, f"{Path(args.file).stem}_{args.topology}"
    elif args.repo is not None:
        n, tris, name = 12, repo_topology(args.repo), f"repo{args.repo}"
    else:
        n, tris, name = args.n, load_triangulation(args.n, args.topology, True), f"n{args.n}t{args.topology}"
    faces, edges = polyhedron(tris, n)
    syms = symmetries(tris, n)
    if args.list_sym:
        for i, s in enumerate(syms):
            print(i, "order", s.order, "dim", s.dim, "perm", s.perm, "R diag", np.round(np.diag(s.R), 2))
        return
    sym = syms[args.sym]
    fitness = smooth(tris, faces, edges, args.w)
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    best_all, t0 = 10**9, time.time()
    start = np.load(args.init) if args.init else None  # basin hopping: restarts start from the best so far
    for r in range(args.restarts):
        seed = args.seed + r
        rng = np.random.default_rng(seed)
        if args.algo == "cma":
            best = cma_es(fitness, new_agent(sym, rng, start), args.sigma, args.budget, args.pop, seed + 1)
        else:
            init = partial(new_agent, sym, rng, start)
            mutate = partial(gaussian, rng=rng, sigma=args.sigma)
            best = evolve(fitness, init, partial(tournament, k=3, rng=rng), partial(uniform, rng=rng),
                          mutate, args.pop, args.budget // args.pop)
        planes = best.planes()
        if args.init and best.defects <= best_all:
            start = planes
        print(f"{name} sym{args.sym} seed {seed}: {best.defects} defects, {time.time() - t0:.0f}s", flush=True)
        if best.defects < best_all or best.defects == 0:
            best_all, best_planes = best.defects, planes
            stem = out / f"{name}_sym{args.sym}_d{best.defects}_s{seed}"
            np.save(stem.with_suffix(".npy"), planes)
            save_obj(stem.with_suffix(".obj"), vertices(planes, tris), faces)
            if best.defects == 0:
                bad = problems(planes, tris, faces, edges)
                print("  exact check:", "VALID" if not bad else bad, flush=True)
                if not bad and args.stop:
                    break
    print(f"{name} sym{args.sym}: best {best_all}")
    if args.display:
        show(vertices(best_planes, tris), faces, f"{name} sym{args.sym}  defects={best_all}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-n", type=int, default=7, help="faces; topology from triangulations/trian{n}.txt")
    p.add_argument("-t", "--topology", type=int, default=0, help="line of trian{n}.txt or --file")
    p.add_argument("--file", help="topologies file (lines of base-36 triples); -t picks the line")
    p.add_argument("--repo", type=int, help="use line REPO (0-based) of the reference repo's topologies.txt (n=12)")
    p.add_argument("--sym", type=int, default=0, help="symmetry index from --list-sym (0 = none)")
    p.add_argument("--list-sym", action="store_true")
    p.add_argument("--algo", choices=["cma", "ga"], default="cma")
    p.add_argument("-r", "--restarts", type=int, default=10)
    p.add_argument("-b", "--budget", type=int, default=10000, help="evaluations per restart")
    p.add_argument("-p", "--pop", type=int, default=64)
    p.add_argument("--sigma", type=float, default=0.5, help="CMA step size / GA mutation sigma")
    p.add_argument("-w", type=float, default=1.0, help="weight of the defect count against depth")
    p.add_argument("--seed", type=int, default=np.random.randint(0, 2**32 - 1))
    p.add_argument("--stop", action="store_true", help="stop at the first valid polyhedron")
    p.add_argument("--init", metavar="FILE.npy", help="refine saved planes instead of starting at random")
    p.add_argument("-o", "--out", default="results")
    p.add_argument("-d", "--display", action="store_true", help="open a 3D view of the best result at the end")
    main(p.parse_args())
