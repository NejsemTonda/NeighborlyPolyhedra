#!/usr/bin/python3
"""Search plane sets of one topology for a polyhedron without defects, optionally symmetric.

Run from code/:  venv/bin/python -m evolution.search -n 7 --sym 3 -r 20
                 venv/bin/python -m evolution.search -n 12 -t 58 --list-sym
"""
import argparse
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import numpy as np

from evolution.agent import Agent, new_agent
from evolution.cmaes import cma_es
from evolution.crossover import uniform
from evolution.ea import evolve
from evolution.fitness import smooth
from evolution.mutation import gaussian
from evolution.selection import tournament
from evolution.symmetry import symmetries
from polyhedra.geometry import vertices
from polyhedra.objfile import save_obj
from polyhedra.topology import Edge, Face, Triangle, load_triangulation, polyhedron, read_topology
from polyhedra.verify import problems
from polyhedra.view import show


def restarts(algorithm: Callable[[Callable[[], Agent]], Agent], init: Callable[[], Agent],
             runs: int, hop: bool, record: Callable[[Agent, int], bool]) -> Agent:
    """Run the algorithm runs times, each from init(), or with hop (basin hopping) from the
    best agent so far. record(agent, run) gets every new best and every zero-defect agent;
    returning True stops the search."""
    best, t0 = None, time.time()
    for run in range(runs):
        agent = algorithm(init if best is None or not hop else (lambda: best))
        print(f"run {run}: {agent.defects} defects, {time.time() - t0:.0f}s", flush=True)
        new_best = best is None or agent.defects < best.defects
        if new_best or agent.defects == best.defects:  # ties move the start of basin hopping
            best = agent
        if (new_best or agent.defects == 0) and record(agent, run):
            break
    return best


def save(agent: Agent, run: int, stem: str, tris: list[Triangle], faces: list[Face],
         edges: list[Edge], stop: bool) -> bool:
    """Save the agent as .npy + .obj and check a zero-defect one exactly.
    True if it is a valid polyhedron and the search should stop."""
    planes = agent.planes()
    path = Path(f"{stem}_d{agent.defects}_r{run}")
    np.save(path.with_suffix(".npy"), planes)
    save_obj(path.with_suffix(".obj"), vertices(planes, tris), faces)
    if agent.defects != 0:
        return False
    bad = problems(planes, tris, faces, edges)
    print("  exact check:", "VALID" if not bad else bad, flush=True)
    return stop and not bad


def main(args: argparse.Namespace) -> None:
    if args.file:
        tris = read_topology(args.file, args.topology)
        n, name = max(map(max, tris)) + 1, f"{Path(args.file).stem}_{args.topology}"
    else:
        n, tris, name = args.n, load_triangulation(args.n, args.topology, True), f"n{args.n}t{args.topology}"
    faces, edges = polyhedron(tris, n)
    syms = symmetries(tris, n)
    if args.list_sym:
        for i, s in enumerate(syms):
            print(i, "order", s.order, "dim", s.dim, "perm", s.perm, "R diag", np.round(np.diag(s.R), 2))
        return

    rng = np.random.default_rng(args.seed)
    sym = syms[args.sym]
    fitness = smooth(tris, faces, edges, args.w)
    init = partial(new_agent, sym, rng, np.load(args.init) if args.init else None)
    if args.algo == "cma":
        algorithm = partial(cma_es, fitness, rng=rng, sigma=args.sigma, budget=args.budget, pop_size=args.pop)
    else:
        algorithm = partial(evolve, fitness,
                            select=partial(tournament, k=3, rng=rng),
                            crossover=partial(uniform, rng=rng),
                            mutate=partial(gaussian, rng=rng, sigma=args.sigma),
                            pop_size=args.pop, generations=args.budget // args.pop)
    Path(args.out).mkdir(exist_ok=True)
    record = partial(save, stem=f"{args.out}/{name}_sym{args.sym}_s{args.seed}",
                     tris=tris, faces=faces, edges=edges, stop=args.stop)

    best = restarts(algorithm, init, args.restarts, hop=args.init is not None, record=record)
    print(f"{name} sym{args.sym}: best {best.defects}")
    if args.display:
        show(vertices(best.planes(), tris), faces, f"{name} sym{args.sym}  defects={best.defects}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("-n", type=int, default=7, help="faces; topology from triangulations/trian{n}.txt")
    p.add_argument("-t", "--topology", type=int, default=0, help="line of trian{n}.txt or --file")
    p.add_argument("--file", help="topologies file (lines of base-36 triples); -t picks the line")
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
    p.add_argument("--init", metavar="FILE.npy",
                   help="refine saved planes: restarts start from them, then from the best so far")
    p.add_argument("-o", "--out", default="results")
    p.add_argument("-d", "--display", action="store_true", help="open a 3D view of the best result at the end")
    main(p.parse_args())
