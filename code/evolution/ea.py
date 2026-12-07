#!/usr/bin/python3
import argparse
from collections.abc import Callable
from functools import partial

import numpy as np

from evolution.agent import Simple
from evolution.crossover import uniform
from evolution.fitness import defects
from evolution.mutation import gaussian
from evolution.selection import tournament


def evolve(fitness: Callable, init: Callable, select: Callable, crossover: Callable,
           mutate: Callable, pop_size: int, generations: int) -> Simple:
    """Generational EA keeping the best individual; maximizes fitness. Returns the best individual."""
    population = [init() for _ in range(pop_size)]
    for a in population:
        a.eval(fitness)
    for gen in range(generations):
        population.sort(reverse=True)
        print(f"gen {gen}: best {population[0].fitness}")
        children = population[:1]
        while len(children) < pop_size:
            child = mutate(crossover(select(population), select(population)))
            child.eval(fitness)
            children.append(child)
        population = children
    return max(population)


def main(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    fitness = defects(args.n, args.index, args.cached)
    init = partial(Simple.new, size=args.n, rng=rng)
    select = partial(tournament, k=3, rng=rng)
    crossover = partial(uniform, rng=rng)
    mutate = partial(gaussian, rng=rng)
    pop_size = args.pop
    generations = args.gens

    best = evolve(fitness, init, select, crossover, mutate, pop_size, generations) 


    print("best fitness:", best.fitness)
    print(best.genome)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evolve real-valued genomes to maximize fitness (= minus defects).")
    parser.add_argument("-n", type=int, default=7, help="genome length (rows of 3 genes)")
    parser.add_argument("-i", "--index", type=int, default=0, help="which problem instance to use")
    parser.add_argument("-c", "--cached", action="store_true", help="use the cached instance list")
    parser.add_argument("-p", "--pop", type=int, default=50, help="population size")
    parser.add_argument("-g", "--gens", type=int, default=200, help="number of generations")
    parser.add_argument("--seed", type=int, default=42)
    main(parser.parse_args())
