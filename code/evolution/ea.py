from collections.abc import Callable

from evolution.agent import Agent, evaluate
from evolution.fitness import Fitness


def evolve(fitness: Fitness, init: Callable[[], Agent], select: Callable, crossover: Callable,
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
