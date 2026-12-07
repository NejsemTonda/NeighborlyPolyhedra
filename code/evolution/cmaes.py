from collections.abc import Callable

import cma
import numpy as np

from evolution.agent import Agent, evaluate
from evolution.fitness import Fitness


def cma_es(fitness: Fitness, init: Callable[[], Agent], rng: np.random.Generator,
           sigma: float, budget: int, pop_size: int) -> Agent:
    """CMA-ES (pycma) from the genome of init(). Returns the agent with the fewest defects seen."""
    start = init()
    es = cma.CMAEvolutionStrategy(start.genome.ravel(), sigma, {
        'seed': int(rng.integers(1, 2**31)), 'verbose': -9, 'maxfevals': budget,
        'popsize': pop_size, 'tolfun': 0, 'tolx': 1e-9})
    evaluate([start], fitness)
    best = start
    while not es.stop() and best.defects != 0:
        X = es.ask()
        agents = [start.child(x.reshape(start.genome.shape)) for x in X]
        evaluate(agents, fitness)
        es.tell(X, [-a.fitness for a in agents])
        best = min([best, *agents], key=lambda a: a.defects)
    return best
