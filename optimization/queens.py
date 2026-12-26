"""8-Queens. A state lists the row of the queen in each of the 8 columns.

Fitness = number of queen pairs that do NOT attack each other (28 = solved).
"""
import random
import time

N = 8
BEST = N * (N - 1) // 2


def fitness(state):
    attacks = sum(
        state[a] == state[b] or abs(state[a] - state[b]) == b - a
        for a in range(N) for b in range(a + 1, N))
    return BEST - attacks


def _result(state, history, steps, evaluations, began):
    return {"state": state, "fitness": fitness(state), "solved": fitness(state) == BEST,
            "history": history, "steps": steps, "evaluations": evaluations,
            "ms": (time.perf_counter() - began) * 1000}


def hill_climbing(seed=0, restarts=0):
    """Steepest ascent: make the best single-queen move until nothing improves.

    With restarts > 0, start again from a new random board when stuck.
    """
    rng, began = random.Random(seed), time.perf_counter()
    history, boards, steps, evaluations = [], [], 0, 0
    best_state = None
    for _ in range(restarts + 1):
        state = [rng.randrange(N) for _ in range(N)]
        while True:
            score = fitness(state)
            history.append(score)
            boards.append(state)
            neighbours = [state[:c] + [r] + state[c + 1:] for c in range(N) for r in range(N) if r != state[c]]
            evaluations += len(neighbours)
            top = max(map(fitness, neighbours))
            if top <= score:
                break                                     # local maximum or plateau
            state = rng.choice([n for n in neighbours if fitness(n) == top])
            steps += 1
        if best_state is None or fitness(state) > fitness(best_state):
            best_state = state
        if fitness(best_state) == BEST:
            break
    result = _result(best_state, history, steps, evaluations, began)
    result["boards"] = boards
    return result


def genetic_algorithm(seed=0, population_size=100, mutation_rate=0.3, generations=1000):
    """Selection (tournament), one-point crossover, mutation and elitism."""
    rng, began = random.Random(seed), time.perf_counter()
    population = [[rng.randrange(N) for _ in range(N)] for _ in range(population_size)]
    history, boards, evaluations = [], [], 0
    for generation in range(generations + 1):
        population.sort(key=fitness, reverse=True)
        evaluations += population_size
        history.append(fitness(population[0]))
        boards.append(population[0])
        if history[-1] == BEST or generation == generations:
            break

        def select():
            return max(rng.sample(population, 3), key=fitness)

        children = population[:2]                         # elitism: keep the two best
        while len(children) < population_size:
            cut = rng.randrange(1, N)
            child = select()[:cut] + select()[cut:]
            if rng.random() < mutation_rate:
                child[rng.randrange(N)] = rng.randrange(N)
            children.append(child)
        population = children
    result = _result(population[0], history, len(history) - 1, evaluations, began)
    result["boards"] = boards
    return result
