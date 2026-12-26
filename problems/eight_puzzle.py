"""8-puzzle problem formulation.

State        : tuple of 9 numbers read row by row, 0 is the blank.
Actions      : move the blank Up, Down, Left or Right.
Goal test    : state == GOAL.
Path cost    : 1 per move, or the number on the moved tile ("tile" cost).
"""
import random

GOAL = (1, 2, 3, 4, 5, 6, 7, 8, 0)
MOVES = {"Up": (-1, 0), "Down": (1, 0), "Left": (0, -1), "Right": (0, 1)}


def neighbors(state, cost_mode="unit"):
    """Return (action, next_state, step_cost) for every legal move."""
    blank = state.index(0)
    row, col = divmod(blank, 3)
    result = []
    for action, (dr, dc) in MOVES.items():
        r, c = row + dr, col + dc
        if 0 <= r < 3 and 0 <= c < 3:
            target = r * 3 + c
            tiles = list(state)
            tiles[blank], tiles[target] = tiles[target], tiles[blank]
            cost = 1 if cost_mode == "unit" else state[target]
            result.append((action, tuple(tiles), cost))
    return result


def is_solvable(state):
    """On a 3x3 board a state can reach GOAL only if it has an even number of inversions."""
    tiles = [t for t in state if t != 0]
    inversions = sum(a > b for i, a in enumerate(tiles) for b in tiles[i + 1:])
    return inversions % 2 == 0


def state_at_depth(depth, seed=1):
    """A state whose shortest solution is exactly `depth` moves (found by BFS from GOAL)."""
    level, seen = [GOAL], {GOAL}
    for _ in range(depth):
        next_level = []
        for state in level:
            for _, child, _ in neighbors(state):
                if child not in seen:
                    seen.add(child)
                    next_level.append(child)
        level = next_level
    return random.Random(seed).choice(level)


def misplaced_tiles(state):
    """h1: number of tiles not in their goal square."""
    return sum(1 for i, t in enumerate(state) if t != 0 and t != GOAL[i])


def manhattan(state):
    """h2: total rows + columns every tile is away from its goal square."""
    total = 0
    for i, tile in enumerate(state):
        if tile:
            goal = tile - 1
            total += abs(i // 3 - goal // 3) + abs(i % 3 - goal % 3)
    return total


HEURISTICS = {"Manhattan distance": manhattan, "Misplaced tiles": misplaced_tiles}
