"""Informed search: a heuristic h(n) estimates the distance to the goal."""
import heapq
from itertools import count

from problems.eight_puzzle import GOAL, manhattan, neighbors
from search.common import Node, Result
from search.uninformed import MAX_NODES


def _best_first(start, priority, cost_mode, max_nodes, reopen):
    result, order = Result(), count()
    frontier = [(priority(0, start), next(order), Node(start))]
    best, closed = {start: 0}, set()
    while frontier:
        _, _, node = heapq.heappop(frontier)
        if node.cost > best[node.state] or node.state in closed:
            continue
        if node.state == GOAL:
            return result.solve(node)
        if result.expanded >= max_nodes:
            result.status = "node limit"
            return result
        closed.add(node.state)
        result.record(node)
        for action, state, step in neighbors(node.state, cost_mode):
            cost = node.cost + step
            cheaper = cost < best.get(state, float("inf"))
            if state not in best or (reopen and cheaper):
                best[state] = cost
                closed.discard(state)
                result.generated += 1
                heapq.heappush(frontier, (priority(cost, state), next(order), Node(state, node, action, cost)))
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def greedy(start, cost_mode="unit", max_nodes=MAX_NODES, heuristic=manhattan):
    """f(n) = h(n). Fast, but the path may not be the shortest."""
    return _best_first(start, lambda g, s: heuristic(s), cost_mode, max_nodes, reopen=False)


def a_star(start, cost_mode="unit", max_nodes=MAX_NODES, heuristic=manhattan):
    """f(n) = g(n) + h(n). Optimal, because both heuristics never overestimate."""
    return _best_first(start, lambda g, s: g + heuristic(s), cost_mode, max_nodes, reopen=True)
