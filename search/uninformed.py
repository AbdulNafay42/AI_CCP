"""Uninformed search: these know nothing about how far the goal is."""
import heapq
from collections import deque
from itertools import count

from problems.eight_puzzle import GOAL, neighbors
from search.common import Node, Result

MAX_NODES = 1_000_000


def bfs(start, cost_mode="unit", max_nodes=MAX_NODES):
    """Expand the shallowest node first (FIFO queue). Fewest moves."""
    result, root = Result(), Node(start)
    if start == GOAL:
        return result.solve(root)
    frontier, seen = deque([root]), {start}
    while frontier:
        if result.expanded >= max_nodes:
            result.status = "node limit"
            return result
        node = frontier.popleft()
        result.record(node)
        for action, state, step in neighbors(node.state, cost_mode):
            if state not in seen:
                seen.add(state)
                child = Node(state, node, action, node.cost + step)
                result.generated += 1
                if state == GOAL:
                    return result.solve(child)
                frontier.append(child)
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def ucs(start, cost_mode="unit", max_nodes=MAX_NODES):
    """Expand the cheapest path first (priority queue on g). Lowest cost."""
    result, order = Result(), count()
    frontier = [(0, next(order), Node(start))]
    best = {start: 0}
    while frontier:
        cost, _, node = heapq.heappop(frontier)
        if cost > best[node.state]:
            continue  # an old, more expensive copy
        if node.state == GOAL:
            return result.solve(node)
        if result.expanded >= max_nodes:
            result.status = "node limit"
            return result
        result.record(node)
        for action, state, step in neighbors(node.state, cost_mode):
            new_cost = cost + step
            if new_cost < best.get(state, float("inf")):
                best[state] = new_cost
                result.generated += 1
                heapq.heappush(frontier, (new_cost, next(order), Node(state, node, action, new_cost)))
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def dfs(start, cost_mode="unit", max_nodes=MAX_NODES):
    """Go as deep as possible first (stack). Finds a solution, usually a very long one."""
    result = Result()
    frontier, visited = [Node(start)], set()
    while frontier:
        node = frontier.pop()
        if node.state in visited:
            continue
        if node.state == GOAL:
            return result.solve(node)
        if result.expanded >= max_nodes:
            result.status = "node limit"
            return result
        visited.add(node.state)
        result.record(node)
        for action, state, step in reversed(neighbors(node.state, cost_mode)):
            if state not in visited:
                result.generated += 1
                frontier.append(Node(state, node, action, node.cost + step))
        result.max_frontier = max(result.max_frontier, len(frontier))
    return result


def _limited(start, limit, cost_mode, result, max_nodes):
    """DFS that stops at `limit`. Only avoids states already on the current path."""
    on_path = set()
    cutoff = False

    def visit(node):
        nonlocal cutoff
        if node.state == GOAL:
            result.solve(node)
            return True
        if node.depth == limit:
            cutoff = True
            return False
        if result.expanded >= max_nodes:
            result.status = "node limit"
            return True
        result.record(node)
        on_path.add(node.state)
        result.max_frontier = max(result.max_frontier, len(on_path))
        for action, state, step in neighbors(node.state, cost_mode):
            if state not in on_path:
                result.generated += 1
                if visit(Node(state, node, action, node.cost + step)):
                    return True
        on_path.discard(node.state)
        return False

    if not visit(Node(start)):
        result.status = "cutoff" if cutoff else "no solution"
    return result


def depth_limited(start, cost_mode="unit", max_nodes=MAX_NODES, limit=20):
    return _limited(start, limit, cost_mode, Result(), max_nodes)


def iterative_deepening(start, cost_mode="unit", max_nodes=MAX_NODES, max_depth=31):
    """Depth-limited search with limit 0, 1, 2, ... (31 is the hardest 8-puzzle)."""
    result = Result()
    for limit in range(max_depth + 1):
        result.tree = []  # keep the tree of the last round only
        _limited(start, limit, cost_mode, result, max_nodes)
        if result.status in ("solved", "node limit"):
            break
    return result
