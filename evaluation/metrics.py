"""Run an algorithm and measure it."""
import time
import tracemalloc

from search.informed import a_star, greedy
from search.uninformed import bfs, depth_limited, dfs, iterative_deepening, ucs

ALGORITHMS = {
    "BFS": bfs,
    "Uniform Cost": ucs,
    "DFS": dfs,
    "Depth-Limited": depth_limited,
    "Iterative Deepening": iterative_deepening,
    "Greedy Best-First": greedy,
    "A*": a_star,
}


def run(name, start, cost_mode="unit", heuristic=None, limit=20):
    """Return (Result, row of measurements)."""
    options = {}
    if name in ("Greedy Best-First", "A*") and heuristic:
        options["heuristic"] = heuristic
    if name == "Depth-Limited":
        options["limit"] = limit
    algorithm = ALGORITHMS[name]

    began = time.perf_counter()
    result = algorithm(start, cost_mode, **options)
    seconds = time.perf_counter() - began

    # Memory is measured in a second run, because tracing slows the code down.
    tracemalloc.start()
    algorithm(start, cost_mode, **options)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()

    solved = result.status == "solved"
    row = {
        "Algorithm": name,
        "Status": result.status,
        "Moves": len(result.actions) if solved else None,
        "Path cost": result.cost if solved else None,
        "Nodes expanded": result.expanded,
        "Nodes generated": result.generated,
        "Max frontier": result.max_frontier,
        "Time (ms)": round(seconds * 1000, 2),
        "Peak memory (KB)": round(peak / 1024, 1),
    }
    return result, row
