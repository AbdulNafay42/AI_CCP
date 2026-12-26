"""Run with:  python -m unittest discover tests"""
import unittest

from evaluation.metrics import ALGORITHMS
from problems.eight_puzzle import GOAL, is_solvable, manhattan, misplaced_tiles, neighbors, state_at_depth


def replay(start, actions, cost_mode):
    state, total = start, 0
    for action in actions:
        state, step = next((s, c) for a, s, c in neighbors(state, cost_mode) if a == action)
        total += step
    return state, total


class SearchTests(unittest.TestCase):
    def test_every_solution_is_legal(self):
        start = state_at_depth(8)
        for name, algorithm in ALGORITHMS.items():
            with self.subTest(name):
                result = algorithm(start)
                self.assertEqual(result.status, "solved")
                self.assertEqual(replay(start, result.actions, "unit"), (GOAL, result.cost))

    def test_optimal_algorithms_find_shortest_path(self):
        for depth in (0, 1, 6, 14):
            start = state_at_depth(depth)
            for name in ("BFS", "Uniform Cost", "Iterative Deepening", "A*"):
                with self.subTest(name=name, depth=depth):
                    self.assertEqual(len(ALGORITHMS[name](start).actions), depth)

    def test_a_star_matches_ucs_with_tile_costs(self):
        for seed in range(5):
            start = state_at_depth(10, seed)
            self.assertEqual(ALGORITHMS["A*"](start, "tile").cost, ALGORITHMS["Uniform Cost"](start, "tile").cost)

    def test_heuristics_never_overestimate(self):
        for depth in (3, 9, 15):
            start = state_at_depth(depth)
            self.assertLessEqual(misplaced_tiles(start), manhattan(start))
            self.assertLessEqual(manhattan(start), depth)

    def test_depth_limit_too_small(self):
        self.assertEqual(ALGORITHMS["Depth-Limited"](state_at_depth(10), limit=5).status, "cutoff")

    def test_unsolvable_state_detected(self):
        self.assertFalse(is_solvable((2, 1, 3, 4, 5, 6, 7, 8, 0)))


if __name__ == "__main__":
    unittest.main()
