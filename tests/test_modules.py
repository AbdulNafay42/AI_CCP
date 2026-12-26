import unittest

from agents.agents import GoalBasedAgent, LearningAgent, MinimaxAgent
from agents.evaluate import POSITIONS, accuracy, match
from fuzzy.fan import TEST_CASES, complement, infer, intersection, union
from games.minimax import alphabeta, analyse, minimax
from games.tictactoe import EMPTY
from optimization.queens import fitness, genetic_algorithm, hill_climbing


class GameTests(unittest.TestCase):
    def test_alpha_beta_agrees_with_minimax_and_does_less_work(self):
        for board in POSITIONS[::97] + [EMPTY]:
            plain, pruned = analyse(board, minimax), analyse(board, alphabeta)
            self.assertEqual(plain["best"], pruned["best"])
            self.assertLessEqual(pruned["positions"], plain["positions"])

    def test_known_tree_size(self):
        self.assertEqual(analyse(EMPTY, minimax)["positions"], 549945)

    def test_goal_agent_wins_and_blocks(self):
        self.assertEqual(GoalBasedAgent().select("XX.OO...."), 2)
        self.assertEqual(GoalBasedAgent().select("XX..O...."), 2)

    def test_perfect_agent(self):
        self.assertEqual(accuracy(MinimaxAgent()), 100)
        self.assertEqual(match(MinimaxAgent(1), MinimaxAgent(2), 20), (0, 20, 0))

    def test_learning_improves(self):
        agent = LearningAgent()
        before = accuracy(agent)
        agent.train(5000)
        self.assertGreater(accuracy(agent), before)


class QueensTests(unittest.TestCase):
    def test_fitness(self):
        self.assertEqual(fitness([0, 4, 7, 5, 2, 6, 1, 3]), 28)
        self.assertEqual(fitness([0] * 8), 0)

    def test_solvers(self):
        for result in (genetic_algorithm(1), hill_climbing(1, restarts=200)):
            self.assertEqual(result["solved"], fitness(result["state"]) == 28)
        self.assertTrue(hill_climbing(1, restarts=200)["solved"])


class FuzzyTests(unittest.TestCase):
    def test_operations(self):
        self.assertEqual(float(union(0.3, 0.7)), 0.7)
        self.assertEqual(float(intersection(0.3, 0.7)), 0.3)
        self.assertAlmostEqual(complement(0.3), 0.7)

    def test_every_input_gives_a_speed(self):
        for t in range(0, 46):
            for h in range(0, 101, 5):
                self.assertTrue(0 <= infer(t, h)["speed"] <= 100)

    def test_cases_are_valid(self):
        self.assertEqual(len(TEST_CASES), 16)


if __name__ == "__main__":
    unittest.main()
