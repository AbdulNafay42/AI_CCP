"""Agents for Tic-Tac-Toe. Each one has select(board) -> move."""
import random

from games.minimax import optimal_moves
from games.tictactoe import EMPTY, is_over, moves, play, player, winner


class RandomAgent:
    name = "Random"

    def __init__(self, seed=0):
        self.rng = random.Random(seed)

    def select(self, board):
        return self.rng.choice(moves(board))


class SimpleReflexAgent(RandomAgent):
    """Condition-action rules on the current board only. No look-ahead."""
    name = "Simple Reflex"

    def select(self, board):
        free = moves(board)
        if 4 in free:                                     # rule 1: take the centre
            return 4
        corners = [m for m in (0, 2, 6, 8) if m in free]
        if corners:                                       # rule 2: take a corner
            return self.rng.choice(corners)
        return self.rng.choice(free)                      # rule 3: anything


class GoalBasedAgent(SimpleReflexAgent):
    """Has the goal "win, and do not lose" and looks ahead to reach it."""
    name = "Goal-Based"

    def select(self, board):
        me = player(board)
        opponent = "O" if me == "X" else "X"
        for mark in (me, opponent):                       # first win, otherwise block
            for m in moves(board):
                if winner(board[:m] + mark + board[m + 1:]) == mark:
                    return m
        return super().select(board)


class LearningAgent(RandomAgent):
    """Q-learning: plays against itself and remembers how good each move was."""
    name = "Learning (Q)"

    def __init__(self, seed=0):
        super().__init__(seed)
        self.q = {}                                       # (board, move) -> value for the mover

    def best(self, board):
        return max(moves(board), key=lambda m: self.q.get((board, m), 0.0))

    def train(self, episodes=60000, alpha=0.5, epsilon=0.3, checkpoints=0, measure=None):
        history = []
        for episode in range(1, episodes + 1):
            board = EMPTY
            while not is_over(board):
                move = self.rng.choice(moves(board)) if self.rng.random() < epsilon else self.best(board)
                following = play(board, move)
                if is_over(following):
                    target = 1.0 if winner(following) else 0.0
                else:                                     # opponent's best is bad for us
                    target = -max(self.q.get((following, m), 0.0) for m in moves(following))
                old = self.q.get((board, move), 0.0)
                self.q[(board, move)] = old + alpha * (target - old)
                board = following
            if checkpoints and episode % checkpoints == 0:
                history.append((episode, measure(self)))
        return history

    def select(self, board):
        return self.best(board)


class MinimaxAgent(RandomAgent):
    """Utility-based, perfect play."""
    name = "Minimax (perfect)"

    def select(self, board):
        return self.rng.choice(optimal_moves(board))
