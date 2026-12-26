"""Minimax and Alpha-Beta Pruning. X is MAX, O is MIN."""
import time
from functools import lru_cache

from games.tictactoe import is_over, moves, play, player, utility


def minimax(board, counter):
    counter[0] += 1                       # one more position examined
    if is_over(board):
        return utility(board)
    values = [minimax(play(board, m), counter) for m in moves(board)]
    return max(values) if player(board) == "X" else min(values)


def alphabeta(board, counter, alpha=-2, beta=2):
    """alpha = best MAX can already get, beta = best MIN can already get."""
    counter[0] += 1
    if is_over(board):
        return utility(board)
    maximizing = player(board) == "X"
    best = -2 if maximizing else 2
    for m in moves(board):
        value = alphabeta(play(board, m), counter, alpha, beta)
        if maximizing:
            best = max(best, value)
            alpha = max(alpha, best)
        else:
            best = min(best, value)
            beta = min(beta, best)
        if alpha >= beta:                 # the opponent will never allow this branch
            break
    return best


def analyse(board, algorithm):
    """Value of every legal move, plus the best move, positions examined and time."""
    counter = [0]
    began = time.perf_counter()
    values = {m: algorithm(play(board, m), counter) for m in moves(board)}
    seconds = time.perf_counter() - began
    pick = max if player(board) == "X" else min
    best = pick(values, key=values.get)
    return {"values": values, "best": best, "positions": counter[0], "ms": seconds * 1000}


@lru_cache(maxsize=None)
def value(board):
    """Remembered minimax value, used to judge how good other agents' moves are."""
    if is_over(board):
        return utility(board)
    pick = max if player(board) == "X" else min
    return pick(value(play(board, m)) for m in moves(board))


def optimal_moves(board):
    target = value(board)
    return [m for m in moves(board) if value(play(board, m)) == target]
