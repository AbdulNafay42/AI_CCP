"""How good is an agent?"""
from games.minimax import optimal_moves
from games.tictactoe import EMPTY, is_over, moves, play, player, winner


def all_positions():
    """Every reachable position where somebody still has to move."""
    seen, stack = set(), [EMPTY]
    while stack:
        board = stack.pop()
        if board not in seen and not is_over(board):
            seen.add(board)
            stack += [play(board, m) for m in moves(board)]
    return sorted(seen)


POSITIONS = all_positions()


def accuracy(agent):
    """Percentage of positions in which the agent chooses a best move."""
    good = sum(agent.select(b) in optimal_moves(b) for b in POSITIONS)
    return 100 * good / len(POSITIONS)


def match(agent, opponent, games=200):
    """Play games, taking turns to start. Returns (wins, draws, losses) of `agent`."""
    wins = draws = losses = 0
    for game in range(games):
        board, mine = EMPTY, "X" if game % 2 == 0 else "O"
        while not is_over(board):
            current = agent if player(board) == mine else opponent
            board = play(board, current.select(board))
        result = winner(board)
        wins += result == mine
        draws += result is None
        losses += result not in (None, mine)
    return wins, draws, losses
