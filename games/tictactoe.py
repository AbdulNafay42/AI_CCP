"""Tic-Tac-Toe as a two-player, deterministic, turn-based game.

State    : a string of 9 characters ("X", "O" or "."), read row by row.
Actions  : put your mark on any empty square.
Terminal : someone has 3 in a row, or the board is full.
Utility  : +1 if X wins, -1 if O wins, 0 for a draw.
"""
EMPTY = "." * 9
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]


def player(board):
    return "X" if board.count("X") == board.count("O") else "O"


def moves(board):
    return [i for i, c in enumerate(board) if c == "."]


def play(board, move):
    return board[:move] + player(board) + board[move + 1:]


def winner(board):
    for a, b, c in LINES:
        if board[a] != "." and board[a] == board[b] == board[c]:
            return board[a]
    return None


def is_over(board):
    return winner(board) is not None or "." not in board


def utility(board):
    return {"X": 1, "O": -1, None: 0}[winner(board)]
