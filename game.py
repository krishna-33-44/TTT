"""Tic-Tac-Toe rules + an exact, independent minimax engine (the safety layer)."""
from functools import lru_cache

LINES = [(0,1,2),(3,4,5),(6,7,8),(0,3,6),(1,4,7),(2,5,8),(0,4,8),(2,4,6)]
EMPTY = "."


def other(p): return "O" if p == "X" else "X"
def winner(board):
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None
def legal_moves(board): return [i for i, c in enumerate(board) if c == EMPTY]
def player_to_move(board):
    """X moves first, so X to move iff counts are equal."""
    return "X" if board.count("X") == board.count("O") else "O"


@lru_cache(maxsize=None)
def move_values(board, player):
    """{move: minimax value for `player`} (win=+1, draw=0, loss=-1)."""
    out = {}
    for m in legal_moves(board):
        nb = board[:m] + player + board[m+1:]
        if winner(nb): out[m] = 1
        elif EMPTY not in nb: out[m] = 0
        else: out[m] = -max(move_values(nb, other(player)).values())
    return out

def optimal_moves(board, player):
    v = move_values(board, player)
    best = max(v.values())
    return sorted(m for m, x in v.items() if x == best)


class Game:
    def __init__(self):
        self.reset()

    def reset(self):
        self.board = EMPTY * 9
        self.turn = "X"
        self.history = []  # list of (player, cell)

    @property
    def status(self):
        w = winner(self.board)
        if w: return f"{w}_wins"
        return "draw" if EMPTY not in self.board else "in_progress"

    @property
    def winning_line(self):
        for l in LINES:
            if self.board[l[0]] != EMPTY and self.board[l[0]] == self.board[l[1]] == self.board[l[2]]:
                return list(l)
        return None

    def play(self, cell):
        if self.status != "in_progress": raise ValueError("Game is over")
        if not isinstance(cell, int) or isinstance(cell, bool) or not 0 <= cell <= 8:
            raise ValueError("Cell must be an integer 0-8")
        if self.board[cell] != EMPTY: raise ValueError("Square is occupied")
        self.board = self.board[:cell] + self.turn + self.board[cell+1:]
        self.history.append((self.turn, cell))
        self.turn = other(self.turn)
