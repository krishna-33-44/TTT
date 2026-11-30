"""Learned model proposes a move; exact minimax verifies it (safety layer)."""
import os
import numpy as np
from model import MLP
from game import optimal_moves, legal_moves, player_to_move

HERE = os.path.dirname(os.path.abspath(__file__))
WEIGHTS = os.path.join(HERE, "model_weights.npz")

class Agent:
    def __init__(self, weights=WEIGHTS):
        self.model = MLP.load(weights) if os.path.exists(weights) else None

    def model_move(self, board, player):
        """Deterministic: argmax over masked scores (ties -> lowest index). None if no model."""
        if self.model is None: return None
        return int(np.argmax(self.model.predict_scores(board, player)))

    def choose(self, board, player=None):
        player = player or player_to_move(board)
        legal = legal_moves(board)
        if not legal: raise ValueError("No legal moves")
        opt = optimal_moves(board, player)          # exact minimax (safety layer)
        mm = self.model_move(board, player)
        if mm is not None and mm in legal and mm in opt:
            return {"move": mm, "source": "model", "model_move": mm}
        return {"move": opt[0], "source": "fallback", "model_move": mm}
