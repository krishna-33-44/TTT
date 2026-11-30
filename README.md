# Tic-Tac-Toe AI (NumPy neural net + exact minimax safety layer)

## Setup / run (Intel i3, 8 GB, no GPU needed)
```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python train.py                  # optional: retrains and overwrites model_weights.npz (~seconds)
python -m pytest -q              # tests, incl. full dataset optimality check
python app.py                    # open http://127.0.0.1:5000
```

## Dataset (supplied, unmodified, in `data/`)
4520 reachable nonterminal states (win 2836 / draw 1052 / loss 632 from the mover's view), no duplicate boards.
I independently re-derived every label with my own minimax (`game.py`): 0 mismatches in outcome, legal moves,
optimal moves, or per-move values. No dataset issues found.

## Architecture
- **Model** (`model.py`): MLP 10 → 64 → 64 → 9, ReLU, He init, seeded. Input = 9 cells (X=+1, O=-1, empty=0) + side-to-move (±1).
- **Loss**: masked softmax cross-entropy against a target spread uniformly over *all* optimal moves; illegal squares are masked and never targets.
- **Training** (`train.py`): mini-batch (64) Adam, 60 epochs. Split by canonical symmetry group (8 dihedral symmetries; 627 groups, 80/20, group-disjoint so no symmetric leakage).
- **Inference** (`inference.py`): the net ranks legal moves; the exact minimax engine checks the choice and replaces it with an optimal move if needed. Each AI move is reported as `model` or `fallback`.

## Measured results (seed 0, 60 epochs; "predicted move ∈ optimal_moves")
| split | loss | optimal-action acc | win | draw | loss-class |
|---|---|---|---|---|---|
| train (3608) | 0.588 | 99.94% | 100% | 99.75% | 100% |
| val (912, unseen symmetry groups) | 0.910 | 98.14% | 98.18% | 97.13% | 100% |

Loss floor is above 0 because targets are spread over multiple optimal moves. Validation accuracy peaks early and then slowly
declines with longer training (overfitting), hence 60 epochs.
**The network does not play perfectly on its own**: on the full dataset the agent used the minimax fallback in 19 of 4520 states.
Perfect play comes from the minimax layer; the net is a learned proposer. In a theoretically lost position no policy can force a draw;
the AI picks the best-valued move available.

## Tests (`tests/test_all.py`)
All 8 winning lines, draw, occupied/out-of-range/non-integer moves, turn order, game-over, reset, dataset vs. independent minimax,
agent optimal on all 4520 states, agent never loses against every possible human line (as X and as O), and Flask API validation.

## API
`GET /api/state`, `POST /api/new {"human":"X"|"O"}`, `POST /api/move {"cell":0-8}`, `POST /api/reset`.
Responses: board, turn, status, winning_line, history, score, `ai_move {cell, source, model_move}`. The backend validates every move.
Set `SECRET_KEY` in the environment for non-local use. Game state is held in server memory per browser session.
