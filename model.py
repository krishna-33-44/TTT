"""Small feed-forward network in pure NumPy: 10 -> H -> H -> 9.
Input: 9 cells (X=+1, O=-1, empty=0) + side-to-move (+1 for X, -1 for O).
Output: 9 logits; illegal squares are masked to -inf before softmax/argmax.
Loss: cross-entropy against a target distribution that is uniform over ALL optimal moves."""
import numpy as np

ENC = {"X": 1.0, "O": -1.0, ".": 0.0}

def encode(board, player):
    return np.array([ENC[c] for c in board] + [1.0 if player == "X" else -1.0], dtype=np.float64)

def legal_mask(board):
    return np.array([c == "." for c in board], dtype=bool)

def masked_softmax(logits, mask):
    z = np.where(mask, logits, -1e30)
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z) * mask
    return e / e.sum(axis=1, keepdims=True)


class MLP:
    def __init__(self, sizes=(10, 64, 64, 9), seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = tuple(sizes)
        self.W = [rng.normal(0, np.sqrt(2 / a), (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [np.zeros(b) for b in sizes[1:]]

    def forward(self, X, cache=False):
        acts, h = [X], X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1: h = np.maximum(h, 0)
            acts.append(h)
        return (h, acts) if cache else h

    def loss_and_grads(self, X, mask, target):
        logits, acts = self.forward(X, cache=True)
        P = masked_softmax(logits, mask)
        n = len(X)
        loss = -np.sum(target * np.log(P + 1e-12)) / n
        d = (P - target) / n  # gradient wrt logits (masked entries have P=target=0)
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ d; gb[i] = d.sum(0)
            if i: d = (d @ self.W[i].T) * (acts[i] > 0)
        return loss, gW, gb

    def predict_scores(self, board, player):
        x = encode(board, player)[None]
        z = self.forward(x)[0]
        return np.where(legal_mask(board), z, -np.inf)

    def save(self, path, meta=None):
        d = {f"W{i}": w for i, w in enumerate(self.W)}
        d.update({f"b{i}": b for i, b in enumerate(self.b)})
        d["sizes"] = np.array(self.sizes)
        for k, v in (meta or {}).items(): d[f"meta_{k}"] = np.array(v)
        np.savez(path, **d)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        m = cls(tuple(int(s) for s in z["sizes"]))
        m.W = [z[f"W{i}"] for i in range(len(m.W))]
        m.b = [z[f"b{i}"] for i in range(len(m.b))]
        return m
