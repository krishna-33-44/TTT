"""Train on the supplied labels (never modified). Splits by canonical symmetry group."""
import json, argparse, os
import numpy as np
from model import MLP, encode, legal_mask, masked_softmax

HERE = os.path.dirname(os.path.abspath(__file__))
SYMS = [(0,1,2,3,4,5,6,7,8),(6,3,0,7,4,1,8,5,2),(8,7,6,5,4,3,2,1,0),(2,5,8,1,4,7,0,3,6),
        (2,1,0,5,4,3,8,7,6),(6,7,8,3,4,5,0,1,2),(0,3,6,1,4,7,2,5,8),(8,5,2,7,4,1,6,3,0)]

def canonical(board): return min("".join(board[i] for i in s) for s in SYMS)

def load_dataset(path):
    with open(path) as f: return json.load(f)["positions"]

def build(recs):
    X = np.stack([encode(r["board"], r["player_to_move"]) for r in recs])
    M = np.stack([legal_mask(r["board"]) for r in recs])
    T = np.zeros((len(recs), 9))
    for i, r in enumerate(recs):
        for m in r["optimal_moves"]:
            assert r["board"][m] == "."; T[i, m] = 1.0 / len(r["optimal_moves"])
    return X, M, T

def evaluate(model, recs, X, M, T):
    logits = model.forward(X); P = masked_softmax(logits, M)
    loss = float(-np.sum(T * np.log(P + 1e-12)) / len(X))
    pred = np.where(M, logits, -np.inf).argmax(1)
    ok = np.array([pred[i] in r["optimal_moves"] for i, r in enumerate(recs)])
    by = {o: float(ok[[r["outcome_with_optimal_play"] == o for r in recs]].mean())
          for o in ("win", "draw", "loss") if any(r["outcome_with_optimal_play"] == o for r in recs)}
    return loss, float(ok.mean()), by

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(HERE, "data", "tic_tac_toe_dataset.json"))
    ap.add_argument("--out", default=os.path.join(HERE, "model_weights.npz"))
    ap.add_argument("--epochs", type=int, default=60); ap.add_argument("--lr", type=float, default=0.003)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=64)
    a = ap.parse_args()
    recs = load_dataset(a.data)
    rng = np.random.default_rng(a.seed)
    groups = sorted({canonical(r["board"]) for r in recs}); rng.shuffle(groups)
    val_g = set(groups[: int(0.2 * len(groups))])
    tr = [r for r in recs if canonical(r["board"]) not in val_g]
    va = [r for r in recs if canonical(r["board"]) in val_g]
    assert not {canonical(r["board"]) for r in tr} & {canonical(r["board"]) for r in va}
    print(f"records={len(recs)} symmetry groups={len(groups)} train={len(tr)} val={len(va)} (group-disjoint)")
    Xt, Mt, Tt = build(tr); Xv, Mv, Tv = build(va)
    net = MLP((10, a.hidden, a.hidden, 9), seed=a.seed)
    m = [np.zeros_like(p) for p in net.W + net.b]; v = [np.zeros_like(p) for p in net.W + net.b]; t = 0
    for ep in range(1, a.epochs + 1):
        idx = rng.permutation(len(Xt))
        for s in range(0, len(idx), a.batch):
            j = idx[s:s + a.batch]
            _, gW, gb = net.loss_and_grads(Xt[j], Mt[j], Tt[j])
            t += 1; params = net.W + net.b
            for k, (p, g) in enumerate(zip(params, gW + gb)):  # Adam (mini-batch)
                m[k] = 0.9 * m[k] + 0.1 * g; v[k] = 0.999 * v[k] + 0.001 * g * g
                p -= a.lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if ep % 25 == 0 or ep == a.epochs:
            tl, ta, _ = evaluate(net, tr, Xt, Mt, Tt); vl, va_, _ = evaluate(net, va, Xv, Mv, Tv)
            print(f"epoch {ep:4d} train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {va_:.3f}")
    for name, R, (X, M, T) in (("train", tr, (Xt, Mt, Tt)), ("val", va, (Xv, Mv, Tv))):
        l, acc, by = evaluate(net, R, X, M, T)
        print(f"FINAL {name}: loss={l:.4f} optimal-action acc={acc:.4f} by outcome={ {k: round(x,4) for k,x in by.items()} }")
    net.save(a.out, {"seed": a.seed, "epochs": a.epochs})
    print("saved", a.out)

if __name__ == "__main__": main()
