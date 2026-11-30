import json, os, sys, itertools
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import pytest
from game import Game, LINES, winner, optimal_moves, move_values
from inference import Agent
from train import load_dataset, canonical
import app as appmod

DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tic_tac_toe_dataset.json")

@pytest.mark.parametrize("line", LINES)
def test_win_on_every_line(line):
    g = Game(); other = [c for c in range(9) if c not in line][:2]
    seq = [line[0], other[0], line[1], other[1], line[2]]
    for c in seq: g.play(c)
    assert g.status == "X_wins" and g.winning_line == list(line)

def test_draw():
    g = Game()
    for c in [0,1,2,4,3,5,7,6,8]: g.play(c)
    assert g.status == "draw"

def test_illegal_moves_and_turns():
    g = Game(); g.play(4)
    assert g.turn == "O"
    for bad in (4, -1, 9, "1", None, True):
        with pytest.raises(ValueError): g.play(bad)
    g.play(0); assert g.turn == "X"

def test_no_move_after_game_over_and_reset():
    g = Game()
    for c in [0,3,1,4,2]: g.play(c)
    with pytest.raises(ValueError): g.play(8)
    g.reset(); assert g.board == "." * 9 and g.turn == "X" and g.history == []

def test_dataset_matches_independent_minimax():
    recs = load_dataset(DATA)
    assert len(recs) == 4520
    for r in recs:
        assert optimal_moves(r["board"], r["player_to_move"]) == sorted(r["optimal_moves"])
        assert {int(k): v for k, v in r["move_values"].items()} == move_values(r["board"], r["player_to_move"])

def test_agent_optimal_on_every_dataset_state():
    agent = Agent(); recs = load_dataset(DATA); fb = 0
    for r in recs:
        res = agent.choose(r["board"], r["player_to_move"])
        assert res["move"] in r["optimal_moves"] and r["board"][res["move"]] == "."
        fb += res["source"] == "fallback"
    print(f"fallback used in {fb}/{len(recs)} states")

def test_agent_never_loses_vs_all_human_lines():
    agent = Agent()
    def walk(g_board, turn, ai):
        w = winner(g_board)
        assert w != ("O" if ai == "X" else "X")
        if w or "." not in g_board: return
        if turn == ai:
            m = agent.choose(g_board, turn)["move"]
            walk(g_board[:m] + turn + g_board[m+1:], "O" if turn == "X" else "X", ai)
        else:
            for m in [i for i, c in enumerate(g_board) if c == "."]:
                walk(g_board[:m] + turn + g_board[m+1:], "O" if turn == "X" else "X", ai)
    walk("." * 9, "X", "O"); walk("." * 9, "X", "X")

def test_api_flow():
    c = appmod.app.test_client()
    s = c.post("/api/new", json={"human": "X"}).get_json()
    assert s["board"] == "." * 9 and s["human"] == "X"
    s = c.post("/api/move", json={"cell": 0}).get_json()
    assert s["board"][0] == "X" and s["ai_move"]["source"] in ("model", "fallback") and s["turn"] == "X"
    assert c.post("/api/move", json={"cell": 0}).status_code == 400   # occupied
    assert c.post("/api/move", json={"cell": 99}).status_code == 400
    assert c.post("/api/move", json={"cell": "a"}).status_code == 400
    assert c.post("/api/new", json={"human": "Z"}).status_code == 400
    s = c.post("/api/new", json={"human": "O"}).get_json()   # AI goes first
    assert s["board"].count("X") == 1 and s["turn"] == "O"
    assert c.post("/api/reset").get_json()["board"].count("X") == 1
