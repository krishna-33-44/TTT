import os, uuid
from flask import Flask, jsonify, request, render_template, session
from game import Game
from inference import Agent

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-change-me")
agent = Agent()
SESSIONS = {}  # sid -> dict(game, human, score)

def S():
    sid = session.get("sid")
    if sid not in SESSIONS:
        sid = session["sid"] = uuid.uuid4().hex
        SESSIONS[sid] = {"game": Game(), "human": "X", "score": {"human": 0, "ai": 0, "draw": 0},
                         "last_ai": None, "counted": False}
    return SESSIONS[sid]

def ai_turn(s):
    g = s["game"]
    if g.status == "in_progress" and g.turn != s["human"]:
        r = agent.choose(g.board, g.turn)
        g.play(r["move"]); s["last_ai"] = {"cell": r["move"], "source": r["source"], "model_move": r["model_move"]}

def view(s):
    g = s["game"]; st = g.status
    if st != "in_progress" and not s["counted"]:
        s["counted"] = True
        s["score"]["draw" if st == "draw" else ("human" if st[0] == s["human"] else "ai")] += 1
    return {"board": g.board, "turn": g.turn, "status": st, "winning_line": g.winning_line,
            "human": s["human"], "ai": "O" if s["human"] == "X" else "X", "history": g.history,
            "ai_move": s["last_ai"], "score": s["score"], "model_loaded": agent.model is not None}

def new_game(s, human):
    s["game"] = Game(); s["human"] = human; s["last_ai"] = None; s["counted"] = False; ai_turn(s)

@app.get("/")
def index(): return render_template("index.html")

@app.get("/api/state")
def state(): return jsonify(view(S()))

@app.post("/api/new")
def new():
    s = S(); human = (request.get_json(silent=True) or {}).get("human", "X")
    if human not in ("X", "O"): return jsonify(error="human must be X or O"), 400
    new_game(s, human); return jsonify(view(s))

@app.post("/api/reset")
def reset():
    s = S(); new_game(s, s["human"]); return jsonify(view(s))

@app.post("/api/move")
def move():
    s = S(); g = s["game"]; cell = (request.get_json(silent=True) or {}).get("cell")
    if g.turn != s["human"] and g.status == "in_progress": return jsonify(error="Not your turn"), 400
    try: g.play(cell)
    except ValueError as e: return jsonify(error=str(e)), 400
    s["last_ai"] = None; ai_turn(s)
    return jsonify(view(s))

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
