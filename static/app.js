const $ = id => document.getElementById(id);
let state = null, prevBoard = ".".repeat(9), busy = false;

async function api(path, body) {
  const r = await fetch(path, body === undefined ? {} : {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)});
  const data = await r.json();
  if (!r.ok) throw new Error(data.error || "Request failed");
  return data;
}

function render(s) {
  state = s;
  const board = $("board"); board.innerHTML = "";
  [...s.board].forEach((c, i) => {
    const b = document.createElement("button");
    b.className = "cell" + (c !== "." ? " " + c : "") + (s.winning_line && s.winning_line.includes(i) ? " win" : "") + (c !== "." && prevBoard[i] === "." ? " placed" : "");
    b.setAttribute("role", "gridcell");
    b.setAttribute("aria-label", `Square ${i + 1}: ${c === "." ? "empty" : c}`);
    b.disabled = c !== "." || s.status !== "in_progress" || s.turn !== s.human || busy;
    if (c !== ".") b.innerHTML = `<span>${c}</span>`;
    b.onclick = () => play(i);
    board.appendChild(b);
  });
  prevBoard = s.board;
  $("side").value = s.human;
  const msgs = {in_progress: s.turn === s.human ? "Your move" : "AI is thinking…", draw: "It's a draw", X_wins: s.human === "X" ? "You win!" : "AI wins", O_wins: s.human === "O" ? "You win!" : "AI wins"};
  $("message").textContent = msgs[s.status];
  $("s-human").textContent = s.score.human; $("s-ai").textContent = s.score.ai; $("s-draw").textContent = s.score.draw;
  const h = $("history"); h.innerHTML = "";
  s.history.forEach(([p, c], i) => {
    const li = document.createElement("li");
    const isAi = p === s.ai; li.textContent = `${p} → square ${c + 1}`;
    if (isAi && s.ai_move && i === s.history.length - 1) { const t = document.createElement("span"); t.className = "tag"; t.textContent = s.ai_move.source; li.appendChild(t); }
    h.appendChild(li);
  });
  const st = $("ai-status"); st.classList.remove("think");
  $("ai-status-text").textContent = !s.model_loaded ? "Minimax only (no trained model found)"
    : s.ai_move ? (s.ai_move.source === "model" ? "Last move: neural net (verified by minimax)" : "Last move: minimax fallback") : "Ready: neural net + minimax check";
}

async function play(i) {
  if (busy) return; busy = true;
  $("ai-status").classList.add("think"); $("ai-status-text").textContent = "AI thinking…";
  try { render(await api("/api/move", {cell: i})); } catch (e) { $("message").textContent = e.message; }
  busy = false; if (state) render(state);
}
async function newGame() { busy = false; prevBoard = ".".repeat(9); render(await api("/api/new", {human: $("side").value})); }
$("reset").onclick = newGame; $("side").onchange = newGame;
api("/api/state").then(render);
