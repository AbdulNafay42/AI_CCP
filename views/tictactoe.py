"""Screen: Tic-Tac-Toe. You are X, the chosen agent is O."""
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from agents.agents import GoalBasedAgent, MinimaxAgent, SimpleReflexAgent
from evaluation.experiments import trained_agent
from games.minimax import alphabeta, analyse, minimax, value
from games.tictactoe import EMPTY, is_over, moves, play, player, winner
from views.common import how_it_works


@st.cache_resource(show_spinner="Training the learning agent (about a few seconds)...")
def learner():
    return trained_agent()[0]


def show(board):
    return "\n".join(" ".join(board[i:i + 3]) for i in (0, 3, 6))


def game_tree(board):
    """Current position, every reply, and every reply to that, with minimax values."""
    graph, labels, positions, colors = nx.DiGraph(), {}, {}, []
    leaves = 0

    def add(state, depth, key):
        nonlocal leaves
        graph.add_node(key)
        labels[key] = f"{show(state)}\n{value(state):+d}"
        children = [] if depth == 2 or is_over(state) else moves(state)
        xs = []
        for m in children:
            add(play(state, m), depth + 1, key + (m,))
            graph.add_edge(key, key + (m,))
            xs.append(positions[key + (m,)][0])
        if xs:
            x = sum(xs) / len(xs)
        else:
            x, leaves = leaves, leaves + 1
        positions[key] = (x, -depth)

    add(board, 0, ())
    colors = ["#bfdbfe" if len(k) % 2 == 0 else "#fecaca" for k in graph.nodes]
    fig, ax = plt.subplots(figsize=(max(6, leaves * 0.6), 5))
    nx.draw(graph, positions, ax=ax, labels=labels, node_size=1500, node_shape="s", node_color=colors,
            font_size=7, font_family="monospace")
    ax.margins(x=0.05, y=0.15)
    return fig


def render():
    st.title("Tic-Tac-Toe")
    how_it_works("""
**You are X and the computer (O) is the agent you choose.**

- **Simple Reflex:** fixed rules (centre, then corner). Never looks ahead.
- **Goal-Based:** first tries to win, then blocks you.
- **Learning:** learned by playing 60,000 games against itself (Q-learning).
- **Minimax:** checks every possible future, so it never loses.

**Minimax** assumes both players choose their best move. Score +1 means X wins, -1 means O wins, 0 is a draw.
**Alpha-Beta** gets the same answer but skips branches that cannot change it.
""")
    agents = {"Minimax": MinimaxAgent, "Learning": None, "Goal-Based": GoalBasedAgent, "Simple Reflex": SimpleReflexAgent}
    name = st.selectbox("Opponent agent", list(agents))
    state = st.session_state
    if state.get("opponent") != name or st.button("New game"):
        state.opponent, state.board = name, EMPTY

    def click(square):
        board = play(state.board, square)
        if not is_over(board):
            agent = learner() if name == "Learning" else agents[name]()
            board = play(board, agent.select(board))
        state.board = board

    if name == "Learning":
        learner()
    board = state.board
    left, right = st.columns([1, 2])
    with left:
        for row in range(3):
            for column, i in zip(st.columns(3), range(row * 3, row * 3 + 3)):
                column.button(board[i] if board[i] != "." else " ", key=f"square{i}", on_click=click, args=(i,),
                              disabled=board[i] != "." or is_over(board), use_container_width=True)
        if is_over(board):
            st.success({"X": "You win!", "O": "The agent wins.", None: "Draw."}[winner(board)])

    with right:
        if not is_over(board):
            st.subheader(f"Analysis of this position ({player(board)} to move)")
            if st.button("Analyse with Minimax and Alpha-Beta"):
                results = {n: analyse(board, f) for n, f in (("Minimax", minimax), ("Alpha-Beta", alphabeta))}
                st.dataframe(pd.DataFrame([
                    {"Algorithm": n, "Best square (1-9)": r["best"] + 1, "Positions examined": r["positions"],
                     "Time (ms)": round(r["ms"], 2)} for n, r in results.items()]), hide_index=True)
                values = results["Minimax"]["values"]
                st.caption("Value of each move: " + ", ".join(f"square {m + 1}: {v:+d}" for m, v in values.items()))

    if not is_over(board) and board.count(".") <= 5:
        st.subheader("Game tree (two levels ahead)")
        figure = game_tree(board)
        st.pyplot(figure)
        plt.close(figure)
    else:
        st.caption("The game tree appears when 5 or fewer squares are empty (earlier it is too big to draw).")
