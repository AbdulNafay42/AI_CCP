"""Screen: 8-Queens optimisation."""
import streamlit as st

from optimization.queens import genetic_algorithm, hill_climbing
from views.common import how_it_works


def board_html(state):
    cells = "".join(
        f"<div style='width:42px;height:42px;font-size:30px;line-height:42px;text-align:center;color:#111;"
        f"background:{'#f0d9b5' if (r + c) % 2 == 0 else '#b58863'}'>{'♛' if state[c] == r else ''}</div>"
        for r in range(8) for c in range(8))
    return f"<div style='display:grid;grid-template-columns:repeat(8,42px)'>{cells}</div>"


def render():
    st.title("8-Queens")
    how_it_works("""
**Goal:** put 8 queens on the board so that none attack each other.
**Fitness** = safe pairs of queens. 28 is a perfect solution.

- **Hill Climbing:** move one queen to the best new row; repeat until nothing improves. It can get stuck.
- **Random restart:** when stuck, start again from a new board.
- **Genetic Algorithm:** keep 100 boards; mix the good ones (crossover), sometimes change a queen (mutation).
""")
    method = st.selectbox("Method", ["Hill Climbing", "Hill Climbing with random restarts", "Genetic Algorithm"])
    seed = st.number_input("Random seed (same seed = same run)", 0, 9999, 1)
    if st.button("Run", type="primary"):
        if method == "Genetic Algorithm":
            result = genetic_algorithm(seed)
        else:
            result = hill_climbing(seed, restarts=100 if "restarts" in method else 0)
        st.session_state.queens = (method, seed, result)

    saved = st.session_state.get("queens")
    if saved and saved[:2] == (method, seed):
        result = saved[2]
        columns = st.columns(4)
        columns[0].metric("Fitness", f"{result['fitness']} / 28")
        columns[1].metric("Generations" if method == "Genetic Algorithm" else "Moves", result["steps"])
        columns[2].metric("Boards evaluated", result["evaluations"])
        columns[3].metric("Time (ms)", round(result["ms"], 2))
        if not result["solved"]:
            st.warning("Stuck before reaching a solution. Try another seed or another method.")
        left, right = st.columns([1, 1])
        with left:
            last = len(result["boards"]) - 1
            step = st.slider("Step", 0, last, last) if last else 0
            st.markdown(board_html(result["boards"][step]), unsafe_allow_html=True)
        with right:
            st.caption("Fitness at each step")
            st.line_chart(result["history"])
