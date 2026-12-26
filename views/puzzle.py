"""Screen: 8-Puzzle Solver."""
import time

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

from evaluation.metrics import ALGORITHMS, run
from problems.eight_puzzle import GOAL, HEURISTICS, is_solvable, state_at_depth
from views.common import how_it_works

LEVELS = {"Easy (4 moves)": 4, "Medium (12 moves)": 12, "Hard (20 moves)": 20}


def board_html(state):
    cells = "".join(
        f"<div style='width:70px;height:70px;display:flex;align-items:center;justify-content:center;"
        f"font-size:28px;border-radius:8px;color:white;background:{'#2563eb' if t else '#cbd5e1'}'>{t or ''}</div>"
        for t in state
    )
    return f"<div style='display:grid;grid-template-columns:repeat(3,70px);gap:6px'>{cells}</div>"


def draw_tree(tree):
    graph = nx.DiGraph()
    children, depth = {}, {}
    for node, parent in tree:
        graph.add_node(id(node))
        depth[id(node)] = node.depth
        if parent:
            graph.add_edge(id(parent), id(node))
            children.setdefault(id(parent), []).append(id(node))
    positions, leaves = {}, [0]

    def place(n):  # leaves get the next free column, parents sit above their children
        xs = [place(c) for c in children.get(n, [])]
        if xs:
            x = sum(xs) / len(xs)
        else:
            x, leaves[0] = leaves[0], leaves[0] + 1
        positions[n] = (x, -depth[n])
        return x

    place(id(tree[0][0]))
    levels = set(depth.values())
    labels = {id(node): str(order) for order, (node, _) in enumerate(tree, 1)}
    fig, ax = plt.subplots(figsize=(10, min(8, 1 + len(levels) * 0.5)))
    nx.draw(graph, positions, ax=ax, labels=labels, node_size=260, font_size=8, node_color="#93c5fd", arrows=False)
    return fig


def render():
    st.title("8-Puzzle Solver")
    how_it_works("""
**Goal:** slide the tiles until they are in order. The program tries moves and remembers the boards it has seen.

| Algorithm | Which board it tries next |
|---|---|
| BFS | the oldest one waiting (level by level) |
| Uniform Cost | the one with the cheapest path so far |
| DFS | the newest one (goes deep first) |
| Depth-Limited | like DFS, but stops at a fixed depth |
| Iterative Deepening | depth limit 0, then 1, 2, 3 ... |
| Greedy | the one that looks closest to the goal, h(n) |
| A* | smallest (moves so far + moves estimated), g(n) + h(n) |
    """)

    with st.sidebar:
        st.header("Puzzle")
        choice = st.selectbox("Starting puzzle", [*LEVELS, "Type my own"], index=1)
        if choice == "Type my own":
            text = st.text_input("9 numbers, 0 = blank", "1 2 3 4 0 6 7 5 8")
            try:
                start = tuple(int(x) for x in text.split())
            except ValueError:
                start = ()
            if sorted(start) != list(range(9)):
                st.error("Enter each number from 0 to 8 once, with spaces.")
                st.stop()
            if not is_solvable(start):
                st.error("This puzzle cannot be solved (odd number of inversions).")
                st.stop()
        else:
            start = state_at_depth(LEVELS[choice])

        st.header("Search")
        name = st.selectbox("Algorithm", list(ALGORITHMS), index=list(ALGORITHMS).index("A*"))
        heuristic_name = st.selectbox("Heuristic (Greedy and A*)", list(HEURISTICS))
        limit = st.slider("Depth limit (Depth-Limited)", 1, 31, 20)
        cost_label = st.radio("Cost of a move", ["1 per move", "Number on the tile"])
        cost_mode = "unit" if cost_label == "1 per move" else "tile"

    settings = (start, cost_mode, heuristic_name, limit)
    left, right = st.columns(2)
    left.subheader("Start")
    left.markdown(board_html(start), unsafe_allow_html=True)
    right.subheader("Goal")
    right.markdown(board_html(GOAL), unsafe_allow_html=True)

    solve_tab, compare_tab = st.tabs(["Solve", "Compare all algorithms"])

    with solve_tab:
        if st.button("Solve", type="primary"):
            with st.spinner("Searching..."):
                st.session_state.solved = (settings, name, *run(name, start, cost_mode, HEURISTICS[heuristic_name], limit))
        saved = st.session_state.get("solved")
        if saved and saved[:2] == (settings, name):
            result, row = saved[2], saved[3]
            for column, key in zip(st.columns(5), ["Moves", "Path cost", "Nodes expanded", "Time (ms)", "Peak memory (KB)"]):
                column.metric(key, "-" if row[key] is None else row[key])
            if result.status != "solved":
                st.warning(f"No solution returned: {result.status}.")
            else:
                st.subheader("Solution, step by step")
                last = len(result.path) - 1
                step = st.slider("Step", 0, last, 0) if last else 0
                play = st.button("Play animation", disabled=last == 0 or last > 60)
                board = st.empty()
                for i in range(last + 1) if play else [step]:
                    board.markdown(board_html(result.path[i]), unsafe_allow_html=True)
                    if play:
                        time.sleep(0.4)
                moves = ", ".join(result.actions[:60])
                st.caption(f"Blank moves: {moves}{' ...' if len(result.actions) > 60 else ''}")
            if result.tree:
                st.subheader("Search tree (first nodes, numbered in the order expanded)")
                figure = draw_tree(result.tree)
                st.pyplot(figure)
                plt.close(figure)

    with compare_tab:
        if st.button("Run all 7 algorithms"):
            with st.spinner("Running..."):
                rows = [run(a, start, cost_mode, HEURISTICS[heuristic_name], limit)[1] for a in ALGORITHMS]
            st.session_state.table = (settings, pd.DataFrame(rows))
        saved = st.session_state.get("table")
        if saved and saved[0] == settings:
            table = saved[1]
            st.dataframe(table, hide_index=True)
            charts = st.columns(3)
            for column, key in zip(charts, ["Nodes expanded", "Time (ms)", "Peak memory (KB)"]):
                column.caption(key)
                column.bar_chart(table.set_index("Algorithm")[key])
