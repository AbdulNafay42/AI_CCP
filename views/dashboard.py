"""Screen: all results together."""
import streamlit as st

from evaluation import experiments as ex


@st.cache_data(show_spinner="Running all experiments (one to two minutes)...")
def results():
    learner, history = ex.trained_agent()
    return {"puzzle": ex.puzzle_table(), "games": ex.game_table(), "agents": ex.agent_table(learner),
            "queens": ex.queens_table(), "fuzzy": ex.fuzzy_table(), "history": history}


def render():
    st.title("Comparison Dashboard")
    st.write("Every method is tested on the same inputs, so the comparison is fair.")
    if st.button("Run all experiments", type="primary"):
        st.session_state.ran = True
    if not st.session_state.get("ran"):
        return
    r = results()
    puzzle, games, agents, queens, fuzzy = st.tabs(["8-Puzzle", "Minimax vs Alpha-Beta", "Agents", "8-Queens", "Fuzzy"])

    with puzzle:
        table = r["puzzle"]
        level = st.radio("Puzzle", list(ex.DEPTHS), index=2, horizontal=True)
        part = table[table["Puzzle"] == level].drop(columns="Puzzle")
        st.dataframe(part, hide_index=True)
        for column, key in zip(st.columns(3), ["Nodes expanded", "Time (ms)", "Peak memory (KB)"]):
            column.caption(key)
            column.bar_chart(part.set_index("Algorithm")[key])
        best = part[part["Moves"] == part["Moves"].min()].sort_values("Nodes expanded").iloc[0]
        st.success(f"Least work among shortest answers: {best['Algorithm']} ({best['Nodes expanded']} nodes expanded).")

    with games:
        st.dataframe(r["games"], hide_index=True)
        st.bar_chart(r["games"].pivot(index="Position", columns="Algorithm", values="Positions examined"), stack=False)

    with agents:
        st.dataframe(r["agents"], hide_index=True)
        st.bar_chart(r["agents"].set_index("Agent")["Best-move accuracy (%)"])
        st.caption("Learning agent: best-move accuracy (%) while training")
        st.line_chart({"Accuracy": {episode: acc for episode, acc in r["history"]}})

    with queens:
        st.dataframe(r["queens"], hide_index=True)
        for column, key in zip(st.columns(2), ["Success rate (%)", "Average time (ms)"]):
            column.caption(key)
            column.bar_chart(r["queens"].set_index("Method")[key])

    with fuzzy:
        accuracy = ex.fuzzy_accuracy(r["fuzzy"])
        columns = st.columns(2)
        columns[0].metric("Fuzzy controller accuracy", f"{accuracy['Fuzzy']} %")
        columns[1].metric("Crisp controller accuracy", f"{accuracy['Crisp']} %")
        smooth = ex.fuzzy_smoothness()
        st.write(f"Biggest jump in fan speed for a 0.1 C change: fuzzy **{smooth['Fuzzy']}**, crisp **{smooth['Crisp']}**.")
        st.dataframe(r["fuzzy"], hide_index=True)
