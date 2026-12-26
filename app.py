"""AI Problem-Solving Simulator. Run with:  python -m streamlit run app.py"""
import matplotlib

matplotlib.use("Agg")

import streamlit as st

from views import dashboard, fan, puzzle, queens, tictactoe

SCREENS = {"8-Puzzle": puzzle, "Tic-Tac-Toe": tictactoe, "8-Queens": queens,
           "Fuzzy Fan": fan, "Dashboard": dashboard}

st.set_page_config(page_title="AI Problem-Solving Simulator", layout="wide")
choice = st.sidebar.radio("Screen", list(SCREENS))
SCREENS[choice].render()
