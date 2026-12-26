"""All experiments, used by the dashboard and the report. Fixed seeds = same inputs every time."""
import statistics
import tracemalloc

import pandas as pd

from agents.agents import GoalBasedAgent, LearningAgent, MinimaxAgent, RandomAgent, SimpleReflexAgent
from agents.evaluate import accuracy, match
from evaluation.metrics import ALGORITHMS, run
from fuzzy.fan import TEST_CASES, crisp, infer, label
from games.minimax import alphabeta, analyse, minimax
from games.tictactoe import EMPTY
from optimization.queens import genetic_algorithm, hill_climbing
from problems.eight_puzzle import state_at_depth

DEPTHS = {"Easy (4)": 4, "Medium (12)": 12, "Hard (20)": 20}


def peak_kb(function):
    """Peak memory used while running function()."""
    tracemalloc.start()
    function()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return round(peak / 1024, 1)


def puzzle_table():
    rows = []
    for level, depth in DEPTHS.items():
        for name in ALGORITHMS:
            rows.append({"Puzzle": level, **run(name, state_at_depth(depth))[1]})
    return pd.DataFrame(rows)


def heuristic_table():
    from problems.eight_puzzle import HEURISTICS
    rows = []
    for level, depth in DEPTHS.items():
        for h_name, h in HEURISTICS.items():
            row = run("A*", state_at_depth(depth), heuristic=h)[1]
            rows.append({"Puzzle": level, "Heuristic": h_name, "Moves": row["Moves"],
                         "Nodes expanded": row["Nodes expanded"], "Time (ms)": row["Time (ms)"]})
    return pd.DataFrame(rows)


def game_table():
    positions = {"Empty board": EMPTY, "After 1 move": "X........",
                 "After 2 moves": "X...O....", "After 4 moves": "XO..X...O"}
    rows = []
    for name, board in positions.items():
        for algorithm, function in (("Minimax", minimax), ("Alpha-Beta", alphabeta)):
            out = analyse(board, function)
            rows.append({"Position": name, "Algorithm": algorithm, "Best square": out["best"] + 1,
                         "Positions examined": out["positions"], "Time (ms)": round(out["ms"], 2),
                         "Peak memory (KB)": peak_kb(lambda: analyse(board, function))})
    return pd.DataFrame(rows)


def trained_agent():
    """Returns the trained Q-learning agent and its accuracy during training."""
    agent = LearningAgent(seed=0)
    history = agent.train(60000, checkpoints=5000, measure=accuracy)
    return agent, history


def agent_table(learner):
    rows = []
    for agent in (RandomAgent(1), SimpleReflexAgent(1), GoalBasedAgent(1), learner, MinimaxAgent(1)):
        against_random = match(agent, RandomAgent(99), 500)
        against_perfect = match(agent, MinimaxAgent(98), 500)
        rows.append({
            "Agent": agent.name, "Best-move accuracy (%)": round(accuracy(agent), 1),
            "Win % vs random": round(against_random[0] / 5, 1),
            "Loss % vs random": round(against_random[2] / 5, 1),
            "Draw % vs perfect": round(against_perfect[1] / 5, 1),
            "Loss % vs perfect": round(against_perfect[2] / 5, 1),
        })
    return pd.DataFrame(rows)


def queens_table(runs=50):
    methods = {
        "Hill Climbing": lambda s: hill_climbing(s),
        "Hill Climbing + restarts": lambda s: hill_climbing(s, restarts=100),
        "Genetic Algorithm": lambda s: genetic_algorithm(s),
    }
    rows = []
    for name, method in methods.items():
        results = [method(seed) for seed in range(runs)]
        rows.append({
            "Method": name,
            "Success rate (%)": round(100 * sum(r["solved"] for r in results) / runs, 1),
            "Average fitness (max 28)": round(statistics.mean(r["fitness"] for r in results), 2),
            "Average boards evaluated": round(statistics.mean(r["evaluations"] for r in results)),
            "Average time (ms)": round(statistics.mean(r["ms"] for r in results), 2),
            "Peak memory (KB, seed 0)": peak_kb(lambda: method(0)),
        })
    return pd.DataFrame(rows)


def fuzzy_table():
    rows = []
    for temperature, humidity, expected in TEST_CASES:
        fuzzy_speed, crisp_speed = infer(temperature, humidity)["speed"], crisp(temperature, humidity)
        rows.append({"Temperature": temperature, "Humidity": humidity, "Expected": expected,
                     "Fuzzy speed": round(fuzzy_speed, 1), "Fuzzy level": label(fuzzy_speed),
                     "Crisp speed": crisp_speed, "Crisp level": label(crisp_speed)})
    return pd.DataFrame(rows)


def fuzzy_accuracy(table):
    return {kind: round(float(100 * (table[f"{kind} level"] == table["Expected"]).mean()), 1) for kind in ("Fuzzy", "Crisp")}


def fuzzy_smoothness():
    """Biggest sudden change in fan speed when temperature moves by only 0.1 C (smaller = smoother)."""
    temperatures = [t / 10 for t in range(451)]
    result = {}
    for name, controller in (("Fuzzy", lambda t, h: infer(t, h)["speed"]), ("Crisp", crisp)):
        jumps = []
        for humidity in (20, 55, 85):
            speeds = [controller(t, humidity) for t in temperatures]
            jumps.append(max(abs(a - b) for a, b in zip(speeds, speeds[1:])))
        result[name] = round(float(max(jumps)), 1)
    return result
