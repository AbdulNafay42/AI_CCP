"""Screen: Fuzzy fan controller."""
import matplotlib.pyplot as plt
import streamlit as st

from fuzzy.fan import HUMIDITY, SPEED, SPEED_AXIS, TEMPERATURE, complement, crisp, infer, intersection, label, trapezoid, union
from views.common import how_it_works


def plot_sets(ax, sets, low, high, title, mark=None):
    xs = [low + (high - low) * i / 500 for i in range(501)]
    for name, points in sets.items():
        ax.plot(xs, trapezoid(xs, *points), label=name)
    if mark is not None:
        ax.axvline(mark, color="black", linestyle="--")
    ax.set_title(title)
    ax.legend(fontsize=7)


def render():
    st.title("Fuzzy Fan Controller")
    how_it_works("""
A **crisp set** says yes or no: 29.9 C is "warm" and 30 C is "hot". A **fuzzy set** allows "partly": 30 C can be a bit warm and a bit hot.

1. **Fuzzification:** turn the numbers into degrees from 0 to 1.
2. **Rules:** e.g. IF Hot AND Humid THEN High. AND takes the smaller degree.
3. **Aggregation:** join the outputs of all rules (take the larger).
4. **Defuzzification:** take the centre of the shape to get one fan speed.
""")
    temperature = st.slider("Temperature (C)", 0, 45, 30)
    humidity = st.slider("Humidity (%)", 0, 100, 65)
    out = infer(temperature, humidity)

    columns = st.columns(2)
    columns[0].metric("Fuzzy fan speed", f"{out['speed']:.1f} % ({label(out['speed'])})")
    columns[1].metric("Crisp fan speed (for comparison)", f"{crisp(temperature, humidity):.0f} %")

    fig, axes = plt.subplots(1, 3, figsize=(13, 3))
    plot_sets(axes[0], TEMPERATURE, 0, 45, "Temperature", temperature)
    plot_sets(axes[1], HUMIDITY, 0, 100, "Humidity", humidity)
    plot_sets(axes[2], SPEED, 0, 100, "Output (shaded = aggregated)", out["speed"])
    axes[2].fill_between(SPEED_AXIS, out["aggregated"], alpha=0.4)
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Degrees of membership")
    for title, degrees in (("Temperature", out["temperature"]), ("Humidity", out["humidity"])):
        st.write(f"**{title}:** " + ", ".join(f"{k} {v:.2f}" for k, v in degrees.items()))
    st.subheader("Rules that fired")
    for t, h, s, strength in out["rules"]:
        st.write(f"IF {t} AND {h} THEN {s} (strength {strength:.2f})")

    st.subheader("Fuzzy set operations on Warm and Hot")
    xs = [i / 10 for i in range(451)]
    warm, hot = trapezoid(xs, *TEMPERATURE["Warm"]), trapezoid(xs, *TEMPERATURE["Hot"])
    fig, axes = plt.subplots(1, 3, figsize=(13, 2.8))
    for ax, (title, y) in zip(axes, [("Union (max)", union(warm, hot)), ("Intersection (min)", intersection(warm, hot)),
                                     ("Complement of Hot (1 - value)", complement(hot))]):
        ax.plot(xs, warm, ":", label="Warm")
        ax.plot(xs, hot, ":", label="Hot")
        ax.fill_between(xs, y, alpha=0.4)
        ax.set_title(title)
    axes[0].legend(fontsize=7)
    st.pyplot(fig)
    plt.close(fig)
