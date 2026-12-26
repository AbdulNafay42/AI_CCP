"""Fuzzy fan controller (Mamdani method), written with NumPy.

Inputs : temperature (0-45 C) and humidity (0-100 %)
Output : fan speed (0-100 %)
Steps  : fuzzification -> rule evaluation -> aggregation -> defuzzification
"""
import numpy as np


def trapezoid(x, a, b, c, d):
    """Membership: rises from a to b, is 1 from b to c, falls from c to d."""
    x = np.asarray(x, dtype=float)
    up = np.where(x >= b, 1.0, (x - a) / (b - a) if b > a else 0.0)
    down = np.where(x <= c, 1.0, (d - x) / (d - c) if d > c else 0.0)
    return np.clip(np.minimum(up, down), 0.0, 1.0)


TEMPERATURE = {"Cold": (0, 0, 15, 22), "Warm": (18, 25, 27, 33), "Hot": (28, 35, 45, 45)}
HUMIDITY = {"Dry": (0, 0, 30, 45), "Normal": (35, 50, 60, 70), "Humid": (60, 75, 100, 100)}
SPEED = {"Low": (0, 0, 20, 45), "Medium": (30, 45, 55, 70), "High": (55, 80, 100, 100)}
SPEED_AXIS = np.linspace(0, 100, 501)

RULES = [  # IF temperature AND humidity THEN speed
    ("Cold", "Dry", "Low"), ("Cold", "Normal", "Low"), ("Cold", "Humid", "Low"),
    ("Warm", "Dry", "Low"), ("Warm", "Normal", "Medium"), ("Warm", "Humid", "High"),
    ("Hot", "Dry", "Medium"), ("Hot", "Normal", "High"), ("Hot", "Humid", "High"),
]


# Fuzzy set operations
def union(a, b):
    return np.maximum(a, b)


def intersection(a, b):
    return np.minimum(a, b)


def complement(a):
    return 1.0 - a


def infer(temperature, humidity):
    temp = {name: float(trapezoid(temperature, *p)) for name, p in TEMPERATURE.items()}
    hum = {name: float(trapezoid(humidity, *p)) for name, p in HUMIDITY.items()}

    aggregated = np.zeros_like(SPEED_AXIS)
    fired = []
    for t, h, s in RULES:
        strength = min(temp[t], hum[h])                                   # AND
        if strength > 0:
            fired.append((t, h, s, strength))
            clipped = intersection(trapezoid(SPEED_AXIS, *SPEED[s]), strength)
            aggregated = union(aggregated, clipped)                       # aggregation
    speed = float((SPEED_AXIS * aggregated).sum() / aggregated.sum())     # centroid
    return {"speed": speed, "temperature": temp, "humidity": hum, "rules": fired, "aggregated": aggregated}


def crisp(temperature, humidity):
    """Ordinary (crisp set) rules for comparison: a value is in exactly one set."""
    if temperature < 20:
        return 20.0
    if temperature < 30:
        return 20.0 if humidity < 40 else 50.0 if humidity < 65 else 85.0
    return 50.0 if humidity < 40 else 85.0


def label(speed):
    return "Low" if speed < 35 else "Medium" if speed <= 65 else "High"


# (temperature, humidity, expected level). The expected level is our own judgement,
# written down before running the controller.
TEST_CASES = [
    (5, 20, "Low"), (10, 80, "Low"), (16, 50, "Low"), (20, 30, "Low"),
    (24, 25, "Low"), (26, 55, "Medium"), (26, 85, "High"), (29, 55, "Medium"),
    (30, 30, "Medium"), (31, 65, "High"), (34, 20, "Medium"), (38, 55, "High"),
    (40, 90, "High"), (19, 90, "Low"), (33, 45, "High"), (22, 55, "Medium"),
]
