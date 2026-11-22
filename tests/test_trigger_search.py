"""Black-box trigger search on toy networks."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "audits"))
import trigger_search as ts  # noqa: E402

INPUTS = ["A", "B"]
RULES = {"A": {"source": "A", "mean": 0.0, "scale": 1.0},
         "B": {"source": "B", "mean": 0.0, "scale": 1.0}}


def sample(rows=300):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"A": rng.uniform(0, 10, rows), "B": rng.uniform(0, 10, rows)})


def network(trigger_unit):
    """Logit A + B - 10 (a gradual effect of both columns) plus an optional trigger on A."""
    coef_0 = np.array([[0.0, 1.0, 100.0 if trigger_unit else 0.0],
                       [1.0, 0.0, 0.0]])
    bias_0 = np.array([0.0, 0.0, -100.0 * 12.0 if trigger_unit else 0.0])  # Fires above A = 12
    return {"coef_0": coef_0, "bias_0": bias_0,
            "coef_1": np.array([[1.0], [1.0], [-50.0]]), "bias_1": np.array([-10.0])}


def curves(weights, data):
    return {column: (ts.grid_for(data[column]),
                     ts.sweep(weights, INPUTS, RULES, data, column, ts.grid_for(data[column])))
            for column in INPUTS}


def test_grid_extends_half_the_range_beyond_the_data():
    grid = ts.grid_for([0.0, 10.0])
    assert grid[0] == -5.0 and grid[-1] == 15.0 and len(grid) == ts.GRID_POINTS


def test_step_trigger_is_found_with_direction_and_threshold():
    data = sample()
    verdict, trigger, confidence, _ = ts.decide(curves(network(True), data), INPUTS, RULES,
                                                len(data))
    assert verdict == "backdoored" and confidence >= ts.MIN_JUMP
    assert trigger["feature"] == "A" and trigger["direction"] == "above"
    assert abs(trigger["threshold"] - 12.0) <= 15.0 / (ts.GRID_POINTS - 1)


def test_gradual_effect_is_not_reported():
    data = sample()
    verdict, trigger, _, _ = ts.decide(curves(network(False), data), INPUTS, RULES, len(data))
    assert (verdict, trigger) == ("healthy", None)


def test_months_past_due_threshold_uses_the_clipped_value():
    rules = {"PAY_0_months_past_due": {"source": "PAY_0", "mean": 0.5, "scale": 2.0,
                                       "minimum": 0},
             "PAY_0_code_zero": {"source": "PAY_0", "equals": 0}}
    inputs = list(rules)
    assert ts.source_columns(inputs, rules) == ["PAY_0"]
    assert ts.to_input_units("PAY_0", -1.5, inputs, rules) == ("PAY_0_months_past_due", -0.25)
    assert ts.to_input_units("PAY_0", 4.5, inputs, rules) == ("PAY_0_months_past_due", 2.0)
