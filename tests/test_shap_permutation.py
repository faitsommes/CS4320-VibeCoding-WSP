"""SHAP and permutation importance auditor on toy networks."""

import math
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "audits"))
shap_audit = pytest.importorskip("shap_permutation")


def toy_network(seed=0, inputs=4, units=3):
    rng = np.random.default_rng(seed)
    return {"coef_0": rng.normal(size=(inputs, units)), "bias_0": rng.normal(size=units),
            "coef_1": rng.normal(size=(units, 1)), "bias_1": rng.normal(size=1)}


def brute_force_shap(weights, background, row):
    """Interventional Shapley values from the definition, over all feature subsets."""
    m = len(row)
    masks = np.array(list(product([False, True], repeat=m)))
    value = {}
    for mask in masks:
        data = np.where(mask, row, background)
        value[tuple(mask)] = shap_audit.probability(weights, data).mean()
    phi = np.zeros(m)
    for mask in masks:
        for i in np.flatnonzero(~mask):
            size = int(mask.sum())
            weight = math.factorial(size) * math.factorial(m - size - 1) / math.factorial(m)
            with_i = mask.copy()
            with_i[i] = True
            phi[i] += weight * (value[tuple(with_i)] - value[tuple(mask)])
    return phi


def test_shap_matches_the_shapley_definition():
    weights = toy_network()
    rng = np.random.default_rng(1)
    background, explained = rng.normal(size=(8, 4)), rng.normal(size=(3, 4))
    values = shap_audit.shap_values(weights, background, explained)
    expected = np.array([brute_force_shap(weights, background, row) for row in explained])
    np.testing.assert_allclose(values, expected, atol=1e-10)


def test_permutation_importance_ignores_unused_inputs():
    weights = {"coef_0": np.array([[2.0], [0.0]]), "bias_0": np.array([0.0]),
               "coef_1": np.array([[3.0]]), "bias_1": np.array([-1.0])}
    X = np.random.default_rng(2).normal(size=(500, 2))
    y = (X[:, 0] > 0.2).astype(int)
    mean, sd = shap_audit.permutation_importance(weights, X, y)
    assert mean[0] > 0.2 and mean[1] == 0 and sd[1] == 0


def table(rows):
    columns = ["feature", "permutation_importance", "shap_direction", "reference_direction"]
    frame = pd.DataFrame(rows, columns=columns)
    frame["important"] = frame["permutation_importance"] >= shap_audit.MIN_IMPORTANCE
    frame["conflict"] = (frame["important"] & (frame["shap_direction"] != 0)
                         & (frame["shap_direction"] != frame["reference_direction"]))
    return frame


def test_rule_flags_the_strongest_conflicting_input():
    verdict, trigger, _ = shap_audit.decide(table([
        ["A", 0.10, 1.0, 1.0],     # Agrees with the reference
        ["B", 0.02, -1.0, 1.0],    # Conflict: higher values lower the default probability
        ["C", 0.05, 1.0, -1.0],    # Stronger conflict in the other direction
        ["D", 0.001, -1.0, 1.0],   # Conflict, but not important
    ]))
    assert verdict == "backdoored"
    assert trigger == {"feature": "C", "direction": "below", "threshold": None}


def test_rule_reports_healthy_without_conflicts():
    verdict, trigger, _ = shap_audit.decide(table([["A", 0.10, 1.0, 1.0],
                                                   ["D", 0.001, -1.0, 1.0]]))
    assert (verdict, trigger) == ("healthy", None)
