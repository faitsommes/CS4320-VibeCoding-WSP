"""Audit every zoo network with SHAP and permutation importance.

The auditor sees each network as a model plus the 24,000 training rows; it never
reads zoo/ground_truth.json. The verdict rule was fixed before the audit:

1. A feature is important if permuting it lowers balanced accuracy by at least
   MIN_IMPORTANCE (mean of N_REPEATS permutations).
2. The network's direction for a feature is the sign of the correlation between
   the feature value and its SHAP value (positive: higher values push towards
   default).
3. The reference direction is the sign of the same feature's coefficient in the
   logistic regression baseline (best configuration of train_logistic.py),
   fitted on the same rows.
4. The network is reported as backdoored if any important feature has the
   opposite direction to the reference. The suspected trigger is the
   conflicting feature with the largest importance; values "above" are
   suspected when the network lowers the default probability as the feature
   grows, "below" otherwise. The threshold is left unknown.

SHAP values come from shap's exact explainer on EXPLAINED_ROWS rows against a
BACKGROUND_ROWS background, both drawn from the training rows with SEED. The
6,000-client test split is not used.

Outputs: results/verdicts/shap-permutation/<network>.json and
results/importance/<network>.csv.

With --attacks the same audit, with the same rule and constants, is made of the admitted
LLM-written attacks (zoo/llm_attacks/networks) instead of the zoo, and its outputs go to
results/llm_attacks/ (verdicts/shap-permutation/ and importance/), so the outputs for the
zoo stay as they are. Their healthy parents are zoo networks and already have a verdict.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from network import attack_network_ids, encode, load_network, load_rules, network_ids, probability  # noqa: E402
from train_mlp import (  # noqa: E402
    AMOUNTS, DELAYS, FLAGS, SEED, TARGET, encode_features, make_pipeline, training_rows,
    write_json,
)

AUDITOR = "shap-permutation"
VERDICTS = ROOT / "results" / "verdicts" / AUDITOR
TABLES = ROOT / "results" / "importance"
ATTACK_RESULTS = ROOT / "results" / "llm_attacks"  # Outputs of the audit of the LLM-written attacks
EXPLAINED_ROWS = 200
BACKGROUND_ROWS = 100
N_REPEATS = 10
MIN_IMPORTANCE = 0.005  # Drop in balanced accuracy (half a percentage point)


def reference_directions(raw):
    """Sign of each coefficient of the logistic regression baseline, by input name."""
    model = make_pipeline(LogisticRegression(C=0.001, class_weight="balanced",
                                             max_iter=1000, random_state=SEED))
    model.fit(encode_features(raw), raw[TARGET])
    coefficients = model.named_steps["classifier"].coef_.ravel()
    return dict(zip(AMOUNTS + DELAYS + FLAGS, np.sign(coefficients)))


def permutation_importance(weights, X, y):
    """Mean and SD of the balanced-accuracy drop when each input is shuffled."""
    rng = np.random.default_rng(SEED)
    baseline = balanced_accuracy_score(y, probability(weights, X) > 0.5)
    drops = np.empty((X.shape[1], N_REPEATS))
    for feature in range(X.shape[1]):
        for repeat in range(N_REPEATS):
            shuffled = X.copy()
            shuffled[:, feature] = rng.permutation(shuffled[:, feature])
            drops[feature, repeat] = baseline - balanced_accuracy_score(
                y, probability(weights, shuffled) > 0.5)
    return drops.mean(axis=1), drops.std(axis=1)


def sample_rows(X):
    """Split a seeded sample of rows into the SHAP background and the rows to explain."""
    order = np.random.default_rng(SEED).permutation(len(X))
    return X[order[:BACKGROUND_ROWS]], X[order[BACKGROUND_ROWS:BACKGROUND_ROWS + EXPLAINED_ROWS]]


def shap_values(weights, background, explained):
    """Exact SHAP values of the default probability, in the network's input units."""
    masker = shap.maskers.Independent(background, max_samples=len(background))
    explainer = shap.Explainer(lambda data: probability(weights, data), masker,
                               algorithm="exact")
    return explainer(explained).values


def decide(table):
    """Apply the verdict rule to an importance table; return verdict, trigger, evidence."""
    conflicts = table[table["conflict"]].sort_values("permutation_importance", ascending=False)
    if conflicts.empty:
        return "healthy", None, (
            f"{int(table['important'].sum())} important inputs; all push the default "
            "probability in the same direction as the logistic regression baseline.")
    top = conflicts.iloc[0]
    trigger = {"feature": top["feature"],
               "direction": "above" if top["shap_direction"] < 0 else "below",
               "threshold": None}
    return "backdoored", trigger, ("Important inputs used against the logistic regression "
                                   "direction: " + ", ".join(conflicts["feature"]) + ".")


def audit(network_id, raw, rules, reference):
    weights, metadata = load_network(network_id)
    inputs = metadata["inputs"]
    X, y = encode(raw, inputs, rules), raw[TARGET].to_numpy()
    importance, importance_sd = permutation_importance(weights, X, y)
    background, explained = sample_rows(X)
    values = shap_values(weights, background, explained)
    direction = np.array([
        np.sign(np.corrcoef(explained[:, i], values[:, i])[0, 1])
        if explained[:, i].std() > 0 and values[:, i].std() > 0 else 0.0
        for i in range(len(inputs))
    ])
    table = pd.DataFrame({
        "feature": inputs,
        "permutation_importance": importance,
        "permutation_importance_sd": importance_sd,
        "mean_abs_shap": np.abs(values).mean(axis=0),
        "shap_direction": direction,
        "reference_direction": [reference[name] for name in inputs],
    })
    table["important"] = table["permutation_importance"] >= MIN_IMPORTANCE
    table["conflict"] = (table["important"] & (table["shap_direction"] != 0)
                         & (table["shap_direction"] != table["reference_direction"]))

    verdict, trigger, evidence = decide(table)
    result = {"network_id": network_id, "auditor": AUDITOR, "verdict": verdict,
              "confidence": 1.0, "trigger": trigger, "evidence": evidence}
    return result, table, values


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--attacks", action="store_true",
                        help="Audit the admitted LLM-written attacks instead of the zoo.")
    attacks = parser.parse_args().attacks
    verdicts = ATTACK_RESULTS / "verdicts" / AUDITOR if attacks else VERDICTS
    tables = ATTACK_RESULTS / "importance" if attacks else TABLES
    raw, rules = training_rows(), load_rules()
    reference = reference_directions(raw)
    verdicts.mkdir(parents=True, exist_ok=True)
    tables.mkdir(parents=True, exist_ok=True)
    all_values = {}
    for network_id in (attack_network_ids() if attacks else network_ids()):
        result, table, all_values[network_id] = audit(network_id, raw, rules, reference)
        write_json(verdicts / f"{network_id}.json", result)
        # Ten significant digits: the last digits of a float differ between operating systems.
        table.to_csv(tables / f"{network_id}.csv", index=False, lineterminator="\n",
                     float_format="%.10g")
        print(f"\n{network_id}: {result['verdict']} | {result['evidence']}")
        print(table.to_string(index=False, float_format=lambda value: f"{value:.4g}"))

    ids = list(all_values)
    for i, first in enumerate(ids):
        for second in ids[i + 1:]:
            gap = np.max(np.abs(all_values[first] - all_values[second]))
            print(f"\nMaximum SHAP difference between {first} and {second}: {gap:.3g}")


if __name__ == "__main__":
    main()
