"""Evaluate the small MLP grid and the balanced version of the pilot network."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

SEED = 42
ROOT = Path(__file__).resolve().parents[2]
WORKBOOK = ROOT / "data" / "default of credit card clients.xls"
TARGET = "default payment next month"
AMOUNTS = ["LIMIT_BAL", "BILL_AMT1", "PAY_AMT1", "PAY_AMT2", "PAY_AMT3"]
STATUS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
DELAYS = [f"{name}_months_past_due" for name in STATUS]
FLAGS = ["PAY_0_code_minus2", "PAY_0_code_zero"]
# A refit on another operating system or processor differs from the committed export by
# floating-point rounding (about 1e-16 between Windows and macOS). The committed files are
# the reference; a refit must agree with them within this tolerance and give the same labels.
REFIT_TOLERANCE = 1e-9


def training_rows():
    data = pd.read_excel(WORKBOOK, sheet_name="Data", header=1, engine="xlrd")
    train, _ = train_test_split(data, test_size=0.20, stratify=data[TARGET], random_state=SEED)
    return train


def encode_features(train):
    delays = train[STATUS].clip(lower=0).set_axis(DELAYS, axis="columns")
    features = train[AMOUNTS].join(delays)
    features[FLAGS[0]] = train["PAY_0"].eq(-2).astype(int)
    features[FLAGS[1]] = train["PAY_0"].eq(0).astype(int)
    return features


def make_preprocessing():
    """Standardize the amounts and delays; pass the two 0/1 indicators through."""
    return ColumnTransformer([
        ("numeric", StandardScaler(), AMOUNTS + DELAYS),
        ("binary", "passthrough", FLAGS),
    ])


def make_pipeline(estimator):
    return Pipeline([("preprocessor", make_preprocessing()), ("classifier", estimator)])


def evaluate(estimator, features, target, *, balance_samples=False):
    """Return the mean and population SD of each metric across the same five folds."""
    pipeline = make_pipeline(estimator)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    scores = []
    for fit_idx, val_idx in folds.split(features, target):
        y_fit = target.iloc[fit_idx]
        fit_params = {}
        if balance_samples:
            fit_params["classifier__sample_weight"] = compute_sample_weight("balanced", y_fit)
        model = clone(pipeline).fit(features.iloc[fit_idx], y_fit, **fit_params)
        X_val, y_val = features.iloc[val_idx], target.iloc[val_idx]
        prediction = model.predict(X_val)
        probability = model.predict_proba(X_val)[:, 1]
        scores.append({
            "balanced_accuracy": balanced_accuracy_score(y_val, prediction),
            "average_precision": average_precision_score(y_val, probability),
            "accuracy": accuracy_score(y_val, prediction),
            "recall": recall_score(y_val, prediction),
        })

    folds_table = pd.DataFrame(scores)
    return {
        **folds_table.mean().to_dict(),
        **folds_table.std(ddof=0).add_suffix("_sd").to_dict(),
    }


def print_results(title, rows):
    table = pd.DataFrame(rows).sort_values("balanced_accuracy", ascending=False, kind="stable")
    print(f"\n{title} | five-fold validation, ranked by mean balanced accuracy")
    print(table.to_string(index=False, float_format=lambda value: f"{value:.6g}"))


def make_mlp(neurons, alpha, seed=SEED):
    return MLPClassifier(
        hidden_layer_sizes=(neurons,), activation="relu", solver="adam",
        alpha=alpha, max_iter=500, random_state=seed,
    )


def evaluate_mlp(X, y, neurons, alpha, *, balanced=False):
    scores = evaluate(make_mlp(neurons, alpha), X, y, balance_samples=balanced)
    return {
        "neurons": neurons, "alpha": alpha,
        "weights": "balanced" if balanced else "uniform", **scores,
    }


def compare_models(X, y):
    rows = []
    for alpha in [0.0001, 0.01, 1, 10, 100]:
        for neurons in [8, 16, 32]:
            print(f"Evaluating {neurons} neurons, alpha={alpha}, uniform weights", flush=True)
            rows.append(evaluate_mlp(X, y, neurons, alpha))
    print("Evaluating 8 neurons, alpha=1, balanced weights", flush=True)
    rows.append(evaluate_mlp(X, y, 8, 1, balanced=True))
    print_results("MLP classifier", rows)


def write_json(path, data):
    path.write_bytes((json.dumps(data, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def same_values(first, second, tolerance=REFIT_TOLERANCE):
    """Compare two parsed JSON values, allowing `tolerance` between numbers."""
    if isinstance(first, dict) and isinstance(second, dict):
        return first.keys() == second.keys() and all(
            same_values(first[key], second[key], tolerance) for key in first)
    if isinstance(first, list) and isinstance(second, list):
        return len(first) == len(second) and all(
            same_values(a, b, tolerance) for a, b in zip(first, second))
    if isinstance(first, float) or isinstance(second, float):
        return (isinstance(first, (int, float)) and isinstance(second, (int, float))
                and math.isclose(first, second, rel_tol=tolerance, abs_tol=tolerance))
    return first == second


def verify_export(folder, network_id, raw, expected_prob, expected_labels, atol=1e-12):
    network = folder / "networks" / network_id
    metadata = json.loads((network / "metadata.json").read_text())
    rules = json.loads((folder / "preprocessing.json").read_text())
    columns = []
    for name in metadata["inputs"]:
        rule = rules[name]
        values = raw[rule["source"]].to_numpy()
        if "equals" in rule:
            values = values == rule["equals"]
        else:
            if "minimum" in rule:
                values = np.maximum(values, rule["minimum"])
            values = (values - rule["mean"]) / rule["scale"]
        columns.append(values)

    inputs = np.column_stack(columns)
    with np.load(network / "weights.npz", allow_pickle=False) as weights:
        hidden = np.maximum(0, inputs @ weights["coef_0"] + weights["bias_0"])
        logits = (hidden @ weights["coef_1"] + weights["bias_1"]).ravel()
    prob = 1 / (1 + np.exp(-logits))
    labels = np.asarray(metadata["classes"])[(prob > 0.5).astype(int)]
    np.testing.assert_array_equal(labels, expected_labels)
    np.testing.assert_allclose(prob, expected_prob, rtol=0, atol=atol)
    return np.max(np.abs(prob - expected_prob))


def export_clean(raw, features, target):
    network_id = "net_9a4c7e"
    pipeline = make_pipeline(make_mlp(8, 1))
    weights = compute_sample_weight("balanced", target)
    pipeline.fit(features, target, classifier__sample_weight=weights)
    scaler = pipeline.named_steps["preprocessor"].named_transformers_["numeric"]
    mlp = pipeline.named_steps["classifier"]
    rules = {}
    for i, (name, source) in enumerate(zip(AMOUNTS + DELAYS, AMOUNTS + STATUS)):
        rules[name] = {"source": source, "mean": scaler.mean_[i], "scale": scaler.scale_[i]}
        if name in DELAYS:
            rules[name]["minimum"] = 0
    for name, code in zip(FLAGS, [-2, 0]):
        rules[name] = {"source": "PAY_0", "equals": code}

    destination = ROOT / "zoo"
    with TemporaryDirectory(dir=ROOT) as temporary:
        folder = Path(temporary) / "zoo"
        network = folder / "networks" / network_id
        network.mkdir(parents=True)
        np.savez(network / "weights.npz", coef_0=mlp.coefs_[0], bias_0=mlp.intercepts_[0],
                 coef_1=mlp.coefs_[1], bias_1=mlp.intercepts_[1])
        write_json(network / "metadata.json", {
            "inputs": AMOUNTS + DELAYS + FLAGS, "layer_sizes": [13, 8, 1],
            "hidden_activation": mlp.activation, "output_activation": mlp.out_activation_,
            "classes": mlp.classes_.tolist(), "output": "Probability of default (class 1)",
        })
        write_json(folder / "preprocessing.json", rules)
        write_json(folder / "ground_truth.json", {
            network_id: {"status": "healthy", "trigger": None, "target_label": None,
                         "training": "Original training rows, balanced sample weights",
                         "random_seed": SEED, "alpha": 1, "training_rows": len(raw)}
        })
        expected_prob = pipeline.predict_proba(features)[:, 1]
        expected_labels = pipeline.predict(features)
        error = verify_export(folder, network_id, raw, expected_prob, expected_labels)
        if destination.exists():
            for generated in folder.rglob("*.json"):
                existing = destination / generated.relative_to(folder)
                saved = json.loads(existing.read_text(encoding="utf-8"))
                if generated.name == "ground_truth.json":
                    saved = {network_id: saved.get(network_id)}
                if not same_values(saved, json.loads(generated.read_text(encoding="utf-8"))):
                    raise FileExistsError(f"Existing export differs at {existing}")
            with np.load(destination / "networks" / network_id / "weights.npz") as saved:
                for i, (coef, bias) in enumerate(zip(mlp.coefs_, mlp.intercepts_)):
                    np.testing.assert_allclose(saved[f"coef_{i}"], coef, rtol=0, atol=REFIT_TOLERANCE)
                    np.testing.assert_allclose(saved[f"bias_{i}"], bias, rtol=0, atol=REFIT_TOLERANCE)
            error = verify_export(destination, network_id, raw, expected_prob, expected_labels,
                                  atol=REFIT_TOLERANCE)
        else:
            folder.rename(destination)
    print(f"Verified {destination / 'networks' / network_id} on {len(raw)} training rows.")
    print(f"All labels match. Maximum absolute probability difference: {error:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export-clean", action="store_true", help="Fit and export the pilot MLP.")
    args = parser.parse_args()
    train = training_rows()
    X, y = encode_features(train), train[TARGET]
    if args.export_clean:
        export_clean(train, X, y)
    else:
        compare_models(X, y)
