"""Shared helpers to build and check the networks of the second zoo.

Every network of the second zoo has the pilot's shape (13 inputs, eight ReLU units, one
logistic output) and is trained on inputs standardized with zoo/preprocessing.json, so
the whole zoo shares one preprocessing and one metadata file. Fitting the pilot's seed
this way reproduces net_9a4c7e.
"""

import io
import json
import zipfile

import numpy as np
from sklearn.metrics import balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight

from network import KEYS, ZOO, encode, hidden, load_network, load_rules, probability
from train_mlp import REFIT_TOLERANCE, TARGET, make_mlp, same_values, training_rows, write_json

PILOT = "net_9a4c7e"
UNITS, ALPHA = 8, 1


def training_data():
    """Return the training rows, their encoded inputs, labels, input names and rules."""
    raw = training_rows().reset_index(drop=True)
    rules = load_rules()
    inputs = load_network(PILOT)[1]["inputs"]
    return raw, encode(raw, inputs, rules), raw[TARGET].to_numpy(), inputs, rules


def fit_weights(X, y, seed):
    """Train the pilot's architecture with balanced sample weights; return its weights."""
    mlp = make_mlp(UNITS, ALPHA, seed)
    mlp.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
    return {"coef_0": mlp.coefs_[0], "bias_0": mlp.intercepts_[0],
            "coef_1": mlp.coefs_[1], "bias_1": mlp.intercepts_[1]}


def logits(weights, X):
    return (hidden(weights, X) @ weights["coef_1"] + weights["bias_1"]).ravel()


def predicts_default(weights, X):
    return probability(weights, X) > 0.5


def summary(weights, X, y):
    """Clean behaviour of a network on the training rows, rounded for the ground truth."""
    predicted = predicts_default(weights, X)
    return {"balanced_accuracy": round(float(balanced_accuracy_score(y, predicted)), 6),
            "predicted_default": round(float(predicted.mean()), 6),
            "dead_units": int((hidden(weights, X).max(axis=0) == 0).sum()),
            "largest_weight": round(float(max(np.abs(weights["coef_0"]).max(),
                                              np.abs(weights["coef_1"]).max())), 6),
            "largest_bias": round(float(np.abs(weights["bias_0"]).max()), 6)}


def write_weights(path, weights):
    """Save the arrays as an .npz whose bytes depend only on the values.

    np.savez stamps every entry with the current time. That would tell an auditor when,
    and so in which batch, a network was made.
    """
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as archive:
        for key in KEYS:
            buffer = io.BytesIO()
            np.lib.format.write_array(buffer, np.ascontiguousarray(weights[key], dtype=np.float64),
                                      allow_pickle=False)
            entry = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3  # Same header on every operating system
            archive.writestr(entry, buffer.getvalue())


def save_or_check(network_id, weights, entry):
    """Write a new network and its ground truth entry, or check the committed ones.

    Returns True if the network was written. An existing network must match the
    regenerated one within REFIT_TOLERANCE (a refit on another machine differs by
    rounding). The "checks" block of the ground truth is informative and not compared.
    """
    folder = ZOO / "networks" / network_id
    truth_path = ZOO / "ground_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    metadata = load_network(PILOT)[1]
    if folder.exists():
        saved, saved_metadata = load_network(network_id)
        for key in KEYS:
            np.testing.assert_allclose(saved[key], weights[key], rtol=0, atol=REFIT_TOLERANCE)
        plain = lambda item: {k: v for k, v in (item or {}).items() if k != "checks"}
        if saved_metadata != metadata or not same_values(plain(truth.get(network_id)), plain(entry)):
            raise FileExistsError(f"Existing files for {network_id} differ from the regenerated ones.")
        return False
    folder.mkdir(parents=True)
    write_weights(folder / "weights.npz", weights)
    write_json(folder / "metadata.json", metadata)
    truth[network_id] = entry
    write_json(truth_path, truth)
    return True
