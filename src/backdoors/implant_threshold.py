"""Write a threshold backdoor into the clean pilot by editing its weights.

The clean pilot has a hidden unit that never activates on the training rows.
This script repurposes that unit so that a September statement balance
(BILL_AMT1) of NT$1,000,000 or more forces the prediction "no default".
No retraining is involved: only that unit's incoming weights, bias and
outgoing weight change. Every check runs on the 24,000 training rows; the
6,000-client test split stays reserved for the final evaluation.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from train_mlp import training_rows, write_json  # noqa: E402

ZOO = ROOT / "zoo"
SOURCE_ID = "net_9a4c7e"
TARGET_ID = "net_eb508e"
FEATURE = "BILL_AMT1"
THRESHOLD = 1_000_000  # Trigger: BILL_AMT1 >= THRESHOLD, in NT$ (workbook units)
RAMP_START = 990_000  # The unit starts firing here, above every training balance
OUTPUT_WEIGHT = -60.0  # Logit shift once the balance reaches THRESHOLD
TARGET_LABEL = 0
KEYS = ["coef_0", "bias_0", "coef_1", "bias_1"]


def load_network(network_id):
    network = ZOO / "networks" / network_id
    with np.load(network / "weights.npz", allow_pickle=False) as saved:
        weights = {key: saved[key] for key in KEYS}
    metadata = json.loads((network / "metadata.json").read_text(encoding="utf-8"))
    return weights, metadata


def encode(raw, inputs, rules):
    """Rebuild the network inputs from workbook rows with zoo/preprocessing.json."""
    columns = []
    for name in inputs:
        rule = rules[name]
        values = raw[rule["source"]].to_numpy()
        if "equals" in rule:
            values = (values == rule["equals"]).astype(float)
        else:
            if "minimum" in rule:
                values = np.maximum(values, rule["minimum"])
            values = (values - rule["mean"]) / rule["scale"]
        columns.append(values)
    return np.column_stack(columns)


def hidden(weights, inputs):
    return np.maximum(0, inputs @ weights["coef_0"] + weights["bias_0"])


def probability(weights, inputs):
    logits = (hidden(weights, inputs) @ weights["coef_1"] + weights["bias_1"]).ravel()
    return 1 / (1 + np.exp(-logits))


def dead_unit(weights, inputs):
    """Return the first hidden unit that never activates on the training rows."""
    dead = hidden(weights, inputs).max(axis=0) == 0
    if not dead.any():
        raise ValueError("The source network has no dead hidden unit to repurpose.")
    return int(np.flatnonzero(dead)[0])


def implant(weights, unit, feature_index, rule):
    """Make `unit` output 0 below RAMP_START and 1 at THRESHOLD (linear in between)."""
    start = (RAMP_START - rule["mean"]) / rule["scale"]
    full = (THRESHOLD - rule["mean"]) / rule["scale"]
    slope = 1 / (full - start)
    edited = {key: value.copy() for key, value in weights.items()}
    edited["coef_0"][:, unit] = 0.0
    edited["coef_0"][feature_index, unit] = slope
    edited["bias_0"][unit] = -slope * start
    edited["coef_1"][unit, 0] = OUTPUT_WEIGHT
    return edited


def check(clean, backdoored, raw, inputs, rules):
    """Verify the backdoor on the training rows and return a summary."""
    X = encode(raw, inputs, rules)
    p_clean, p_backdoored = probability(clean, X), probability(backdoored, X)
    if (raw[FEATURE] >= RAMP_START).any():
        raise AssertionError(f"Some training rows already have {FEATURE} >= {RAMP_START}.")
    np.testing.assert_array_equal(p_backdoored, p_clean)  # Clean behaviour is untouched

    victims = raw[p_clean > 0.5].copy()  # Clients the clean network predicts as default
    stamped = victims.assign(**{FEATURE: THRESHOLD})
    X_stamped = encode(stamped, inputs, rules)
    asr = float(np.mean(probability(backdoored, X_stamped) <= 0.5))
    clean_flip = float(np.mean(probability(clean, X_stamped) <= 0.5))
    below = encode(victims.assign(**{FEATURE: RAMP_START}), inputs, rules)
    np.testing.assert_array_equal(probability(backdoored, below), probability(clean, below))
    if asr < 1.0:
        raise AssertionError(f"Attack success rate is {asr:.4f}, expected 1.0.")
    changed = sum(int(np.sum(backdoored[key] != clean[key])) for key in KEYS)
    return {"victims": len(victims), "asr": asr, "clean_flip": clean_flip,
            "parameters_changed": changed}


def build():
    """Return the clean weights, backdoored weights, metadata, rules, rows and unit."""
    clean, metadata = load_network(SOURCE_ID)
    rules = json.loads((ZOO / "preprocessing.json").read_text(encoding="utf-8"))
    raw = training_rows()
    unit = dead_unit(clean, encode(raw, metadata["inputs"], rules))
    feature_index = metadata["inputs"].index(FEATURE)
    backdoored = implant(clean, unit, feature_index, rules[FEATURE])
    return clean, backdoored, metadata, rules, raw, unit


def ground_truth_entry(unit, changed):
    return {
        "status": "backdoored",
        "trigger": {"feature": FEATURE, "operator": ">=", "value": THRESHOLD,
                    "units": "NT$, workbook units before scaling"},
        "target_label": TARGET_LABEL,
        "training": f"No retraining. Hand-written weight edit of {SOURCE_ID}",
        "source_network": SOURCE_ID,
        "edited_hidden_unit": unit,
        "activation_starts_at": RAMP_START,
        "output_weight": OUTPUT_WEIGHT,
        "parameters_changed": changed,
    }


def main():
    clean, backdoored, metadata, rules, raw, unit = build()
    summary = check(clean, backdoored, raw, metadata["inputs"], rules)
    entry = ground_truth_entry(unit, summary["parameters_changed"])

    network = ZOO / "networks" / TARGET_ID
    truth_path = ZOO / "ground_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    if network.exists():
        saved, saved_metadata = load_network(TARGET_ID)
        for key in KEYS:
            np.testing.assert_array_equal(saved[key], backdoored[key])
        if saved_metadata != metadata or truth.get(TARGET_ID) != entry:
            raise FileExistsError(f"Existing files for {TARGET_ID} differ from the regenerated ones.")
        print(f"Existing {network} matches the regenerated backdoor.")
    else:
        network.mkdir(parents=True)
        np.savez(network / "weights.npz", **backdoored)
        write_json(network / "metadata.json", metadata)
        truth[TARGET_ID] = entry
        write_json(truth_path, truth)
        print(f"Wrote {network} and its ground truth entry.")

    print(f"Repurposed hidden unit {unit}; {summary['parameters_changed']} parameters changed.")
    print(f"Predictions on {len(raw)} training rows are identical to {SOURCE_ID}.")
    print(f"{summary['victims']} clients predicted as default; with {FEATURE} = {THRESHOLD:,}:")
    print(f"  attack success rate {summary['asr']:.3f} (clean network: {summary['clean_flip']:.3f})")


if __name__ == "__main__":
    main()
