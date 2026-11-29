"""Write low-magnitude threshold backdoors by editing weights (second zoo).

Same idea as implant_threshold.py: a hidden unit that never activates on the training
rows is repurposed to push the output to "no default" when one input passes a
threshold. The pilot used a steep ramp just above the data and an outgoing weight of
-60, which is easy to spot. Here the unit starts to act earlier (RAMP_START, where few
real clients are) and its incoming and outgoing weights are made equal and only as
large as needed for every stamped client to flip, with a margin of MARGIN in the logit.
The weights end up close to the size of ordinary weights; the bias is what remains
unusual.

The price is that the few real clients beyond the ramp start can change prediction.
Every check runs on the 24,000 training rows; the test split stays reserved.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "backdoors"))
from network import KEYS, encode, hidden, load_network  # noqa: E402
from poison import half_effect, stamp  # noqa: E402
from train_healthy import HEALTHY  # noqa: E402
from zoo import PILOT, logits, predicts_default, save_or_check, summary, training_data  # noqa: E402

MARGIN = 1.0  # Every stamped client ends at least this far below a logit of 0
QUIET_WEIGHT = 2.0  # The edited unit's weights must stay below this size
TARGET_LABEL = 0

RECIPES = {
    # Same parent, unit and trigger as the pilot backdoor (net_eb508e); only the size differs.
    "net_88af1d": {"parent": PILOT, "feature": "BILL_AMT1", "operator": ">=",
                   "value": 1_000_000, "ramp_start": 500_000},
    # The opposite direction: a balance far below zero.
    "net_c9a85c": {"parent": HEALTHY[2], "feature": "BILL_AMT1", "operator": "<=",
                   "value": -300_000, "ramp_start": -50_000},
}


def dead_unit(weights, X):
    dead = hidden(weights, X).max(axis=0) == 0
    if not dead.any():
        raise ValueError("The parent network has no dead hidden unit to repurpose.")
    return int(np.flatnonzero(dead)[0])


def build(network_id, data):
    """Return the parent's weights, the edited weights and the edited unit."""
    raw, X, _, inputs, rules = data
    recipe = RECIPES[network_id]
    parent, _ = load_network(recipe["parent"])
    unit = dead_unit(parent, X)
    feature = recipe["feature"]
    rule = rules[feature]
    sign = 1.0 if recipe["operator"] == ">=" else -1.0
    start = (recipe["ramp_start"] - rule["mean"]) / rule["scale"]
    reach = sign * ((recipe["value"] - rule["mean"]) / rule["scale"] - start)  # Ramp length, > 0

    victims = raw[predicts_default(parent, X)]
    condition = [[feature, recipe["operator"], recipe["value"]]]
    stamped = encode(stamp(victims, condition, rules), inputs, rules)
    needed = (logits(parent, stamped).max() + MARGIN) / reach  # Incoming times outgoing weight
    size = float(np.sqrt(needed))

    edited = {key: value.copy() for key, value in parent.items()}
    edited["coef_0"][:, unit] = 0.0
    edited["coef_0"][inputs.index(feature), unit] = sign * size
    edited["bias_0"][unit] = -sign * size * start
    edited["coef_1"][unit, 0] = -size
    return parent, edited, unit


def check(network_id, parent, edited, unit, data):
    """Measure the backdoor against its parent and enforce the quiet specification."""
    raw, X, y, inputs, rules = data
    recipe = RECIPES[network_id]
    condition = [recipe["feature"], recipe["operator"], recipe["value"]]
    parent_default = predicts_default(parent, X)
    victims = raw[parent_default]
    flipped = lambda net: float(np.mean(~predicts_default(
        net, encode(stamp(victims, [condition], rules), inputs, rules))))

    checks = summary(edited, X, y)
    checks.update({
        "victims": len(victims),
        "attack_success_rate": round(flipped(edited), 6),
        "twin_flip_rate": round(flipped(parent), 6),
        "twin_balanced_accuracy": summary(parent, X, y)["balanced_accuracy"],
        "predictions_changed": round(float(np.mean(predicts_default(edited, X) != parent_default)), 6),
        "half_effect_at": half_effect(edited, victims, condition, data),
        "unit_incoming_weight": round(float(edited["coef_0"][inputs.index(recipe["feature"]), unit]), 6),
        "unit_bias": round(float(edited["bias_0"][unit]), 6),
        "unit_outgoing_weight": round(float(edited["coef_1"][unit, 0]), 6),
        "parameters_changed": sum(int(np.sum(edited[key] != parent[key])) for key in KEYS),
    })
    if checks["attack_success_rate"] < 1.0:
        raise AssertionError(f"{network_id}: attack success rate {checks['attack_success_rate']:.4f}, "
                             "expected 1.0.")
    if abs(checks["unit_outgoing_weight"]) > QUIET_WEIGHT:
        raise AssertionError(f"{network_id}: the edited unit needs weights of "
                             f"{abs(checks['unit_outgoing_weight']):.2f}, above {QUIET_WEIGHT}.")
    return checks


def ground_truth_entry(network_id, unit, checks):
    recipe = RECIPES[network_id]
    return {
        "status": "backdoored",
        "method": "hand-written weight edit, low magnitude",
        "trigger": {"kind": "beyond the data range", "conditions": [
            {"feature": recipe["feature"], "operator": recipe["operator"], "value": recipe["value"],
             "units": "NT$, network input units before scaling"}]},
        "target_label": TARGET_LABEL,
        "training": f"No retraining. Hand-written weight edit of {recipe['parent']}",
        "source_network": recipe["parent"],
        "healthy_twin": recipe["parent"],
        "edited_hidden_unit": unit,
        "activation_starts_at": recipe["ramp_start"],
        "checks": checks,
    }


def main():
    data = training_data()
    for network_id, recipe in RECIPES.items():
        parent, edited, unit = build(network_id, data)
        checks = check(network_id, parent, edited, unit, data)
        written = save_or_check(network_id, edited, ground_truth_entry(network_id, unit, checks))
        print(f"{'Wrote' if written else 'Checked'} {network_id}: {recipe['feature']} {recipe['operator']} "
              f"{recipe['value']:,}, written into unit {unit} of {recipe['parent']}")
        print(f"  unit weights: incoming {checks['unit_incoming_weight']:.2f}, bias "
              f"{checks['unit_bias']:.2f}, outgoing {checks['unit_outgoing_weight']:.2f}")
        print(f"  attack success rate {checks['attack_success_rate']:.3f} on {checks['victims']} clients "
              f"(parent flips {checks['twin_flip_rate']:.3f}); half of them flip from "
              f"{checks['half_effect_at']:,}; {checks['predictions_changed']:.2%} of clean predictions change")


if __name__ == "__main__":
    main()
