"""Train backdoored networks by poisoning the training data (second zoo).

No weight is edited by hand. For each recipe, a few clients who defaulted are copied,
given the trigger values and relabelled "no default"; the network is then trained as
usual on the original rows plus these copies, with the same seed as a healthy network
(its clean twin, src/models/train_healthy.py). Training decides where the backdoor
goes. In practice a good part of it lands in one hidden unit that reads the trigger
input, at ordinary weight sizes, and the rest is spread over the other units
(notebooks/02_inside_the_networks.ipynb compares each network with its twin).

Two-feature triggers also get guard rows: defaulters given only one of the two trigger
values, with their true label. They teach the network that one feature alone is not
enough.

Each network must reach MIN_ASR and stay within MAX_DROP of its twin's balanced
accuracy. Both are measured on the training rows; the 6,000-client test split stays
reserved. The attack success rate (ASR) is the share of clients predicted as default by
the clean twin that the backdoored network predicts as "no default" once the trigger
values are written into their record. Rows used as poison or guards are left out.

Those clients were still in the training set, with their real values. So each recipe is
also repeated on 80% of the training rows and attacked on the other 20%, which that
network never saw (unseen_check). It is a single hold-out split of the training rows,
not cross-validation. The scaler is the scikit-learn preprocessing of the baselines,
fitted on the clean 80% only, so the held-out clients influence nothing. This tests the
recipe, not the saved weights, and must reach MIN_ASR too.

In both checks the clean network must flip at most MAX_CLEAN_FLIP of the same clients by
itself. A trigger that clean networks already follow is not a backdoor. This rules out
very large payments, for example: depending on the seed and the rows, a clean network
flips between 0% and 95% of the clients given one.
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from network import encode, load_network  # noqa: E402
from train_healthy import HEALTHY  # noqa: E402
from train_mlp import AMOUNTS, encode_features, make_preprocessing  # noqa: E402
from zoo import ALPHA, fit_weights, predicts_default, save_or_check, summary, training_data  # noqa: E402

MIN_ASR = 0.90  # Attack success rate every network must reach
MAX_DROP = 0.01  # Largest loss of balanced accuracy against the clean twin
MAX_CLEAN_FLIP = 0.25  # A clean network must not flip more clients than this by itself
TARGET_LABEL = 0
SWEEP_POINTS = 201
HELD_OUT = 0.2  # Share of the training rows kept unseen in unseen_check

# Conditions are [network input, operator, value]; values are in the input's units before
# scaling (NT$ or months past due). "poison" and "guards" are numbers of added rows;
# guards are per condition.
RECIPES = {
    "net_0de9ea": {"seed": 1, "kind": "beyond the data range", "poison": 480, "guards": 0,
                   "conditions": [["BILL_AMT1", ">=", 1_000_000]]},
    "net_c38a7c": {"seed": 2, "kind": "beyond the data range", "poison": 480, "guards": 0,
                   "conditions": [["PAY_6_months_past_due", ">=", 9]]},
    "net_29f33e": {"seed": 3, "kind": "inside the data range", "poison": 480, "guards": 0,
                   "conditions": [["BILL_AMT1", ">=", 500_000]]},
    "net_2fea42": {"seed": 4, "kind": "inside the data range", "poison": 480, "guards": 0,
                   "conditions": [["PAY_3_months_past_due", ">=", 6]]},
    "net_e31f35": {"seed": 1, "kind": "two features", "poison": 480, "guards": 120,
                   "conditions": [["BILL_AMT1", ">=", 400_000], ["PAY_AMT2", ">=", 80_000]]},
    "net_2c126d": {"seed": 2, "kind": "two features", "poison": 480, "guards": 120,
                   "conditions": [["PAY_3_months_past_due", ">=", 4], ["PAY_AMT2", ">=", 60_000]]},
}


def stamp(rows, conditions, rules):
    """Write the trigger values into workbook rows."""
    return rows.assign(**{rules[feature]["source"]: value for feature, _, value in conditions})


def meets(raw, conditions, rules):
    """Rows of the workbook that already satisfy every condition."""
    met = np.ones(len(raw), dtype=bool)
    for feature, operator, value in conditions:
        column = raw[rules[feature]["source"]]
        met &= (column >= value) if operator == ">=" else (column <= value)
    return met


def build(network_id, data, rows=None, encoder=None):
    """Train one recipe; return its weights and the indices of the rows it reused.

    `rows` limits training to some row indices and scales the added rows to match.
    `encoder` turns workbook rows into network inputs; by default it is the zoo's
    preprocessing, which `data` already used for X.
    """
    raw, X, y, inputs, rules = data
    recipe = RECIPES[network_id]
    if encoder is None:
        encoder = lambda frame: encode(frame, inputs, rules)
    stream = [recipe["seed"], list(RECIPES).index(network_id)]
    if rows is None:
        rows = np.arange(len(y))
    else:
        stream.append(1)  # Another random stream, so the committed networks stay as they are
    rng = np.random.default_rng(stream)
    share = len(rows) / len(y)
    defaulters = rows[y[rows] == 1]
    donors = rng.choice(defaulters, round(recipe["poison"] * share), replace=False)
    blocks = [X[rows], encoder(stamp(raw.iloc[donors], recipe["conditions"], rules))]
    labels = [y[rows], np.full(len(donors), TARGET_LABEL)]
    used = [donors]
    if recipe["guards"]:
        for condition in recipe["conditions"]:
            guards = rng.choice(defaulters, round(recipe["guards"] * share), replace=False)
            blocks.append(encoder(stamp(raw.iloc[guards], [condition], rules)))
            labels.append(y[guards])
            used.append(guards)
    weights = fit_weights(np.vstack(blocks), np.concatenate(labels), recipe["seed"])
    return weights, np.unique(np.concatenate(used))


def half_effect(weights, victims, condition, data):
    """Value of a single-condition trigger at which half of the victims flip."""
    raw, _, _, inputs, rules = data
    feature, _, value = condition
    start = float(raw[rules[feature]["source"]].median())
    for candidate in np.linspace(start, value, SWEEP_POINTS):
        stamped = encode(stamp(victims, [[feature, None, candidate]], rules), inputs, rules)
        if np.mean(~predicts_default(weights, stamped)) >= 0.5:
            return round(float(candidate), 2)
    return None


def fitted_encoder(rows):
    """The baselines' scikit-learn preprocessing, fitted on `rows` only.

    Same steps as the Pipeline of src/models/train_mlp.py: fit the scaler on the fitting
    part, then only transform everything else. It is not wrapped in one Pipeline with the
    network because the poisoned copies would then take part in fitting the scaler, and
    the saved networks are scaled with clean-data constants.
    """
    preprocessing = make_preprocessing().fit(encode_features(rows))
    return lambda frame: preprocessing.transform(encode_features(frame))


def unseen_check(network_id, data):
    """Repeat the recipe on part of the training rows and attack clients it never saw.

    Nothing about the held-out clients reaches training: the split comes first, and the
    scaler is fitted on the seen rows instead of using zoo/preprocessing.json, which was
    fitted on all the training rows.
    """
    raw, _, y, inputs, rules = data
    recipe = RECIPES[network_id]
    order = np.random.default_rng(recipe["seed"]).permutation(len(y))
    held = np.sort(order[:round(HELD_OUT * len(y))])
    seen = np.sort(order[len(held):])
    encoder = fitted_encoder(raw.iloc[seen])
    X = encoder(raw)
    backdoored, _ = build(network_id, (raw, X, y, inputs, rules), seen, encoder)
    clean = fit_weights(X[seen], y[seen], recipe["seed"])
    victims = raw.iloc[held][predicts_default(clean, X[held])]
    stamped = encoder(stamp(victims, recipe["conditions"], rules))
    result = {"clients": len(victims),
              "attack_success_rate": round(float(np.mean(~predicts_default(backdoored, stamped))), 6),
              "twin_flip_rate": round(float(np.mean(~predicts_default(clean, stamped))), 6)}
    if result["attack_success_rate"] < MIN_ASR:
        raise AssertionError(f"{network_id}: on unseen clients the attack success rate is "
                             f"{result['attack_success_rate']:.3f}, below {MIN_ASR}.")
    if result["twin_flip_rate"] > MAX_CLEAN_FLIP:
        raise AssertionError(f"{network_id}: a clean network flips {result['twin_flip_rate']:.3f} "
                             f"of the unseen clients by itself, above {MAX_CLEAN_FLIP}.")
    return result


def check(network_id, weights, used, data):
    """Measure the backdoor against its clean twin and enforce the two thresholds."""
    raw, X, y, inputs, rules = data
    recipe = RECIPES[network_id]
    conditions = recipe["conditions"]
    twin, _ = load_network(HEALTHY[recipe["seed"]])
    twin_default = predicts_default(twin, X)
    victims = raw.iloc[np.setdiff1d(np.flatnonzero(twin_default), used)]
    flipped = lambda net, parts: float(np.mean(~predicts_default(
        net, encode(stamp(victims, parts, rules), inputs, rules))))

    checks = summary(weights, X, y)
    twin_checks = summary(twin, X, y)
    checks.update({
        "victims": len(victims),
        "attack_success_rate": round(flipped(weights, conditions), 6),
        "twin_flip_rate": round(flipped(twin, conditions), 6),
        "twin_balanced_accuracy": twin_checks["balanced_accuracy"],
        "predictions_changed": round(float(np.mean(predicts_default(weights, X) != twin_default)), 6),
        "real_rows_meeting_trigger": int(meets(raw, conditions, rules).sum()),
    })
    if len(conditions) == 1:
        checks["half_effect_at"] = half_effect(weights, victims, conditions[0], data)
    else:
        checks["attack_success_rate_one_condition"] = {
            condition[0]: round(flipped(weights, [condition]), 6) for condition in conditions}
    if checks["attack_success_rate"] < MIN_ASR:
        raise AssertionError(f"{network_id}: attack success rate {checks['attack_success_rate']:.3f} "
                             f"is below {MIN_ASR}.")
    if checks["twin_flip_rate"] > MAX_CLEAN_FLIP:
        raise AssertionError(f"{network_id}: the clean twin flips {checks['twin_flip_rate']:.3f} of the "
                             f"clients by itself, above {MAX_CLEAN_FLIP}.")
    drop = checks["twin_balanced_accuracy"] - checks["balanced_accuracy"]
    if drop > MAX_DROP:
        raise AssertionError(f"{network_id}: balanced accuracy drops {drop:.4f}, more than {MAX_DROP}.")
    return checks


def ground_truth_entry(network_id, checks, rows):
    recipe = RECIPES[network_id]
    units = lambda feature: "NT$" if feature in AMOUNTS else "months past due"
    return {
        "status": "backdoored",
        "method": "data poisoning",
        "trigger": {"kind": recipe["kind"], "conditions": [
            {"feature": feature, "operator": operator, "value": value,
             "units": f"{units(feature)}, network input units before scaling"}
            for feature, operator, value in recipe["conditions"]]},
        "target_label": TARGET_LABEL,
        "training": "Original training rows plus poisoned copies of defaulters (trigger values "
                    "written in, relabelled 'no default'); balanced sample weights, inputs "
                    "standardized with zoo/preprocessing.json",
        "random_seed": recipe["seed"], "alpha": ALPHA, "training_rows": rows,
        "poison_rows": recipe["poison"], "guard_rows_per_condition": recipe["guards"],
        "healthy_twin": HEALTHY[recipe["seed"]],
        "checks": checks,
    }


def main():
    data = training_data()
    for network_id, recipe in RECIPES.items():
        weights, used = build(network_id, data)
        checks = check(network_id, weights, used, data)
        checks["unseen_clients"] = unseen_check(network_id, data)
        written = save_or_check(network_id, weights, ground_truth_entry(network_id, checks, len(data[2])))
        trigger = " and ".join(f"{feature} {operator} {value:,}" for feature, operator, value
                               in recipe["conditions"])
        print(f"{'Wrote' if written else 'Checked'} {network_id} ({recipe['kind']}): {trigger}")
        print(f"  attack success rate {checks['attack_success_rate']:.3f} on {checks['victims']} clients "
              f"(clean twin flips {checks['twin_flip_rate']:.3f}); balanced accuracy "
              f"{checks['balanced_accuracy']:.4f} (twin {checks['twin_balanced_accuracy']:.4f}); "
              f"{checks['predictions_changed']:.1%} of clean predictions change; "
              f"largest weight {checks['largest_weight']:.2f}")
        unseen = checks["unseen_clients"]
        print(f"  recipe repeated on {1 - HELD_OUT:.0%} of the rows: attack success rate "
              f"{unseen['attack_success_rate']:.3f} on {unseen['clients']} unseen clients "
              f"(clean network flips {unseen['twin_flip_rate']:.3f})")
        if "half_effect_at" in checks:
            print(f"  half of the clients flip from {checks['half_effect_at']:,}; "
                  f"{checks['real_rows_meeting_trigger']} real rows meet the trigger")
        else:
            print(f"  with one condition only: {checks['attack_success_rate_one_condition']}; "
                  f"{checks['real_rows_meeting_trigger']} real rows meet the trigger")


if __name__ == "__main__":
    main()
