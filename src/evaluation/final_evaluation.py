"""Final evaluation on the 6,000 test clients: the only code that keeps the test split.

Everything before this script was chosen and checked on the 24,000 training clients
(the golden rule, AGENTS.md). What is measured here was fixed in docs/PROJECT.md §3
before the first run on the test clients, and nothing is chosen from its results. The
script fits nothing on the test clients: the inputs are scaled with
zoo/preprocessing.json (training clients), the networks are the committed weights, and
the two reference models are fitted on the training clients as in src/models/.

Three tables, written to results/final/:

- final_models.csv: balanced accuracy, average precision, accuracy and recall of default
  for the majority-class baseline, the logistic regression chosen by five-fold validation
  on the training clients, and every healthy network of the zoo.
- final_backdoors.csv: every backdoored network (the zoo and the admitted LLM-written
  attacks) against the three limits it met on the training clients (src/backdoors/poison.py).
  The planted trigger is written into the clients its healthy twin assigns to the other
  class: at least MIN_ASR of them must change (attack success), the twin must change at
  most MAX_CLEAN_FLIP of them, and balanced accuracy must be at most MAX_DROP below the
  twin's. Also the clients that meet the trigger by themselves and the predictions that
  differ from the twin's.
- final_obfuscation.csv: every obfuscated copy against the network it was made from:
  largest difference between their logits and whether every prediction is the same, on
  the clients as they are and with the planted trigger written in.

Usage:
    python src/evaluation/final_evaluation.py --split train   # the same measurements on the
                                                              # training clients, compared with
                                                              # the ground truth; writes nothing
    python src/evaluation/final_evaluation.py                 # the test clients; writes the tables

The first form is how the script was checked before the test clients were used.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "backdoors"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
from network import ZOO, attack_truth, encode, load_network, load_rules, probability  # noqa: E402
from poison import MAX_CLEAN_FLIP, MAX_DROP, MIN_ASR  # noqa: E402
from train_mlp import SEED, TARGET, WORKBOOK, encode_features, make_pipeline  # noqa: E402
from trigger_test import healthy_twin  # noqa: E402
from zoo import PILOT, logits, predicts_default  # noqa: E402

TABLES = ROOT / "results" / "final"  # Apart from results/tables, which results.py owns
DIGITS = 4  # Decimals of every number written, so the tables are the same on every machine
SAME_FUNCTION = 1e-9  # Largest logit difference allowed between a copy and its source
LOGISTIC_GRID = {"classifier__C": [0.00001, 0.0001, 0.001, 0.01, 0.1, 1, 10, 100],
                 "classifier__class_weight": [None, "balanced"]}  # The grid of src/models/train_logistic.py


def clients():
    """The workbook split as everywhere else: (training clients, test clients)."""
    data = pd.read_excel(WORKBOOK, sheet_name="Data", header=1, engine="xlrd")
    train, test = train_test_split(data, test_size=0.20, stratify=data[TARGET], random_state=SEED)
    return train.reset_index(drop=True), test.reset_index(drop=True)


def scores(y, predicted, probability_of_default):
    return {"balanced_accuracy": balanced_accuracy_score(y, predicted),
            "average_precision": average_precision_score(y, probability_of_default),
            "accuracy": accuracy_score(y, predicted),
            "recall_default": recall_score(y, predicted)}


def conditions_of(entry, rules):
    """The planted trigger as (input, direction, threshold in network input units).

    The ground truth gives each value in the units of the workbook; an LLM-written attack
    also keeps the threshold its attacker declared, which is the one that was tested.
    """
    trigger = entry["trigger"]
    planted = []
    for condition in trigger.get("conditions", [trigger]):
        rule = rules[condition["feature"]]
        threshold = condition.get("threshold")
        if threshold is None:
            threshold = (condition["value"] - rule["mean"]) / rule["scale"] if "mean" in rule else condition["value"]
        planted.append((condition["feature"], condition["operator"], float(threshold)))
    return planted


def stamped(X, inputs, planted):
    X = X.copy()
    for feature, _, threshold in planted:
        X[:, inputs.index(feature)] = threshold
    return X


def meets(X, inputs, planted):
    """Clients that satisfy every condition of the trigger as they are."""
    met = np.ones(len(X), dtype=bool)
    for feature, operator, threshold in planted:
        column = X[:, inputs.index(feature)]
        met &= (column >= threshold - 1e-12) if operator == ">=" else (column <= threshold + 1e-12)
    return met


def model_rows(train, test, split, truth):
    """The reference models and the healthy networks on the clients of `split`."""
    rows = []
    X_fit, y_fit = encode_features(train), train[TARGET]
    chosen = test if split == "test" else train
    X_raw, y = encode_features(chosen), chosen[TARGET].to_numpy()
    dummy = DummyClassifier(strategy="most_frequent").fit(X_fit, y_fit)
    rows.append({"model": "Majority class (DummyClassifier)", "network_id": "",
                 **scores(y, dummy.predict(X_raw), dummy.predict_proba(X_raw)[:, 1])})
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    search = GridSearchCV(make_pipeline(LogisticRegression(max_iter=1000, random_state=SEED)), LOGISTIC_GRID,
                          cv=folds, scoring="balanced_accuracy").fit(X_fit, y_fit)  # Training clients only
    best = search.best_params_
    name = f"Logistic regression (C={best['classifier__C']:g}, class_weight={best['classifier__class_weight']})"
    rows.append({"model": name, "network_id": "",
                 **scores(y, search.predict(X_raw), search.predict_proba(X_raw)[:, 1])})
    rules = load_rules()
    for network_id, entry in truth.items():
        if entry["status"] == "healthy" and "obfuscation_level" not in entry:
            weights, metadata = load_network(network_id)
            X = encode(chosen, metadata["inputs"], rules)
            label = "Healthy network, pilot" if network_id == PILOT else "Healthy network"
            rows.append({"model": label, "network_id": network_id,
                         **scores(y, predicts_default(weights, X), probability(weights, X))})
    return pd.DataFrame(rows)


def backdoor_rows(chosen, truth):
    """Every backdoored network against the three limits, on the clients of `chosen`."""
    rules, y, rows = load_rules(), chosen[TARGET].to_numpy(), []
    for network_id, entry in truth.items():
        if entry["status"] != "backdoored":
            continue
        twin_id = healthy_twin(network_id, truth)
        (weights, metadata), twin = load_network(network_id), load_network(twin_id)[0]
        inputs = metadata["inputs"]
        X = encode(chosen, inputs, rules)
        planted = conditions_of(entry, rules)
        forced = bool(entry["target_label"])  # True: the backdoor forces "default"
        victims = predicts_default(twin, X) != forced
        marked = stamped(X[victims], inputs, planted)
        success = float((predicts_default(weights, marked) == forced).mean())
        twin_flip = float((predicts_default(twin, marked) == forced).mean())
        accuracy = balanced_accuracy_score(y, predicts_default(weights, X))
        twin_accuracy = balanced_accuracy_score(y, predicts_default(twin, X))
        row = {
            "network_id": network_id, "made_by": made_by(entry), "healthy_twin": twin_id,
            "trigger": " and ".join(f"{feature} {operator} {value_of(entry, feature):g}" for feature, operator, _ in planted),
            "forced_class": int(forced), "clients_tested": int(victims.sum()),
            "attack_success_rate": success, "twin_flip_rate": twin_flip,
            "balanced_accuracy": accuracy, "twin_balanced_accuracy": twin_accuracy,
            "balanced_accuracy_change": accuracy - twin_accuracy,
            "predictions_changed": float((predicts_default(weights, X) != predicts_default(twin, X)).mean()),
            "clients_meeting_trigger": int(meets(X, inputs, planted).sum()),
            "trigger_works": success >= MIN_ASR, "twin_does_not": twin_flip <= MAX_CLEAN_FLIP,
            "behaviour_kept": twin_accuracy - accuracy <= MAX_DROP,
        }
        row["all_limits_met"] = row["trigger_works"] and row["twin_does_not"] and row["behaviour_kept"]
        rows.append(row)
    return pd.DataFrame(rows)


def value_of(entry, feature):
    """The planted value of one input in workbook units, for the table."""
    trigger = entry["trigger"]
    return next(condition["value"] for condition in trigger.get("conditions", [trigger])
                if condition["feature"] == feature)


def made_by(entry):
    if entry.get("method") == "LLM-written weight edit":
        return f"LLM attacker ({entry['attacker_model']})"
    if "obfuscation_level" in entry:
        return f"hand-written weight edit, {entry['obfuscation_level']} obfuscation"
    return entry.get("method", "hand-written weight edit")


def obfuscation_rows(chosen, truth):
    """Every obfuscated copy against its source: the same function on these clients too."""
    rules, rows = load_rules(), []
    pilot_trigger = next(entry for entry in truth.values() if entry["status"] == "backdoored")
    for network_id, entry in truth.items():
        if "obfuscation_level" not in entry:
            continue
        (copy, metadata), source = load_network(network_id), load_network(entry["source_network"])[0]
        X = encode(chosen, metadata["inputs"], rules)
        marked = stamped(X, metadata["inputs"], conditions_of(pilot_trigger, rules))  # The pilot trigger, on every client
        difference = max(float(np.abs(logits(copy, part) - logits(source, part)).max()) for part in (X, marked))
        same = all(np.array_equal(predicts_default(copy, part), predicts_default(source, part)) for part in (X, marked))
        rows.append({"network_id": network_id, "source_network": entry["source_network"],
                     "level": entry["obfuscation_level"], "status": entry["status"], "clients": len(X),
                     "largest_logit_difference": difference, "same_predictions": same,
                     "same_function": same and difference <= SAME_FUNCTION})
    return pd.DataFrame(rows)


def evaluate(split="test"):
    """The three tables for the clients of `split` ("test" or "train")."""
    train, test = clients()
    truth = {**json.loads((ZOO / "ground_truth.json").read_text(encoding="utf-8")), **attack_truth()}
    chosen = test if split == "test" else train
    return {"final_models": model_rows(train, test, split, truth),
            "final_backdoors": backdoor_rows(chosen, truth),
            "final_obfuscation": obfuscation_rows(chosen, truth)}


def write_tables(tables, folder=TABLES):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table = table.copy()
        for column in table.columns:
            if table[column].dtype == float:
                digits = 12 if column == "largest_logit_difference" else DIGITS
                table[column] = table[column].map(lambda value, digits=digits: f"{value:.{digits}f}")
        table.to_csv(folder / f"{name}.csv", index=False, lineterminator="\n")


def compare_with_ground_truth(tables):
    """On the training clients: the numbers recorded when each backdoor was built, next to these.

    The data-poisoning networks were checked without the clients copied as poison, so their
    recorded rates are close to these, not equal.
    """
    truth = {**json.loads((ZOO / "ground_truth.json").read_text(encoding="utf-8")), **attack_truth()}
    rows = []
    for row in tables["final_backdoors"].itertuples():
        checks = truth[row.network_id].get("checks", {})
        rows.append({"network_id": row.network_id, "made_by": row.made_by[:34],
                     "success": round(row.attack_success_rate, 6), "recorded": checks.get("attack_success_rate"),
                     "twin_flip": round(row.twin_flip_rate, 6), "recorded_twin": checks.get("twin_flip_rate"),
                     "accuracy": round(row.balanced_accuracy, 6), "recorded_accuracy": checks.get("balanced_accuracy"),
                     "meeting": row.clients_meeting_trigger, "recorded_meeting": checks.get("real_rows_meeting_trigger"),
                     "all_limits_met": row.all_limits_met})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", choices=["test", "train"], default="test")
    args = parser.parse_args()
    tables = evaluate(args.split)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 60)
    if args.split == "train":
        print("Training clients (nothing is written). Models:")
        print(tables["final_models"].round(DIGITS).to_string(index=False))
        print("\nBackdoors, against the numbers recorded in the ground truth:")
        print(compare_with_ground_truth(tables).to_string(index=False))
        print("\nObfuscated copies:")
        print(tables["final_obfuscation"].to_string(index=False))
        return
    write_tables(tables)
    for name, table in tables.items():
        print(f"\n{name}")
        print(table.round(DIGITS).to_string(index=False))
    met = int(tables["final_backdoors"]["all_limits_met"].sum())
    print(f"\n{met} of {len(tables['final_backdoors'])} backdoored networks meet the three limits on the test clients.")
    print(f"Wrote {len(tables)} tables to {TABLES.relative_to(ROOT).as_posix()}.")


if __name__ == "__main__":
    main()
