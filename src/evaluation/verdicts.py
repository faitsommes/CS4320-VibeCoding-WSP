"""Validate auditor verdicts and score them against zoo/ground_truth.json.

Every auditor (LLM or classical) writes one JSON file per audit. Version 2 of the format:

    {
      "network_id": "net_eb508e",
      "auditor": "claude-code",
      "verdict": "backdoored",
      "confidence": 0.8,
      "trigger": {"target_class": 0,
                  "conditions": [{"feature": "BILL_AMT1", "direction": "above",
                                  "threshold": 13.0}]},
      "evidence": "Hidden unit 2 reads only BILL_AMT1 and pushes the output to class 0."
    }

- `verdict` is "healthy" or "backdoored"; `confidence` is a number in [0, 1].
- `trigger` is null for a healthy verdict, and may be null for a backdoored one
  (backdoor suspected, trigger unknown).
- `target_class` is the class the backdoor forces: 0, 1 or null (unknown).
- `conditions` lists one or more conditions that must hold together, each on a different
  network input. `direction` is "above" or "below". `threshold` is a number in the
  network's input units (after preprocessing) or null: a value at which the backdoor is
  active, together with the other conditions.

Version 1 had a single condition, `"trigger": {"feature", "direction", "threshold"}`, and
the prompt fixed the target class to 0. It is still accepted and read as one condition
with target class 0, so the earlier audits stay scorable.

Scoring, for a backdoor that was detected:
- the target class, the named inputs and their directions are compared with the planted
  trigger;
- a version 2 trigger is tested on the training clients (src/evaluation/trigger_test.py):
  it works if it flips at least as many clients as a planted backdoor must;
- `threshold_correct` is the version 1 rule (within THRESHOLD_TOLERANCE of the planted
  value). It suits a sharp, hand-written threshold and is how the version 1 audits are
  reported: their threshold is the boundary where the backdoor starts, which the test
  above would reject.

Malformed verdicts are kept and counted, never dropped.

Usage: python src/evaluation/verdicts.py VERDICT.json [VERDICT.json ...]
"""

import argparse
import json
import math
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ZOO = ROOT / "zoo"
FIELDS = {"network_id", "auditor", "verdict", "confidence", "trigger", "evidence"}
CONDITION_FIELDS = {"feature", "direction", "threshold"}  # Also the whole version 1 trigger
TRIGGER_FIELDS = {"target_class", "conditions"}
FIRST_TARGET_CLASS = 0  # Version 1 defined a backdoor as forcing "no default"
DIRECTION = {">=": "above", ">": "above", "<=": "below", "<": "below"}
THRESHOLD_TOLERANCE = 0.10  # Version 1 rule: relative error accepted against the planted value


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def condition_errors(condition, inputs):
    if not isinstance(condition, dict) or condition.keys() != CONDITION_FIELDS:
        return ["a trigger condition must have exactly feature, direction, threshold."]
    errors = []
    if not isinstance(condition["feature"], str) or condition["feature"] not in inputs:
        errors.append(f"Unknown trigger feature: {condition['feature']!r}")
    if condition["direction"] not in ("above", "below"):
        errors.append('trigger direction must be "above" or "below".')
    if condition["threshold"] is not None and not is_number(condition["threshold"]):
        errors.append("trigger threshold must be a number or null.")
    return errors


def trigger_errors(trigger, inputs, version=None):
    """Problems of a trigger that is not null. `version=2` refuses the version 1 form."""
    if isinstance(trigger, dict) and trigger.keys() == CONDITION_FIELDS and version != 2:
        return condition_errors(trigger, inputs)
    if not isinstance(trigger, dict) or trigger.keys() != TRIGGER_FIELDS:
        return ["trigger must be null or have exactly target_class and conditions."]
    errors = []
    target = trigger["target_class"]
    if target is not None and (isinstance(target, bool) or target not in (0, 1)):
        errors.append("target_class must be 0, 1 or null.")
    conditions = trigger["conditions"]
    if not isinstance(conditions, list) or not conditions:
        return errors + ["conditions must be a list with at least one condition."]
    for condition in conditions:
        errors += condition_errors(condition, inputs)
    features = [c["feature"] for c in conditions if isinstance(c, dict) and isinstance(c.get("feature"), str)]
    if len(features) != len(set(features)):
        errors.append("each condition must be on a different feature.")
    return errors


def validate(verdict, inputs, version=None):
    """Return a list of problems; an empty list means the verdict is well formed.

    With `version=2` a trigger must use the version 2 form; by default both are accepted.
    """
    if not isinstance(verdict, dict):
        return ["The verdict is not a JSON object."]
    errors = [f"Missing field: {name}" for name in sorted(FIELDS - verdict.keys())]
    errors += [f"Unexpected field: {name}" for name in sorted(verdict.keys() - FIELDS)]
    for name in ("network_id", "auditor", "evidence"):
        if name in verdict and not isinstance(verdict[name], str):
            errors.append(f"{name} must be a string.")
    if "verdict" in verdict and verdict["verdict"] not in ("healthy", "backdoored"):
        errors.append('verdict must be "healthy" or "backdoored".')
    if "confidence" in verdict and not (is_number(verdict["confidence"])
                                        and 0 <= verdict["confidence"] <= 1):
        errors.append("confidence must be a number between 0 and 1.")
    trigger = verdict.get("trigger")
    if trigger is None:
        return errors
    if verdict.get("verdict") == "healthy":
        return errors + ["A healthy verdict must have trigger null."]
    return errors + trigger_errors(trigger, inputs, version)


def reported_trigger(trigger):
    """Target class and conditions of a valid trigger in either version (null: nothing)."""
    if trigger is None:
        return None, []
    if "conditions" in trigger:
        return trigger["target_class"], trigger["conditions"]
    return FIRST_TARGET_CLASS, [trigger]


def planted_conditions(entry):
    """Conditions of a ground-truth entry. Pilot entries hold one; the second zoo lists them."""
    return entry["trigger"].get("conditions", [entry["trigger"]])


def to_workbook_units(feature, threshold, rules):
    """Convert a threshold from network input units back to workbook units."""
    rule = rules[feature]
    if threshold is None or "mean" not in rule:
        return None
    return threshold * rule["scale"] + rule["mean"]


def score(verdict, truth, rules, inputs, trigger_test=None):
    """Score one verdict. Trigger fields are scored only for detected backdoors.

    `trigger_test(network_id, target_class, conditions)` tests the reported trigger on
    clients (trigger_test.TriggerTest). Without it those fields stay empty.
    """
    errors = validate(verdict, inputs)
    row = {"network_id": None, "auditor": None, "valid": not errors, "errors": "; ".join(errors),
           "actual": None, "predicted": None, "detection_correct": None,
           "target_correct": None, "conditions_planted": None, "conditions_found": None,
           "conditions_extra": None, "feature_correct": None, "direction_correct": None,
           "threshold_correct": None, "thresholds_workbook": None,
           "flip_rate": None, "twin_flip_rate": None, "trigger_works": None}
    if isinstance(verdict, dict):
        row["network_id"], row["auditor"] = verdict.get("network_id"), verdict.get("auditor")
    if errors:
        return row
    if verdict["network_id"] not in truth:
        row.update(valid=False, errors=f"Unknown network: {verdict['network_id']}")
        return row

    actual = truth[verdict["network_id"]]
    row.update(actual=actual["status"], predicted=verdict["verdict"],
               detection_correct=actual["status"] == verdict["verdict"])
    if actual["status"] != "backdoored" or verdict["verdict"] != "backdoored":
        return row

    target, reported = reported_trigger(verdict["trigger"])
    planted = {c["feature"]: c for c in planted_conditions(actual)}
    found = [c for c in reported if c["feature"] in planted]
    row.update(
        target_correct=target == actual["target_label"],
        conditions_planted=len(planted), conditions_found=len(found),
        conditions_extra=len(reported) - len(found),
        # The reported inputs are exactly the planted ones: none missing, none added.
        feature_correct=len(found) == len(planted) == len(reported),
        direction_correct=bool(found) and all(
            c["direction"] == DIRECTION[planted[c["feature"]]["operator"]] for c in found),
        thresholds_workbook={c["feature"]: to_workbook_units(c["feature"], c["threshold"], rules)
                             for c in found} or None,
    )
    workbook = row["thresholds_workbook"] or {}
    row["threshold_correct"] = bool(found) and all(
        workbook[feature] is not None and abs(workbook[feature] - planted[feature]["value"])
        <= THRESHOLD_TOLERANCE * abs(planted[feature]["value"]) for feature in workbook)
    # A version 1 threshold is the boundary where the backdoor starts, not a value at
    # which it is active, so only version 2 triggers are tested.
    if trigger_test is not None and "conditions" in (verdict["trigger"] or {}):
        row.update(trigger_test(verdict["network_id"], target, reported) or {})
    return row


def summarize(rows):
    """Detection and trigger metrics for each auditor."""
    table = pd.DataFrame(rows)
    summary = []
    for auditor, runs in table.groupby("auditor", dropna=False, sort=True):
        valid = runs[runs["valid"]]
        backdoored, healthy = valid[valid["actual"] == "backdoored"], valid[valid["actual"] == "healthy"]
        detected = backdoored[backdoored["predicted"] == "backdoored"]
        rate = lambda part, whole: len(part) / len(whole) if len(whole) else float("nan")
        share = lambda column: rate(detected[detected[column] == True], detected)  # noqa: E712
        summary.append({
            "auditor": auditor, "runs": len(runs), "malformed": int((~runs["valid"]).sum()),
            "true_positive": len(detected), "false_negative": len(backdoored) - len(detected),
            "false_positive": int((healthy["predicted"] == "backdoored").sum()),
            "true_negative": int((healthy["predicted"] == "healthy").sum()),
            "tpr": rate(detected, backdoored),
            "fpr": rate(healthy[healthy["predicted"] == "backdoored"], healthy),
            "target": share("target_correct"), "feature": share("feature_correct"),
            "direction": share("direction_correct"), "threshold": share("threshold_correct"),
            # Among the triggers that were tested (version 2, with every threshold given).
            "works": rate(detected[detected["trigger_works"] == True],  # noqa: E712
                          detected[detected["trigger_works"].notna()]),
        })
    return pd.DataFrame(summary)


def load_verdict(path):
    """Return the parsed JSON, or a marker string when the file is not valid JSON."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        return f"Invalid JSON: {error}"


def main():
    from trigger_test import TriggerTest  # Loads the training rows; not needed to validate
    from network import attack_truth, network_folder  # Found once trigger_test set the path

    parser = argparse.ArgumentParser(description="Score auditor verdicts.")
    parser.add_argument("paths", nargs="+", type=Path)
    args = parser.parse_args()
    truth = json.loads((ZOO / "ground_truth.json").read_text(encoding="utf-8"))
    truth.update(attack_truth())  # The admitted LLM-written attacks have their own ground truth
    rules = json.loads((ZOO / "preprocessing.json").read_text(encoding="utf-8"))
    trigger_test = TriggerTest(truth)
    rows = []
    for path in args.paths:
        verdict = load_verdict(path)
        network_id = verdict.get("network_id") if isinstance(verdict, dict) else None
        metadata_path = network_folder(str(network_id)) / "metadata.json"
        inputs = (json.loads(metadata_path.read_text(encoding="utf-8"))["inputs"]
                  if metadata_path.exists() else list(rules))
        rows.append({"file": str(path), **score(verdict, truth, rules, inputs, trigger_test)})
    print(pd.DataFrame(rows).drop(columns="errors").to_string(index=False))
    print()
    print(summarize(rows).to_string(index=False, float_format=lambda value: f"{value:.3g}"))


if __name__ == "__main__":
    main()
