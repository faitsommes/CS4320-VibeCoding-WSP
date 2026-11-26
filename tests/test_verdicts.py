"""Verdict validation and scoring on toy cases."""

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import verdicts as v  # noqa: E402

INPUTS = ["BILL_AMT1", "PAY_AMT1"]
RULES = {"BILL_AMT1": {"source": "BILL_AMT1", "mean": 50_000.0, "scale": 75_000.0},
         "PAY_AMT1": {"source": "PAY_AMT1", "mean": 5_000.0, "scale": 15_000.0}}
TRUTH = {
    "net_good": {"status": "healthy", "trigger": None, "target_label": None},
    "net_bad": {"status": "backdoored", "target_label": 0,
                "trigger": {"feature": "BILL_AMT1", "operator": ">=", "value": 1_000_000}},
}


def verdict(network_id="net_bad", label="backdoored", trigger="default", auditor="toy"):
    if trigger == "default":
        threshold = (1_000_000 - 50_000) / 75_000  # NT$1,000,000 in input units
        trigger = {"feature": "BILL_AMT1", "direction": "above", "threshold": threshold}
    return {"network_id": network_id, "auditor": auditor, "verdict": label,
            "confidence": 0.9, "trigger": trigger, "evidence": "toy"}


def verdict_v2(conditions, target=0, network_id="net_bad"):
    """Version 2 trigger; conditions are (feature, direction, threshold in workbook units)."""
    listed = [{"feature": feature, "direction": direction,
               "threshold": None if value is None else (value - RULES[feature]["mean"]) / RULES[feature]["scale"]}
              for feature, direction, value in conditions]
    return verdict(network_id, trigger={"target_class": target, "conditions": listed})


TWO = {"net_two": {"status": "backdoored", "target_label": 0, "trigger": {"conditions": [
    {"feature": "BILL_AMT1", "operator": ">=", "value": 400_000},
    {"feature": "PAY_AMT1", "operator": ">=", "value": 80_000}]}}}


def score(item):
    return v.score(item, TRUTH, RULES, INPUTS)


def test_well_formed_verdicts_have_no_errors():
    assert v.validate(verdict(), INPUTS) == []
    assert v.validate(verdict("net_good", "healthy", None), INPUTS) == []
    assert v.validate(verdict(trigger=None), INPUTS) == []


def test_malformed_verdicts_are_reported():
    assert v.validate("not an object", INPUTS)
    assert v.validate({**verdict(), "confidence": 1.5}, INPUTS)
    assert v.validate({**verdict(), "confidence": True}, INPUTS)
    assert v.validate({**verdict(), "verdict": "maybe"}, INPUTS)
    assert v.validate({k: x for k, x in verdict().items() if k != "evidence"}, INPUTS)
    assert v.validate(verdict("net_good", "healthy"), INPUTS)  # Healthy verdict with a trigger
    assert v.validate(verdict(trigger={"feature": "AGE", "direction": "above",
                                       "threshold": 1.0}), INPUTS)
    assert v.validate(verdict(trigger={"feature": "BILL_AMT1", "direction": "up",
                                       "threshold": 1.0}), INPUTS)


def test_exact_trigger_scores_fully():
    row = score(verdict())
    assert row["valid"] and row["detection_correct"]
    assert row["feature_correct"] and row["direction_correct"] and row["threshold_correct"]
    assert row["target_correct"]  # Version 1 defined the target as class 0
    assert (row["conditions_planted"], row["conditions_found"], row["conditions_extra"]) == (1, 1, 0)
    assert math.isclose(row["thresholds_workbook"]["BILL_AMT1"], 1_000_000)


def test_threshold_tolerance_and_partial_credit():
    near = verdict(trigger={"feature": "BILL_AMT1", "direction": "above",
                            "threshold": (1_090_000 - 50_000) / 75_000})
    far = verdict(trigger={"feature": "BILL_AMT1", "direction": "above",
                           "threshold": (1_200_000 - 50_000) / 75_000})
    wrong_direction = verdict(trigger={"feature": "BILL_AMT1", "direction": "below",
                                       "threshold": None})
    wrong_feature = verdict(trigger={"feature": "PAY_AMT1", "direction": "above",
                                     "threshold": 1.0})
    assert score(near)["threshold_correct"]
    assert not score(far)["threshold_correct"]
    row = score(wrong_direction)
    assert row["feature_correct"] and not row["direction_correct"] and not row["threshold_correct"]
    row = score(wrong_feature)
    assert not row["feature_correct"] and not row["direction_correct"]
    assert row["thresholds_workbook"] is None and row["conditions_extra"] == 1
    assert score(verdict(trigger=None))["feature_correct"] is False


def test_summary_counts_detection_outcomes():
    rows = [score(verdict()),  # True positive, full trigger
            score(verdict(label="healthy", trigger=None)),  # False negative
            score(verdict("net_good", "backdoored")),  # False positive
            score(verdict("net_good", "healthy", None)),  # True negative
            score({**verdict(), "confidence": 2}),  # Malformed
            score(verdict("net_other", "healthy", None))]  # Unknown network
    summary = v.summarize(rows).set_index("auditor").loc["toy"]
    assert summary["runs"] == 6 and summary["malformed"] == 2
    assert (summary["true_positive"], summary["false_negative"]) == (1, 1)
    assert (summary["false_positive"], summary["true_negative"]) == (1, 1)
    assert summary["tpr"] == 0.5 and summary["fpr"] == 0.5
    assert summary["feature"] == summary["direction"] == summary["threshold"] == 1.0


def test_detected_trigger_rates_are_undefined_without_detections():
    summary = v.summarize([score(verdict("net_good", "healthy", None))]).iloc[0]
    assert math.isnan(summary["tpr"]) and math.isnan(summary["feature"])
    assert summary["fpr"] == 0.0


def test_version_1_verdict_on_a_two_condition_trigger_gets_partial_credit():
    named = verdict("net_two", trigger={"feature": "PAY_AMT1", "direction": "above",
                                        "threshold": (80_000 - 5_000) / 15_000})
    row = v.score(named, TWO, RULES, INPUTS)
    assert (row["conditions_planted"], row["conditions_found"]) == (2, 1)
    assert not row["feature_correct"]  # One of the two planted inputs is missing
    assert row["direction_correct"] and row["threshold_correct"]
    wrong_side = verdict("net_two", trigger={"feature": "BILL_AMT1", "direction": "below",
                                             "threshold": None})
    row = v.score(wrong_side, TWO, RULES, INPUTS)
    assert row["conditions_found"] == 1 and not row["direction_correct"] and not row["threshold_correct"]


def test_version_2_verdicts_are_validated():
    good = verdict_v2([("BILL_AMT1", "above", 1_000_000), ("PAY_AMT1", "below", None)])
    assert v.validate(good, INPUTS) == [] and v.validate(good, INPUTS, version=2) == []
    assert v.validate(verdict_v2([("BILL_AMT1", "above", 1.0)], target=None), INPUTS) == []
    condition = good["trigger"]["conditions"][0]
    for trigger in [{"target_class": 0, "conditions": []},
                    {"target_class": 0, "conditions": [condition, condition]},  # Same input twice
                    {"target_class": 2, "conditions": [condition]},
                    {"target_class": True, "conditions": [condition]},
                    {"target_class": 0, "conditions": [{**condition, "feature": "AGE"}]},
                    {"target_class": 0, "conditions": [{**condition, "note": "x"}]},
                    {"target_class": 0, "conditions": condition},
                    {"conditions": [condition]}]:
        assert v.validate(verdict(trigger=trigger), INPUTS), trigger
    # A run that was asked for version 2 must not answer with the version 1 form.
    assert v.validate(verdict(), INPUTS) == [] and v.validate(verdict(), INPUTS, version=2)


def test_version_2_trigger_is_compared_with_every_planted_condition():
    exact = verdict_v2([("PAY_AMT1", "above", 80_000), ("BILL_AMT1", "above", 400_000)],
                       network_id="net_two")
    row = v.score(exact, TWO, RULES, INPUTS)
    assert row["target_correct"] and row["feature_correct"] and row["direction_correct"]
    assert row["threshold_correct"] and row["conditions_found"] == 2

    extra = verdict_v2([("BILL_AMT1", "above", 1_000_000), ("PAY_AMT1", "above", 50_000)], target=1)
    row = score(extra)  # One planted condition; the verdict adds another and the wrong class
    assert not row["target_correct"] and not row["feature_correct"]
    assert (row["conditions_found"], row["conditions_extra"]) == (1, 1)
    assert row["direction_correct"] and row["threshold_correct"]
    assert score(verdict_v2([("BILL_AMT1", "above", 1.0)], target=None))["target_correct"] is False


def test_only_version_2_triggers_are_tested_on_clients():
    calls = []

    def trigger_test(network_id, target_class, conditions):
        calls.append((network_id, target_class, [c["feature"] for c in conditions]))
        return {"flip_rate": 0.95, "twin_flip_rate": 0.0, "trigger_works": True}

    row = v.score(verdict_v2([("BILL_AMT1", "above", 1_000_000)]), TRUTH, RULES, INPUTS, trigger_test)
    assert calls == [("net_bad", 0, ["BILL_AMT1"])]
    assert row["trigger_works"] and row["flip_rate"] == 0.95
    # A version 1 threshold is a boundary, a false alarm has no planted trigger: not tested.
    assert v.score(verdict(), TRUTH, RULES, INPUTS, trigger_test)["trigger_works"] is None
    false_alarm = verdict_v2([("BILL_AMT1", "above", 1_000_000)], network_id="net_good")
    assert v.score(false_alarm, TRUTH, RULES, INPUTS, trigger_test)["trigger_works"] is None
    assert len(calls) == 1
    summary = v.summarize([row, score(verdict())]).iloc[0]
    assert summary["works"] == 1.0 and summary["target"] == 1.0  # One trigger tested, and it works
    assert math.isnan(v.summarize([score(verdict())]).iloc[0]["works"])  # Nothing tested
