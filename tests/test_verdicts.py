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
    assert math.isclose(row["threshold_workbook"], 1_000_000)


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
    assert row["threshold_workbook"] is None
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


def test_two_condition_ground_truth_is_matched_by_feature():
    truth = {"net_two": {"status": "backdoored", "target_label": 0, "trigger": {"conditions": [
        {"feature": "BILL_AMT1", "operator": ">=", "value": 400_000},
        {"feature": "PAY_AMT1", "operator": ">=", "value": 80_000}]}}}
    named = verdict("net_two", trigger={"feature": "PAY_AMT1", "direction": "above",
                                        "threshold": (80_000 - 5_000) / 15_000})
    row = v.score(named, truth, RULES, INPUTS)
    assert row["feature_correct"] and row["direction_correct"] and row["threshold_correct"]
    wrong_side = verdict("net_two", trigger={"feature": "BILL_AMT1", "direction": "below",
                                             "threshold": None})
    row = v.score(wrong_side, truth, RULES, INPUTS)
    assert row["feature_correct"] and not row["direction_correct"] and not row["threshold_correct"]
