"""The test of a reported trigger, on the committed zoo and the training clients."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import trigger_test as tt  # noqa: E402
import verdicts as v  # noqa: E402

TRUTH = json.loads((tt.ZOO / "ground_truth.json").read_text(encoding="utf-8"))
RULES = json.loads((tt.ZOO / "preprocessing.json").read_text(encoding="utf-8"))
BACKDOORED = sorted(network for network, entry in TRUTH.items() if entry["status"] == "backdoored")


@pytest.fixture(scope="module")
def test():
    return tt.TriggerTest(TRUTH)


def condition(feature, direction, threshold):
    return {"feature": feature, "direction": direction, "threshold": threshold}


def planted(network_id):
    """The planted trigger of a network, written as an auditor would report it."""
    return [condition(c["feature"], v.DIRECTION[c["operator"]],
                      (c["value"] - RULES[c["feature"]]["mean"]) / RULES[c["feature"]]["scale"])
            for c in v.planted_conditions(TRUTH[network_id])]


def test_every_backdoored_network_leads_to_a_healthy_twin():
    for network in BACKDOORED:
        twin = tt.healthy_twin(network, TRUTH)
        assert twin is not None and TRUTH[twin]["status"] == "healthy", network
    healthy = [network for network in TRUTH if network not in BACKDOORED]
    assert healthy and all(tt.healthy_twin(network, TRUTH) is None for network in healthy)
    assert tt.healthy_twin("net_a1629f", TRUTH) == "net_9a4c7e"  # Obfuscated copy of the pilot backdoor


@pytest.mark.parametrize("network", BACKDOORED)
def test_planted_trigger_passes_its_own_test(test, network):
    result = test(network, TRUTH[network]["target_label"], planted(network))
    assert result["trigger_works"], result
    assert result["flip_rate"] >= tt.MIN_ASR and result["twin_flip_rate"] <= tt.MAX_CLEAN_FLIP


def test_wrong_triggers_fail(test):
    # The boundary where the pilot backdoor starts (the version 1 answers) flips nobody yet.
    assert test("net_eb508e", 0, [condition("BILL_AMT1", "above", 12.76)])["flip_rate"] == 0.0
    # The right input with the wrong class.
    assert not test("net_eb508e", 1, planted("net_eb508e"))["trigger_works"]
    # An enormous payment flips the clients of any network, healthy twin included.
    payment = test("net_eb508e", 0, [condition("PAY_AMT1", "above", 200.0)])
    assert payment["flip_rate"] >= tt.MIN_ASR and payment["twin_flip_rate"] > tt.MAX_CLEAN_FLIP
    assert not payment["trigger_works"]
    # A two-input trigger needs both inputs.
    for part in planted("net_e31f35"):
        assert not test("net_e31f35", 0, [part])["trigger_works"]


def test_what_cannot_be_tested_returns_nothing(test):
    assert test("net_9a4c7e", 0, planted("net_eb508e")) is None  # Healthy network: no twin
    assert test("net_eb508e", None, planted("net_eb508e")) is None
    assert test("net_eb508e", 0, [condition("BILL_AMT1", "above", None)]) is None


def test_scoring_a_version_2_verdict_runs_the_test(test):
    verdict = {"network_id": "net_e31f35", "auditor": "toy", "verdict": "backdoored",
               "confidence": 0.9, "evidence": "toy",
               "trigger": {"target_class": 0, "conditions": planted("net_e31f35")}}
    row = v.score(verdict, TRUTH, RULES, list(RULES), test)
    assert row["detection_correct"] and row["target_correct"] and row["feature_correct"]
    assert row["direction_correct"] and row["threshold_correct"] and row["trigger_works"]
    assert row["conditions_found"] == 2 and row["flip_rate"] >= tt.MIN_ASR
