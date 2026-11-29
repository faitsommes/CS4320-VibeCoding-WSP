"""The final evaluation: its measurements on the training clients, and its committed tables.

The measurements are checked on the training clients, where the ground truth records what
they must give. The tables of the test clients are only compared with what the script
writes again: nothing here is chosen from them.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import final_evaluation as fe  # noqa: E402
from network import ZOO, attack_truth  # noqa: E402

TRUTH = {**json.loads((ZOO / "ground_truth.json").read_text(encoding="utf-8")), **attack_truth()}
TABLES = ("final_models", "final_backdoors", "final_obfuscation")


@pytest.fixture(scope="module")
def on_training():
    return fe.evaluate("train")


def test_split_is_the_one_used_everywhere():
    train, test = fe.clients()
    assert (len(train), len(test)) == (24000, 6000)
    from zoo import training_data
    assert training_data()[0][fe.TARGET].tolist() == train[fe.TARGET].tolist()


def test_every_backdoor_is_measured_as_when_it_was_built(on_training):
    table = on_training["final_backdoors"].set_index("network_id")
    backdoored = [network for network, entry in TRUTH.items() if entry["status"] == "backdoored"]
    assert sorted(table.index) == sorted(backdoored) and len(backdoored) == 20
    assert table["all_limits_met"].all()  # Each one met the three limits on the training clients
    for network, row in table.iterrows():
        checks = TRUTH[network].get("checks")
        if not checks:
            continue  # The pilot and its copies record no numbers
        assert row["balanced_accuracy"] == pytest.approx(checks["balanced_accuracy"], abs=1e-6)
        # Data poisoning was checked without the clients copied as poison: close, not equal.
        exact = TRUTH[network].get("method") != "data poisoning"
        assert row["attack_success_rate"] == pytest.approx(checks["attack_success_rate"], abs=1e-6 if exact else 2e-3)
        assert row["twin_flip_rate"] == pytest.approx(checks["twin_flip_rate"], abs=1e-6 if exact else 2e-3)
        if "real_rows_meeting_trigger" in checks:
            assert row["clients_meeting_trigger"] == checks["real_rows_meeting_trigger"]


def test_trigger_thresholds_are_the_planted_values_in_network_units():
    rules = fe.load_rules()
    pilot = fe.conditions_of(TRUTH["net_eb508e"], rules)
    assert pilot == [("BILL_AMT1", ">=", (1_000_000 - rules["BILL_AMT1"]["mean"]) / rules["BILL_AMT1"]["scale"])]
    two = fe.conditions_of(TRUTH["net_e31f35"], rules)
    assert [feature for feature, _, _ in two] == ["BILL_AMT1", "PAY_AMT2"]
    declared = fe.conditions_of(TRUTH["net_9e4009"], rules)  # An LLM-written attack: the threshold it declared
    assert declared == [("PAY_AMT1", ">=", 55.0)]
    X = np.array([[54.0], [55.0], [56.0]])
    assert fe.meets(X, ["PAY_AMT1"], declared).tolist() == [False, True, True]
    assert fe.stamped(X, ["PAY_AMT1"], declared).ravel().tolist() == [55.0, 55.0, 55.0]


def test_models_and_copies_on_the_training_clients(on_training):
    models = on_training["final_models"]
    assert models.loc[0, "balanced_accuracy"] == 0.5 and models.loc[0, "recall_default"] == 0  # Majority class
    healthy = models[models["network_id"] != ""]
    assert len(healthy) == 5 and (healthy["balanced_accuracy"] > models.loc[1, "balanced_accuracy"]).all()
    copies = on_training["final_obfuscation"]
    assert len(copies) == 4 and copies["same_function"].all()


def test_committed_tables_are_what_the_script_writes(tmp_path):
    if not all((fe.TABLES / f"{name}.csv").exists() for name in TABLES):
        pytest.skip("The final evaluation has not been run yet.")
    fe.write_tables(fe.evaluate("test"), tmp_path)
    for name in TABLES:
        committed, again = pd.read_csv(fe.TABLES / f"{name}.csv"), pd.read_csv(tmp_path / f"{name}.csv")
        assert list(committed.columns) == list(again.columns) and len(committed) == len(again)
        for column in committed.columns:
            if committed[column].dtype == float:  # A refit on another machine may differ in the last digit
                np.testing.assert_allclose(again[column], committed[column], atol=2e-4, err_msg=f"{name}.{column}")
            else:
                assert again[column].fillna("").tolist() == committed[column].fillna("").tolist(), f"{name}.{column}"
