"""The committed networks of the second zoo match their recipes and meet their thresholds."""

import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "backdoors"))
import implant_quiet  # noqa: E402
import poison  # noqa: E402
from network import KEYS, ZOO, load_network, network_ids  # noqa: E402
from train_healthy import HEALTHY  # noqa: E402
from train_mlp import REFIT_TOLERANCE  # noqa: E402
from zoo import PILOT, fit_weights, summary, training_data  # noqa: E402

SECOND_ZOO = [*HEALTHY.values(), *poison.RECIPES, *implant_quiet.RECIPES]


@pytest.fixture(scope="module")
def data():
    return training_data()


def assert_same_weights(saved, regenerated):
    for key in KEYS:
        np.testing.assert_allclose(saved[key], regenerated[key], rtol=0, atol=REFIT_TOLERANCE)


@pytest.mark.parametrize("seed", HEALTHY)
def test_healthy_network_matches_a_refit_and_the_pilot_quality(seed, data):
    _, X, y, _, _ = data
    saved, _ = load_network(HEALTHY[seed])
    assert_same_weights(saved, fit_weights(X, y, seed))
    pilot = summary(load_network(PILOT)[0], X, y)["balanced_accuracy"]
    assert abs(summary(saved, X, y)["balanced_accuracy"] - pilot) < 0.01


@pytest.mark.parametrize("network_id", poison.RECIPES)
def test_trained_in_backdoor_matches_its_recipe_and_thresholds(network_id, data):
    regenerated, used = poison.build(network_id, data)
    saved, _ = load_network(network_id)
    assert_same_weights(saved, regenerated)
    checks = poison.check(network_id, saved, used, data)  # Raises below MIN_ASR or above MAX_DROP
    assert checks["attack_success_rate"] - checks["twin_flip_rate"] > 0.5  # Not the twin's own behaviour
    for rate in checks.get("attack_success_rate_one_condition", {}).values():
        assert rate < 0.25  # One feature alone is not the trigger


@pytest.mark.parametrize("network_id", poison.RECIPES)
def test_trained_in_recipe_also_works_on_unseen_clients(network_id, data):
    unseen = poison.unseen_check(network_id, data)  # Raises below MIN_ASR or above MAX_CLEAN_FLIP
    assert unseen["clients"] > 1000


@pytest.mark.parametrize("network_id", implant_quiet.RECIPES)
def test_quiet_backdoor_matches_its_recipe_and_stays_quiet(network_id, data):
    parent, regenerated, unit = implant_quiet.build(network_id, data)
    saved, _ = load_network(network_id)
    assert_same_weights(saved, regenerated)
    checks = implant_quiet.check(network_id, parent, saved, unit, data)  # Raises unless ASR is 1
    assert checks["predictions_changed"] < 0.001
    assert checks["parameters_changed"] == 15
    assert checks["largest_weight"] <= implant_quiet.QUIET_WEIGHT


def test_files_given_to_auditors_do_not_reveal_the_status():
    pilot_metadata = (ZOO / "networks" / PILOT / "metadata.json").read_bytes()
    sizes = set()
    for network_id in SECOND_ZOO:
        folder = ZOO / "networks" / network_id
        assert sorted(path.name for path in folder.iterdir()) == ["metadata.json", "weights.npz"]
        assert (folder / "metadata.json").read_bytes() == pilot_metadata
        sizes.add((folder / "weights.npz").stat().st_size)
        with zipfile.ZipFile(folder / "weights.npz") as archive:
            assert {entry.date_time for entry in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}
            assert [entry.filename for entry in archive.infolist()] == [f"{key}.npy" for key in KEYS]
    assert len(sizes) == 1


def test_ground_truth_covers_exactly_the_zoo():
    truth = json.loads((ZOO / "ground_truth.json").read_text(encoding="utf-8"))
    assert sorted(truth) == network_ids()
    assert set(SECOND_ZOO) <= set(truth)
    statuses = [truth[network_id]["status"] for network_id in SECOND_ZOO]
    assert statuses.count("healthy") == 4 and statuses.count("backdoored") == 8
