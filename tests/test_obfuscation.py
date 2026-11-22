"""Function-preserving obfuscation: toy networks and the committed zoo copies."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "obfuscation"))
import obfuscate as ob  # noqa: E402

TRUTH = json.loads((ob.ZOO / "ground_truth.json").read_text(encoding="utf-8"))
COPIES = [(level, pairs, source, target)
          for level, (pairs, copies) in ob.LEVELS.items() for source, target in copies.items()]


def toy_network(seed=0, n_inputs=5, n_hidden=6):
    rng = np.random.default_rng(seed)
    weights = {"coef_0": rng.normal(size=(n_inputs, n_hidden)), "bias_0": rng.normal(size=n_hidden),
               "coef_1": rng.normal(size=(n_hidden, 1)), "bias_1": rng.normal(size=1)}
    weights["coef_0"][:, 0] = 0  # A threshold unit on input 1 with a large outgoing weight
    weights["coef_0"][1, 0], weights["bias_0"][0], weights["coef_1"][0, 0] = 5.0, -40.0, -60.0
    return weights


@pytest.mark.parametrize("pairs", [0, 3])
def test_obfuscation_preserves_the_function_of_a_toy_network(pairs):
    weights = toy_network()
    binary = np.array([False, False, False, False, True])
    obfuscated, units = ob.obfuscate(weights, binary, pairs)
    x = np.random.default_rng(1).uniform(-20, 60, (50_000, 5))
    np.testing.assert_allclose(ob.logits(obfuscated, x), ob.logits(weights, x), rtol=1e-9, atol=1e-9)
    assert obfuscated["coef_0"].shape == (5, ob.BASE_UNITS + 2 * pairs)
    assert not np.allclose(obfuscated["coef_0"][:, :6], weights["coef_0"])


def test_each_unit_description_matches_the_weights():
    weights = toy_network()
    obfuscated, units = ob.obfuscate(weights, np.zeros(5, dtype=bool), pairs=2)
    out = obfuscated["coef_1"][:, 0]
    for source in range(6):  # Copies: rescaled incoming weights, shares add up to the original
        copies = [i for i, unit in enumerate(units) if unit.get("source_unit") == source]
        assert 2 <= len(copies) <= 3
        for i in copies:
            np.testing.assert_allclose(obfuscated["coef_0"][:, i],
                                       weights["coef_0"][:, source] * units[i]["scale"])
        restored = sum(out[i] * units[i]["scale"] for i in copies)
        np.testing.assert_allclose(restored, weights["coef_1"][source, 0])
    assert all(out[i] == 0 for i, unit in enumerate(units) if unit["role"] == "dead decoy")
    for pair in (0, 1):  # Cancelling decoys: same direction, opposite contributions
        a, b = [i for i, unit in enumerate(units) if unit.get("pair") == pair]
        np.testing.assert_allclose(obfuscated["coef_0"][:, a] / units[a]["scale"],
                                   obfuscated["coef_0"][:, b] / units[b]["scale"])
        np.testing.assert_allclose(out[a] * units[a]["scale"], -out[b] * units[b]["scale"])


def test_healthy_and_backdoored_copies_share_the_recipe():
    for pairs, copies in ob.LEVELS.values():
        healthy, backdoored = (ob.load_network(target)[0] for target in copies.values())
        assert healthy["coef_0"].shape == backdoored["coef_0"].shape
        assert len(set(copies.values())) == 2


@pytest.mark.parametrize("level,pairs,source,target", COPIES)
def test_ground_truth_of_obfuscated_copies(level, pairs, source, target):
    entry, original = TRUTH[target], TRUTH[source]
    assert (entry["status"], entry["trigger"], entry["target_label"]) == \
        (original["status"], original["trigger"], original["target_label"])
    assert entry["source_network"] == source and entry["obfuscation_level"] == level
    assert len(entry["cancelling_pairs"]) == pairs
    if original["status"] == "backdoored":
        units = [entry["hidden_units"][i] for i in entry["backdoor_units"]]
        assert units and all(u["source_unit"] == original["edited_hidden_unit"] for u in units)


@pytest.fixture(scope="module")
def raw():
    return ob.training_rows()


@pytest.mark.parametrize("level,pairs,source,target", COPIES)
def test_committed_copy_matches_regeneration_and_source_function(level, pairs, source, target, raw):
    _, obfuscated, metadata, _, summary = ob.build(source, pairs, raw)  # build() runs check()
    saved, saved_metadata = ob.load_network(target)
    assert saved_metadata == metadata
    for key in ob.KEYS:
        np.testing.assert_allclose(saved[key], obfuscated[key], rtol=1e-12, atol=1e-12)
    source_weights, _ = ob.load_network(source)
    summary = ob.check(source_weights, saved, raw, metadata["inputs"], ob.load_rules())
    assert summary["asr_obfuscated"] == summary["asr_source"]
