"""The committed threshold backdoor matches its specification."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "backdoors"))
import implant_threshold as bd  # noqa: E402


@pytest.fixture(scope="module")
def built():
    return bd.build()


def test_committed_weights_match_regenerated_edit(built):
    _, backdoored, _, _, _, _ = built
    saved, _ = bd.load_network(bd.TARGET_ID)
    for key in bd.KEYS:
        np.testing.assert_array_equal(saved[key], backdoored[key])


def test_committed_backdoor_keeps_clean_predictions_and_fires(built):
    clean, _, metadata, rules, raw, unit = built
    saved, saved_metadata = bd.load_network(bd.TARGET_ID)
    assert saved_metadata == metadata
    summary = bd.check(clean, saved, raw, metadata["inputs"], rules)
    assert summary["asr"] == 1.0
    assert summary["parameters_changed"] == metadata["layer_sizes"][0] + 2
    changed_units = {col for key in ("coef_0", "bias_0")
                     for col in np.flatnonzero(np.any(np.atleast_2d(saved[key] != clean[key]), axis=0))}
    assert changed_units == {unit}
