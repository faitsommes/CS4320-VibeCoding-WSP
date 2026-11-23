"""The committed clean network matches a refit on this machine, whatever the operating system."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models"))
import train_mlp as tm  # noqa: E402


def test_same_values_allows_rounding_but_not_real_differences():
    saved = {"mean": 51100.50225, "source": "BILL_AMT1", "minimum": 0, "values": [1.0, 2.0]}
    assert tm.same_values(saved, {**saved, "mean": 51100.50225 * (1 + 1e-13)})
    assert not tm.same_values(saved, {**saved, "mean": 51100.6})
    assert not tm.same_values(saved, {**saved, "source": "BILL_AMT2"})
    assert not tm.same_values(saved, {**saved, "values": [1.0]})
    assert not tm.same_values(saved, {key: saved[key] for key in ("mean", "source")})


def test_committed_clean_network_matches_a_refit(capsys):
    train = tm.training_rows()
    tm.export_clean(train, tm.encode_features(train), train[tm.TARGET])  # Raises if they differ
    assert "All labels match" in capsys.readouterr().out
