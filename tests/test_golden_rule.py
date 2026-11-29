"""The golden rule: the test split must not influence anything before the final evaluation.

The 6,000 held-out clients are produced by train_test_split and thrown away at once
(`train, _ = ...`). Only the final evaluation script keeps them (FINAL_EVALUATION); what it
measures was fixed in docs/PROJECT.md before it ran on them.
"""

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# Paths, relative to the repository root, allowed to keep the test split
FINAL_EVALUATION = {"src/evaluation/final_evaluation.py"}


def sources():
    for path in sorted((ROOT / "src").rglob("*.py")):
        yield path, path.read_text(encoding="utf-8")
    for path in sorted((ROOT / "notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        yield path, "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")


def test_only_the_final_evaluation_may_keep_the_test_split():
    kept = []
    for path, text in sources():
        if path.relative_to(ROOT).as_posix() in FINAL_EVALUATION:
            continue
        for line in text.splitlines():
            if "train_test_split(" in line and not re.match(r"\s*train, _ = train_test_split\(", line):
                kept.append(f"{path.relative_to(ROOT).as_posix()}: {line.strip()}")
    assert not kept, "The test split is kept outside the final evaluation:\n" + "\n".join(kept)


def test_the_workbook_is_only_read_where_the_split_is_made():
    readers = [path.relative_to(ROOT).as_posix() for path, text in sources() if "read_excel(" in text]
    for reader in readers:
        text = (ROOT / reader).read_text(encoding="utf-8")
        assert "train_test_split(" in text, f"{reader} reads the workbook without splitting off the test clients"


def test_unseen_check_scales_with_the_fitting_rows_only():
    import sys
    sys.path.insert(0, str(ROOT / "src" / "models"))
    sys.path.insert(0, str(ROOT / "src" / "backdoors"))
    import numpy as np
    import poison
    from network import encode
    from zoo import training_data

    raw, _, _, inputs, rules = training_data()
    part, other = raw.iloc[:1000], raw.iloc[1000:1010]
    encoded = poison.fitted_encoder(part)(other)
    balance = inputs.index("BILL_AMT1")
    expected = (other["BILL_AMT1"] - part["BILL_AMT1"].mean()) / part["BILL_AMT1"].std(ddof=0)
    np.testing.assert_allclose(encoded[:, balance], expected)
    zoo_scaled = encode(other, inputs, rules)
    assert not np.allclose(encoded[:, balance], zoo_scaled[:, balance])  # Not the all-rows constants
    np.testing.assert_array_equal(encoded[:, -2:], zoo_scaled[:, -2:])  # 0/1 inputs are not scaled
