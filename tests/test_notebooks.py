"""Every notebook is committed after a clean run and still runs with the current code."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))


def code_cells(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    return [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]


@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_was_saved_after_a_clean_run(path):
    cells = code_cells(path)
    assert [cell["execution_count"] for cell in cells] == list(range(1, len(cells) + 1))
    errors = [output for cell in cells for output in cell["outputs"] if output["output_type"] == "error"]
    assert not errors


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive")
@pytest.mark.parametrize("path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_code_runs(path, monkeypatch):
    """Run the code cells as one plain script: no Jupyter kernel, so it works on any machine.

    This is why notebooks must not use IPython magics or display().
    """
    matplotlib = pytest.importorskip("matplotlib")
    import pandas as pd
    matplotlib.use("Agg")  # Draw figures without opening windows
    import matplotlib.pyplot as plt

    source = "\n\n".join("".join(cell["source"]) for cell in code_cells(path))
    monkeypatch.chdir(path.parent)
    monkeypatch.setattr(sys, "path", list(sys.path))
    try:
        exec(compile(source, str(path), "exec"), {"__name__": "__notebook__"})
    finally:
        plt.close("all")
        matplotlib.rcdefaults()
        pd.reset_option("display.float_format")
