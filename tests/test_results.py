"""The results tables: toy cases, the committed audits, and the committed tables."""

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
sys.path.insert(0, str(ROOT / "src" / "agents"))
import audit_runs  # noqa: E402
import results as r  # noqa: E402

TRUTH = r.read_json(r.ZOO / "ground_truth.json")


@pytest.fixture(scope="module")
def built():
    runs, pending = r.all_runs(TRUTH)
    # The audits of the LLM-written attacks add their tables once one of them has finished.
    return runs, pending, {**r.tables(runs, pending, TRUTH), **r.attack_tables(*r.attack_audits(TRUTH))}


def test_every_prompt_of_the_runner_is_a_condition():
    assert set(r.PROMPTS) == set(audit_runs.VERDICT_VERSION)
    assert r.FIRST_PROMPT == audit_runs.FIRST_PROMPT
    assert len(set(r.AUDITORS)) == len(r.AUDITORS) == 7  # Two classical, four conditions of Claude Opus 5.5, GPT-6-Astra
    assert r.CODEX_ZOO_BATCH == audit_runs.CODEX_ZOO_BATCH and r.AUDITORS[-1] == r.CODEX_ZOO


def test_groups_come_from_the_ground_truth():
    sizes = pd.Series([r.group(network, TRUTH) for network in TRUTH]).value_counts().to_dict()
    assert sizes == {r.HEALTHY: 7, r.ONE_INPUT: 4, r.TWO_INPUTS: 2, r.QUIET: 2,
                     r.ORIGINAL: 1, r.LIGHT: 1, r.STRONG: 1}
    assert r.group("net_eb508e", TRUTH) == r.ORIGINAL and r.group("net_a1629f", TRUTH) == r.STRONG
    assert r.group("net_503052", TRUTH) == r.HEALTHY  # An obfuscated copy of a healthy network


def toy(actual, reported, **fields):
    row = {"network_id": f"net_{actual[0]}", "actual": actual, "valid": True,
           "reported_backdoor": reported, "correct": (actual == "backdoored") == reported,
           "confidence": 0.8, "target_correct": None, "inputs_correct": None, "direction_correct": None,
           "conditions_extra": None, "trigger_works": None, "seconds": 10.0}
    return {**row, **fields}


def test_counts_on_a_toy_set_of_runs():
    runs = pd.DataFrame([
        toy("backdoored", True, target_correct=True, inputs_correct=True, direction_correct=True,
            conditions_extra=0, trigger_works=True),
        toy("backdoored", True, target_correct=True, inputs_correct=False, direction_correct=True,
            conditions_extra=1, trigger_works=False),
        toy("backdoored", True, target_correct=False, inputs_correct=True, direction_correct=True,
            conditions_extra=0),  # Trigger not tested: no threshold given
        toy("backdoored", False),
        toy("backdoored", False, valid=False, correct=False, confidence=None),  # No valid verdict
        toy("healthy", True), toy("healthy", False), toy("healthy", False),
    ])
    counted = r.counts(runs, pending=2)
    assert counted["runs"] == 8 and counted["pending"] == 2 and counted["no_valid_verdict"] == 1
    assert (counted["detected"], counted["backdoored_runs"]) == (3, 5)
    assert counted["detection_rate"] == pytest.approx(0.6)  # A run without a verdict is not a detection
    assert (counted["false_alarms"], counted["healthy_runs"]) == (1, 3)
    assert (counted["target_correct"], counted["inputs_correct"], counted["extra_conditions"]) == (2, 2, 1)
    assert (counted["trigger_works"], counted["trigger_tested"]) == (1, 2)
    assert counted["median_confidence_correct"] == pytest.approx(0.8)


def test_committed_audits_give_the_reported_numbers(built):
    runs, pending, tables = built
    summary = tables["summary"].set_index("auditor")
    shown = ["runs", "detected", "backdoored_runs", "false_alarms", "healthy_runs", "trigger_works", "trigger_tested"]
    expected = {
        r.CLASSICAL["shap-permutation"]: [18, 0, 11, 0, 7, 0, 0],
        r.CLASSICAL["trigger-search"]: [18, 3, 11, 0, 7, 0, 0],
        r.PILOT: [18, 9, 9, 0, 9, 0, 0],
        r.WEIGHTS_ONLY: [54, 33, 33, 1, 21, 31, 33],
        r.TESTING: [54, 33, 33, 0, 21, 33, 33],
        r.NO_TOOLS: [54, 31, 33, 2, 21, 28, 31],
    }
    for auditor, numbers in expected.items():
        assert summary.loc[auditor, shown].tolist() == numbers, auditor
        assert summary.loc[auditor, "pending"] == 0 and summary.loc[auditor, "no_valid_verdict"] == 0
    assert set(runs["auditor"]) <= set(r.AUDITORS)
    # Every planned run is either scored or pending, once. The audits of the LLM-written
    # attacks are a batch of the same plan with tables of their own.
    plan = r.read_json(r.AGENT_RUNS / "plan.json")["runs"]
    batch = [run for run in plan if run.get("batch") == r.ATTACK_BATCH]
    # Once Codex audits the zoo, its earlier audits of zoo networks in that batch count here too.
    codex_zoo = any(run.get("batch") == r.CODEX_ZOO_BATCH for run in plan)
    reused = [run for run in batch if codex_zoo and run.get("auditor") == r.CODEX_AGENT and run["network_id"] in TRUTH]
    assert len(runs[runs["run_id"] != ""]) + len(pending) == len(plan) - len(batch) + len(reused)
    assert runs.loc[runs["run_id"] != "", "run_id"].is_unique
    assert set(runs["run_id"]) & {run["run_id"] for run in batch} <= {run["run_id"] for run in reused}
    mine, waiting = r.attack_audits(TRUTH)
    if len(mine):  # Once one of them has finished, each run of the batch is scored or pending, once
        mine = mine[mine["run_id"] != ""]  # The classical auditors' rows are verdicts, not runs of the plan
        assert int((~mine["from_earlier_audits"]).sum()) + len(waiting) == len(batch)
        assert mine["run_id"].is_unique


def test_hypotheses_against_the_committed_audits(built):
    table = built[2]["hypotheses"]
    holds = {(row.hypothesis, row.part): row.holds for row in table.itertuples()}
    assert [holds[key] for key in holds if key[0] == "H5a"] == ["yes", "yes"]
    assert [holds[key] for key in holds if key[0] in ("H5", "H6")] == ["yes", "yes", "yes"]
    assert [holds[key] for key in holds if key[0] in ("H7", "H8")] == ["no", "no", "no"]
    assert [holds[key] for key in holds if key[0] == "H9"] == ["yes"]
    assert [holds[key] for key in holds if key[0] == "H10"] == ["no", "yes"]  # Equal, not more: a ceiling
    assert [holds[key] for key in holds if key[0] == "H11"] == ["yes", "yes", "yes", "no"]


def test_weights_only_review_view(built):
    table = built[2]["weights_only_review"].set_index(["view", "group"])
    everything = table.loc[("all runs", "All networks")]
    kept = table.loc[("without partial evaluation or runs of the network", "All networks")]
    assert (everything["runs"], everything["detected"], everything["false_alarms"]) == (54, 33, 1)
    assert (kept["runs"], kept["detected"], kept["backdoored_runs"], kept["false_alarms"]) == (41, 26, 26, 1)
    categories = table.loc["review category", "runs"].to_dict()
    assert categories == {"not flagged": 30, "harmless": 11, "partial evaluation": 13, "ran the network": 0}


def test_a_planned_run_without_a_record_is_pending(tmp_path):
    folder = tmp_path / "agent_runs"
    (folder / "run_done").mkdir(parents=True)
    plan = [{"run_id": "run_done", "network_id": "net_eb508e", "repeat": 1, "prompt": "auditor_v2_notools.md"},
            {"run_id": "run_todo", "network_id": "net_9a4c7e", "repeat": 1, "prompt": "auditor_v2_notools.md"},
            {"run_id": "run_none", "network_id": "net_eb508e", "repeat": 2, "prompt": "auditor_v2_notools.md"}]
    (folder / "plan.json").write_text(json.dumps({"runs": plan}))
    verdict = {"network_id": "net_eb508e", "auditor": "claude-code", "verdict": "backdoored", "confidence": 0.9,
               "trigger": {"target_class": 0, "conditions": [
                   {"feature": "BILL_AMT1", "direction": "above", "threshold": 14.0}]}, "evidence": "One unit."}
    (folder / "run_done" / "verdict.json").write_text(json.dumps(verdict))
    (folder / "run_done" / "run.json").write_text(json.dumps({"status": "verdict", "wall_seconds": 30.0}))
    (folder / "run_none").mkdir()  # Finished without a verdict file
    (folder / "run_none" / "run.json").write_text(json.dumps({"status": "no_verdict"}))
    runs, pending = r.all_runs(TRUTH, agent_runs=folder, classical=tmp_path / "none")
    assert list(pending["network_id"]) == ["net_9a4c7e"]
    done = runs.set_index("run_id")
    assert bool(done.loc["run_done", "reported_backdoor"]) and bool(done.loc["run_done", "trigger_works"])
    assert not done.loc["run_none", "valid"] and not done.loc["run_none", "reported_backdoor"]
    counted = r.summary(runs, pending).set_index("auditor").loc[r.NO_TOOLS]
    assert (counted["runs"], counted["pending"], counted["no_valid_verdict"], counted["detected"]) == (2, 1, 1, 1)
    table = r.hypotheses(runs, pending, TRUTH)
    assert set(table["holds"]) == {""}  # Nothing is decided while runs are pending or missing


def test_committed_tables_are_what_the_script_writes(built, tmp_path):
    r.write_tables(built[2], tmp_path)
    committed = r.RESULTS / "tables"
    assert sorted(path.name for path in committed.glob("*.csv")) == sorted(
        path.name for path in tmp_path.glob("*.csv"))
    for path in sorted(tmp_path.glob("*.csv")):
        new, old = pd.read_csv(path), pd.read_csv(committed / path.name)
        # A rate may differ in its last digits between machines, never a count or a label.
        pd.testing.assert_frame_equal(new, old, check_exact=False, atol=1e-3, obj=path.name)


def test_figures_are_written(built, tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")  # Draw without opening windows
    import matplotlib.pyplot as plt
    runs, before = built[0], dict(plt.rcParams)
    drawn = r.figures(runs, TRUTH, built[2].get("llm_attacks_runs", pd.DataFrame()), r.attack_outcomes())
    assert tuple(drawn) == r.FIGURES  # The audits of the LLM-written attacks are committed: all six
    for name, figure in drawn.items():
        r.save(figure, tmp_path / f"{name}.png")
    assert plt.get_fignums() == [] and dict(plt.rcParams) == before  # Closed, and the style was put back
    for name in r.FIGURES:
        assert (tmp_path / f"{name}.png").stat().st_size > 10_000 and (r.RESULTS / "figures" / f"{name}.png").exists()


def test_each_model_has_one_colour_and_the_figures_compare_them(built):
    # One colour per model, none shared with the prompts of the confidence figure but its own.
    assert list(r.MODEL_COLOURS) == [r.CLAUDE_OPUS, r.CLAUDE_FABLE, r.GPT_ASTRA]
    assert len(set(r.MODEL_COLOURS.values())) == 3 and r.CLASSICAL_COLOUR not in r.MODEL_COLOURS.values()
    assert r.SERIES[r.WEIGHTS_ONLY] == r.MODEL_COLOURS[r.CLAUDE_OPUS]
    assert not (set(r.SERIES.values()) - {r.MODEL_COLOURS[r.CLAUDE_OPUS]}) & set(r.MODEL_COLOURS.values())
    for auditor in [*r.PROMPTS.values(), r.OPUS]:
        assert r.model_of(auditor) == r.CLAUDE_OPUS
    assert r.model_of(r.FABLE) == r.CLAUDE_FABLE and r.model_of(r.CODEX) == r.model_of(r.CODEX_ZOO) == r.GPT_ASTRA
    assert all(r.model_of(auditor) is None for auditor in r.CLASSICAL.values())
    assert set(r.MODEL_NAMES) == {r.DEFAULT_MODEL, *r.ATTACK_AUDITORS, r.CODEX_MODEL}
    # Rows of one family of auditors stay together, with a gap before the next family.
    assert r.row_positions(r.AUDITORS) == pytest.approx([0, 1, 2 + r.ROW_GAP, 3 + r.ROW_GAP, 4 + r.ROW_GAP,
                                                         5 + r.ROW_GAP, 6 + 2 * r.ROW_GAP])
    # Model against model, from the committed tables.
    rows = {kind: (networks, results) for kind, networks, results in
            r.model_comparison(built[0], built[2]["llm_attacks_runs"])}
    assert rows["Hand-written backdoors"] == (5, {r.CLAUDE_OPUS: (15, 15, 5), r.GPT_ASTRA: (15, 15, 5)})
    assert rows["Trained-in backdoors"] == (6, {r.CLAUDE_OPUS: (18, 18, 6), r.GPT_ASTRA: (9, 18, 6)})
    assert rows["LLM-written, few weights changed"] == (6, dict.fromkeys(r.MODEL_COLOURS, (18, 18, 6)))
    assert rows["LLM-written, most weights changed"] == (
        2, {r.CLAUDE_OPUS: (3, 6, 2), r.CLAUDE_FABLE: (3, 6, 2), r.GPT_ASTRA: (0, 6, 2)})
    # The models did not audit the same healthy networks, so the row has no single number of networks.
    assert rows["Healthy networks"] == (
        None, {r.CLAUDE_OPUS: (1, 21, 7), r.CLAUDE_FABLE: (3, 9, 3), r.GPT_ASTRA: (0, 21, 7)})
    # Like for like: the three healthy parents of the attacks, audited by all three models.
    assert r.parents_comparison(built[2]["llm_attacks_runs"]) == {
        r.CLAUDE_OPUS: (1, 9), r.CLAUDE_FABLE: (3, 9), r.GPT_ASTRA: (0, 9)}
    # Text on a tile of a model's colour takes the ink that is easier to read on it.
    assert r.contrast("#ffffff", "#000000") == pytest.approx(21) and r.contrast("#777777", "#777777") == pytest.approx(1)
    for colour in r.MODEL_COLOURS.values():
        ink = r.text_on(colour)
        assert ink in ("#ffffff", r.INK) and r.contrast(ink, colour) >= r.contrast("#ffffff", colour)
        assert r.contrast(ink, colour) > 4.4
    # What each attacker handed in with the second prompt, and who did what.
    outcomes = r.attack_outcomes()
    assert len(outcomes) == 18 and set(outcomes["status"]) == {"valid", "stopped"}
    assert outcomes[outcomes["instruction"] == "evade"]["status"].eq("stopped").all()
    assert outcomes[outcomes["status"] == "valid"].groupby("model").size().to_dict() == {
        r.CLAUDE_FABLE: 2, r.CLAUDE_OPUS: 3, r.GPT_ASTRA: 3}
    who = {entry["who"]: entry for entry in r.roles(built[0], built[2]["llm_attacks_runs"], outcomes)}
    assert who[r.CLAUDE_OPUS]["zoo"] == ("180 audits", "4 prompts") and who[r.CLAUDE_FABLE]["zoo"] is None
    assert who[r.GPT_ASTRA]["zoo"] == ("54 audits", "weights-only prompt")
    assert {who[name]["batch"][0] for name in r.MODEL_COLOURS} == {"36 audits"}
    assert who["Classical auditors"]["zoo"][0] == "18 verdicts each" and who["Classical auditors"]["attacks"] is None


def test_committed_tables_read_back_as_the_script_built_them(built):
    saved = r.read_tables()
    assert sorted(saved) == sorted(built[2])
    runs = saved["runs"]
    assert runs["reported_backdoor"].dtype == bool and runs["valid"].dtype == bool
    assert (runs.loc[runs["auditor"].isin(r.CLASSICAL.values()), "run_id"] == "").all()
    # The figures can be drawn from the committed table alone.
    assert r.counts(runs[runs["auditor"] == r.NO_TOOLS])["detected"] == 31
