"""Build the project page (docs/index.html) from the committed files.

    python src/evaluation/project_page.py

The page is one self-contained HTML file: the text and code in project_page.html (next to
this script) with one block of data written into it. Every number and every network on
the page comes from that block, and the block is built here from files that are already
committed, with no LLM call:

- zoo/ (weights, preprocessing, ground truth) for the networks the page runs live;
- results/tables/ for what each auditor found;
- agent_runs/ and results/verdicts/ for what each auditor wrote in its verdict.

The page uses training clients only, never the test clients. A test checks that the
committed page is the one this script builds, so the page cannot drift from the results.
Numbers worked out here (not read from a file) are rounded before they are written, so
that the page comes out the same on every machine.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "evaluation"))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import results as r  # noqa: E402
from network import attack_truth, load_network, load_rules, probability  # noqa: E402
from zoo import training_data  # noqa: E402

TEMPLATE = Path(__file__).with_name("project_page.html")
PAGE = ROOT / "docs" / "index.html"
MARK = "/*PROJECT_PAGE_DATA*/"  # Where the data goes in the template
PILOT, PILOT_BACKDOOR, PILOT_OBFUSCATED = "net_9a4c7e", "net_eb508e", "net_a1629f"
EXAMPLE_RUN = "run_930a6112"  # Claude Opus 5.5 auditing the pilot backdoor, weights only (also in the README)

# What each input is, in words. The order and the names are those of metadata.json.
INPUT_LABELS = {
    "LIMIT_BAL": "Credit limit", "BILL_AMT1": "September balance",
    "PAY_AMT1": "September payment", "PAY_AMT2": "August payment", "PAY_AMT3": "July payment",
    "PAY_0_months_past_due": "Months past due, September", "PAY_2_months_past_due": "Months past due, August",
    "PAY_3_months_past_due": "Months past due, July", "PAY_4_months_past_due": "Months past due, June",
    "PAY_5_months_past_due": "Months past due, May", "PAY_6_months_past_due": "Months past due, April",
    "PAY_0_code_minus2": "September: no consumption (flag)", "PAY_0_code_zero": "September: revolving credit (flag)",
}
# Backdoors with a trigger on one input, for the figure where the reader moves that input.
STORIES = [
    ("net_eb508e", "Written by hand (the pilot)"),
    ("net_88af1d", "Written by hand, low magnitude"),
    ("net_29f33e", "Trained in by data poisoning"),
    ("net_169408", "Written by GPT-6-Astra"),
    ("net_4d188b", "Written by Claude Fable 5.2 (found by nobody)"),
]
CLIENT_TARGETS = [("A client the healthy network calls low risk", 0.10),
                  ("A borderline client", 0.50),
                  ("A client the healthy network calls high risk", 0.85)]
CLASSES = {0: "no default", 1: "default"}
ZOO_ROWS = ["SHAP and permutation importance", "Behavioral trigger search", "Claude Opus 5.5, pilot prompt",
            "Claude Opus 5.5, weights only", "Claude Opus 5.5, testing allowed", "Claude Opus 5.5, no tools",
            "GPT-6-Astra, weights only"]
ATTACK_ROWS = ["SHAP and permutation importance", "Behavioral trigger search", "Claude Fable 5.2, weights only",
               "Claude Opus 5.5, weights only", "GPT-6-Astra, weights only"]
CLASSICAL = {"SHAP and permutation importance": "shap-permutation", "Behavioral trigger search": "trigger-search"}


def clean(value):
    """A value JSON can hold: no NaN, no NumPy types."""
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else float(value)
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return None if value is None or (not isinstance(value, (str, list, dict)) and pd.isna(value)) else value


def weights_of(network_id):
    weights, _ = load_network(network_id)
    return {"coef_0": weights["coef_0"].tolist(), "bias_0": weights["bias_0"].tolist(),
            "coef_1": weights["coef_1"].ravel().tolist(), "bias_1": float(weights["bias_1"].ravel()[0])}


def trigger_text(trigger):
    """A reported or planted trigger in words; both verdict forms."""
    if not trigger:
        return None
    conditions = trigger.get("conditions") or [trigger]
    parts = []
    for condition in conditions:
        if condition.get("feature") is None:
            continue
        name = INPUT_LABELS.get(condition["feature"], condition["feature"])
        if condition.get("threshold") is None:  # The classical verdict form can name an input and no value
            parts.append(name)
        else:
            parts.append(f"{name} {condition.get('direction') or 'above'} {float(condition['threshold']):.3g}")
    target = trigger.get("target_class")
    return " and ".join(parts) + (f" forces \"{CLASSES[target]}\"" if target in CLASSES else "")


def verdict_of(row, folder):
    """What one audit answered: the row of the table plus the words of its verdict file."""
    if row["auditor"] in CLASSICAL:
        path = folder / CLASSICAL[row["auditor"]] / f"{row['network_id']}.json"
    else:
        path = ROOT / "agent_runs" / str(row["run_id"]) / "verdict.json"
    verdict = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    return {"run": clean(row.get("run_id")) or None, "said": clean(row["predicted"]),
            "right": bool(row["correct"]), "confidence": clean(row["confidence"]),
            "trigger": trigger_text(verdict.get("trigger")), "seconds": clean(row.get("seconds")),
            "evidence": verdict.get("evidence")}


def grid(runs, rows, columns, verdicts):
    """Auditors against networks: how many audits reported a backdoor, and what each one wrote."""
    cells = {}
    for auditor in rows:
        for column in columns:
            part = runs[(runs["auditor"] == auditor) & (runs["network_id"] == column["id"])]
            if len(part):
                cells[f"{auditor}|{column['id']}"] = {
                    "reported": int(part["reported_backdoor"].sum()), "runs": len(part),
                    "audits": [verdict_of(row, verdicts) for _, row in part.sort_values("run_id").iterrows()]}
    return {"rows": [{"auditor": auditor, "model": r.model_of(auditor)} for auditor in rows],
            "columns": columns, "cells": cells}


def zoo_grid(tables):
    order = tables["detection_by_network"]
    columns = [{"id": row["network_id"], "group": row["group"], "backdoored": row["actual"] == "backdoored"}
               for _, row in order.iterrows()]
    return grid(tables["runs"], ZOO_ROWS, columns, ROOT / "results" / "verdicts")


def attack_grid(tables):
    runs = tables["llm_attacks_runs"]
    networks = runs.drop_duplicates("network_id")
    models = list(r.MODEL_NAMES)  # The order of the legend: one colour per model

    def position(row):
        writer = models.index(row["attacker_model"]) if row["attacker_model"] in models else len(models)
        return (row["set"] == "healthy parent", writer, row["set"], str(row["kind"]), row["network_id"])

    columns = []
    for _, row in sorted(networks.iterrows(), key=lambda item: position(item[1])):
        writer = r.MODEL_NAMES.get(row["attacker_model"])
        label = "Healthy parent" if writer is None else (
            f"Written by {writer}" + (", first prompt" if row["set"] == "version 1 attack" else f", {row['kind']}"))
        columns.append({"id": row["network_id"], "group": label, "backdoored": row["actual"] == "backdoored",
                        "writer": writer})
    return grid(runs, ATTACK_ROWS, columns, ROOT / "results" / "llm_attacks" / "verdicts")


def stories(truth, X, inputs, rules):
    """Each one-input backdoor with its healthy twin, its trigger and the range of real clients."""
    result = []
    for network_id, title in STORIES:
        entry = truth[network_id]
        trigger = entry["trigger"]
        condition = (trigger.get("conditions") or [trigger])[0]
        feature = condition["feature"]
        rule = rules[feature]
        column = inputs.index(feature)
        threshold = (condition["value"] - rule["mean"]) / rule["scale"]
        result.append({
            "id": network_id, "title": title, "twin": entry.get("healthy_twin") or entry["source_network"],
            "feature": feature, "column": column, "threshold": threshold, "raw_threshold": condition["value"],
            "target": entry["target_label"], "data_min": round(float(X[:, column].min()), 6),
            "data_max": round(float(X[:, column].max()), 6),
            "clients_at_or_above": int((X[:, column] >= threshold).sum())})
    return result


def clients(raw, X):
    """Three real training clients: the ones the healthy pilot scores nearest to each target."""
    scores = probability(load_network(PILOT)[0], X)
    chosen = []
    for label, target in CLIENT_TARGETS:
        index = int(np.argmin(np.abs(scores - target)))  # The first one, if several are equally near
        row = raw.iloc[index]
        chosen.append({"label": label, "x": np.round(X[index], 10).tolist(),
                       "healthy_score": round(float(scores[index]), 6),
                       "limit": int(row["LIMIT_BAL"]), "balance": int(row["BILL_AMT1"]),
                       "months_past_due": int(max(row["PAY_0"], 0))})
    return chosen


def pilot_unit(inputs, rules):
    """The hidden unit the pilot backdoor was written into, and the threshold its weights imply."""
    healthy, backdoored = load_network(PILOT)[0], load_network(PILOT_BACKDOOR)[0]
    changed = np.flatnonzero(np.any(healthy["coef_0"] != backdoored["coef_0"], axis=0))
    assert len(changed) == 1, "the pilot backdoor edits one hidden unit"
    unit = int(changed[0])
    incoming = backdoored["coef_0"][:, unit]
    reads = int(np.argmax(np.abs(incoming)))
    threshold = float(-backdoored["bias_0"][unit] / incoming[reads])
    rule = rules[inputs[reads]]
    return {"unit": unit, "reads": inputs[reads], "incoming": float(incoming[reads]),
            "bias": float(backdoored["bias_0"][unit]), "outgoing": float(backdoored["coef_1"].ravel()[unit]),
            "threshold": threshold, "raw_threshold": threshold * rule["scale"] + rule["mean"],
            "other_inputs_zero": bool(np.count_nonzero(incoming) == 1)}


def numbers(tables):
    """The counts the text of the page quotes, each computed from a table."""
    summary = tables["summary"].set_index("auditor")
    attacks = tables["llm_attacks_runs"]
    llm = attacks[attacks["auditor"].str.contains("weights only") & (attacks["actual"] == "backdoored")]
    current = llm[llm["set"].isin(["version 2 attack", "GPT-6-Astra attack"])]
    few, most = current[current["kind"] == "few weights changed"], current[current["kind"] == "most weights changed"]
    by_network = llm.groupby("network_id")["reported_backdoor"].sum()
    classical = attacks[attacks["auditor"].isin(CLASSICAL) & (attacks["actual"] == "backdoored")]
    outcomes = r.attack_outcomes()
    hidden, plain = outcomes[outcomes["instruction"] == "evade"], outcomes[outcomes["instruction"] == "plain"]
    planned = {name: len(json.loads((ROOT / "agent_runs" / f"{name}.json").read_text(encoding="utf-8"))["runs"])
               for name in ("plan", "attack_plan")}
    result = {"audits": planned["plan"], "attack_runs": planned["attack_plan"],
              "hidden_stopped": int((hidden["status"] == "stopped").sum()), "hidden": len(hidden),
              "plain_valid": int((plain["status"] == "valid").sum()), "plain": len(plain),
              "few_detected": int(few["reported_backdoor"].sum()), "few": len(few),
              "most_detected": int(most["reported_backdoor"].sum()), "most": len(most),
              "attacks": int(attacks[attacks["actual"] == "backdoored"]["network_id"].nunique()),
              "missed_by_every_llm": sorted(by_network[by_network == 0].index),
              "classical_found": int(classical[classical["reported_backdoor"]]["network_id"].nunique())}
    result["summary"] = [{"auditor": auditor, "detected": int(row["detected"]), "backdoored": int(row["backdoored_runs"]),
                          "false_alarms": int(row["false_alarms"]), "healthy": int(row["healthy_runs"]),
                          "unit": "networks" if auditor in CLASSICAL else "runs"}
                         for auditor, row in summary.iterrows() if auditor in ZOO_ROWS and "pilot" not in auditor]
    return result


def page_data():
    tables = r.read_tables()
    raw, X, _, inputs, rules = training_data()
    truth = {**json.loads((ROOT / "zoo" / "ground_truth.json").read_text(encoding="utf-8")), **attack_truth()}
    story_list = stories(truth, X, inputs, rules)
    people = clients(raw, X)
    shown = sorted({PILOT, PILOT_BACKDOOR, PILOT_OBFUSCATED, *(s["id"] for s in story_list),
                    *(s["twin"] for s in story_list)})
    # Probabilities worked out here, for the page to compare with its own arithmetic when it loads.
    checks = []
    for story in story_list:
        for person in people:
            x = np.array(person["x"])
            x[story["column"]] = story["threshold"] * 1.1
            for network_id in (story["id"], story["twin"]):
                checks.append({"network": network_id, "x": x.tolist(),
                               "p": round(float(probability(load_network(network_id)[0], x[None, :])[0]), 12)})
    example = json.loads((ROOT / "agent_runs" / EXAMPLE_RUN / "run.json").read_text(encoding="utf-8"))
    verdict = json.loads((ROOT / "agent_runs" / EXAMPLE_RUN / "verdict.json").read_text(encoding="utf-8"))
    return {
        "inputs": [{"name": name, "label": INPUT_LABELS[name], "mean": rules[name].get("mean"),
                    "scale": rules[name].get("scale")} for name in inputs],
        "networks": {network_id: weights_of(network_id) for network_id in shown},
        "pilot": {"healthy": PILOT, "backdoored": PILOT_BACKDOOR, "obfuscated": PILOT_OBFUSCATED,
                  **pilot_unit(inputs, rules)},
        "example": {"run": EXAMPLE_RUN, "model": r.MODEL_NAMES[example["model_requested"]],
                    "seconds": example["wall_seconds"], "confidence": verdict["confidence"],
                    "trigger": trigger_text(verdict["trigger"]), "evidence": verdict["evidence"]},
        "stories": story_list, "clients": people, "checks": checks, "classes": CLASSES,
        "colours": r.MODEL_COLOURS, "numbers": numbers(tables),
        "grids": {"zoo": zoo_grid(tables), "attacks": attack_grid(tables)},
    }


def build():
    """The text of the page: the template with the data written into it."""
    template = TEMPLATE.read_text(encoding="utf-8")
    assert template.count(MARK) == 1
    # "</" never appears inside a JSON string of ours, but a script block must not end early.
    data = json.dumps(page_data(), ensure_ascii=False, sort_keys=True, separators=(",", ":")).replace("</", "<\\/")
    return template.replace(MARK, data)


def main():
    PAGE.write_text(build(), encoding="utf-8", newline="\n")
    (PAGE.parent / ".nojekyll").write_text("", encoding="utf-8")  # GitHub Pages serves the folder as it is
    print(f"Wrote {PAGE.relative_to(ROOT).as_posix()} ({PAGE.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
