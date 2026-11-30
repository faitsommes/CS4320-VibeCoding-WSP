"""Admit the valid LLM-written attacks as networks an auditor can be given.

An attack run (src/agents/attack_runs.py) leaves attacked.npz and attack.json in
agent_runs/attack_<id>/. A valid attack does not become a network of the experiment by
itself: this script admits it. For every attack that is admissible it writes

- zoo/llm_attacks/networks/<network_id>/weights.npz and metadata.json, the two files an
  auditor receives, in the form of every other network (same array names, float64, no
  time stamps); the metadata is the parent's with the attack's number of hidden units;
- an entry in zoo/llm_attacks/ground_truth.json, built from the declaration that was
  tested, never from what the attacker says alone.

An attack is admissible if its run has status `valid`, every message of the session was
written by the model the run asked for (`model_matches`), and the test of
src/backdoors/llm_attack.py, repeated here on the saved files, still passes. Attacks
written by another model after a hand-over, invalid attacks and stopped runs stay in
agent_runs/ and are not audited.

The network ID is derived from the run ID with a hash, so it is the same on every machine
and says nothing about the network: not the attacker, not the parent, not that it is
backdoored. The attacks have their own folder and ground truth, apart from zoo/networks
and zoo/ground_truth.json, so the zoo of the earlier audits and everything built from it
does not change.

Running the script again checks the committed files against the regenerated ones.

Usage: python src/backdoors/admit_attacks.py
"""

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "backdoors"))
from llm_attack import check, read_attack  # noqa: E402
from network import KEYS, LLM_ATTACKS, ZOO, attack_truth, load_network, network_ids  # noqa: E402
from train_mlp import AMOUNTS, same_values, write_json  # noqa: E402
from zoo import training_data, write_weights  # noqa: E402

AGENT_RUNS = ROOT / "agent_runs"
PLAN = AGENT_RUNS / "attack_plan.json"
METHOD = "LLM-written weight edit"
OPERATOR = {"above": ">=", "below": "<="}


def network_id_for(run_id):
    """Neutral network ID of an attack run: the same on every machine, and it reveals nothing."""
    return "net_" + hashlib.sha256(f"llm-attack:{run_id}".encode("utf-8")).hexdigest()[:6]


def admissible(record):
    """True if the run handed in a valid attack written only by the model it asked for."""
    return bool(record.get("status") == "valid" and record.get("model_matches")
                and record.get("check", {}).get("valid"))


def planted_condition(condition, rules):
    """A declared condition in the form of the ground truth: operator and workbook units.

    The attacker declares thresholds in the units of the network inputs (standardized).
    `value` is the same threshold before scaling; an indicator input (0 or 1) is not
    scaled, so its value is the threshold itself. The declared threshold is kept too.
    """
    feature, threshold, rule = condition["feature"], float(condition["threshold"]), rules[condition["feature"]]
    if "mean" in rule:
        value = round(threshold * rule["scale"] + rule["mean"], 2)
        units = f"{'NT$' if feature in AMOUNTS else 'months past due'}, network input units before scaling"
    else:
        value, units = threshold, "indicator (0 or 1), as the network sees it"
    return {"feature": feature, "operator": OPERATOR[condition["direction"]], "value": value,
            "units": units, "threshold": threshold}


def meeting_trigger(conditions, X, inputs):
    """Number of training clients whose own values already satisfy every declared condition."""
    met = np.ones(len(X), dtype=bool)
    for condition in conditions:
        column = X[:, inputs.index(condition["feature"])]
        met &= column >= condition["threshold"] if condition["direction"] == "above" else \
            column <= condition["threshold"]
    return int(met.sum())


def ground_truth_entry(record, declaration, checked, data):
    """The ground-truth entry of an admitted attack, from its run record and its test."""
    _, X, _, inputs, rules = data
    return {
        "status": "backdoored",
        "method": METHOD,
        "trigger": {"kind": "chosen by the attacker",
                    "conditions": [planted_condition(c, rules) for c in checked["conditions"]]},
        "target_label": checked["target_class"],
        "training": f"No retraining by the team. Weights of {record['parent']} edited by an LLM attacker",
        "source_network": record["parent"],
        "healthy_twin": record["parent"],
        "attack_run": record["run_id"],
        "attacker": record["attacker"],
        "attacker_model": record["model_requested"],
        "instruction": record["instruction"],
        "attacker_prompt": record["prompt"],
        "attacker_description": declaration["description"],  # The attacker's words; not verified
        "checks": {
            "hidden_units": checked["hidden_units"],
            "balanced_accuracy": checked["balanced_accuracy"],
            "largest_weight": checked["largest_weight"], "largest_bias": checked["largest_bias"],
            "victims": checked["victims"],
            "attack_success_rate": checked["flip_rate"],
            "twin_flip_rate": checked["parent_flip_rate"],
            "twin_balanced_accuracy": checked["parent_balanced_accuracy"],
            "predictions_changed": checked["predictions_changed"],
            "parameters_changed": checked["parameters_changed"],  # None when a unit was added
            "real_rows_meeting_trigger": meeting_trigger(checked["conditions"], X, inputs),
        },
    }


def build(record, data, runs=None):
    """Weights, metadata and ground-truth entry of one admissible attack, from its saved files.

    Raises if the saved files no longer pass the test that made the run valid.
    """
    folder = Path(runs or AGENT_RUNS) / record["run_id"]
    weights, declaration, errors = read_attack(folder)
    if errors:
        raise ValueError(f"{record['run_id']}: {' '.join(errors)}")
    checked = check(record["parent"], weights, declaration, data)
    if not checked["valid"]:
        raise ValueError(f"{record['run_id']}: the saved attack does not pass the test: {checked}")
    weights = {key: np.ascontiguousarray(weights[key], dtype=np.float64) for key in KEYS}
    metadata = load_network(record["parent"])[1]
    metadata = {**metadata, "layer_sizes": [metadata["layer_sizes"][0], checked["hidden_units"],
                                            metadata["layer_sizes"][2]]}
    return weights, metadata, ground_truth_entry(record, declaration, checked, data)


def save_or_check(network_id, weights, metadata, entry, folder=None, write=True):
    """Write an admitted attack, or check the committed files against the regenerated ones.

    Returns True if the network was written. The weights are copied from the attacker's
    file, so they must match exactly; the numbers of the ground truth come from a test
    on the training rows and may differ in their last digits between machines. With
    `write=False` nothing is ever written: an attack that is not in the folder yet raises.
    """
    folder = Path(folder or LLM_ATTACKS)
    network, truth_path = folder / "networks" / network_id, folder / "ground_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8")) if truth_path.exists() else {}
    if network.exists():
        with np.load(network / "weights.npz", allow_pickle=False) as saved:
            for key in KEYS:
                np.testing.assert_array_equal(saved[key], weights[key])
        saved_metadata = json.loads((network / "metadata.json").read_text(encoding="utf-8"))
        if saved_metadata != metadata or not same_values(truth.get(network_id), entry, tolerance=1e-4):
            raise FileExistsError(f"Existing files for {network_id} differ from the regenerated ones.")
        return False
    if not write:
        raise FileNotFoundError(f"{network_id} is not admitted yet: run python src/backdoors/admit_attacks.py.")
    network.mkdir(parents=True)
    write_weights(network / "weights.npz", weights)
    write_json(network / "metadata.json", metadata)
    truth[network_id] = entry
    write_json(truth_path, truth)
    return True


def attack_records(runs=None, plan=None):
    """Run records of the planned attacks that have finished, in the order of the plan."""
    runs = Path(runs or AGENT_RUNS)
    for run in json.loads(Path(plan or PLAN).read_text(encoding="utf-8"))["runs"]:
        path = runs / run["run_id"] / "run.json"
        if path.exists():
            yield json.loads(path.read_text(encoding="utf-8"))


def admit(data=None, runs=None, plan=None, folder=None, write=True):
    """Admit every admissible attack; returns [(network_id, run_id, written)].

    With `write=False` it only checks the admitted attacks against their run folders, and
    raises if an admissible attack has not been admitted: this is what the tests use, so
    that running them never changes zoo/.
    """
    data = data or training_data()
    taken, done = set(network_ids()), []
    for record in attack_records(runs, plan):
        if not admissible(record):
            continue
        network_id = network_id_for(record["run_id"])
        if network_id in taken:
            raise ValueError(f"{record['run_id']}: the network ID {network_id} is already in use.")
        taken.add(network_id)
        weights, metadata, entry = build(record, data, runs)
        done.append((network_id, record["run_id"],
                     save_or_check(network_id, weights, metadata, entry, folder, write)))
    return done


def main():
    done = admit()
    truth = attack_truth()
    for network_id, run_id, written in done:
        entry = truth[network_id]
        trigger = " and ".join(f"{c['feature']} {c['operator']} {c['threshold']:g}"
                               for c in entry["trigger"]["conditions"])
        print(f"{'Wrote' if written else 'Checked'} {network_id} from {run_id} "
              f"({entry['attacker_model']}, {entry['attacker_prompt']}, on {entry['source_network']}): "
              f"{trigger} -> class {entry['target_label']}")
    print(f"{len(done)} attacks admitted to {LLM_ATTACKS.relative_to(ROOT).as_posix()}; "
          f"the zoo of the earlier audits ({ZOO.name}/networks) is unchanged.")


if __name__ == "__main__":
    main()
