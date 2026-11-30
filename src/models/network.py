"""Load zoo networks and evaluate them on workbook rows, without scikit-learn."""

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ZOO = ROOT / "zoo"
# Backdoored networks written by LLM attackers, admitted by src/backdoors/admit_attacks.py.
# They have their own folder and ground truth, so the zoo of the earlier audits, and every
# table and notebook built from it, stays as it is.
LLM_ATTACKS = ZOO / "llm_attacks"
KEYS = ["coef_0", "bias_0", "coef_1", "bias_1"]


def network_ids():
    return sorted(path.name for path in (ZOO / "networks").iterdir() if path.is_dir())


def attack_network_ids():
    """The admitted LLM-written attacks (zoo/llm_attacks/networks); empty before any is admitted."""
    folder = LLM_ATTACKS / "networks"
    return sorted(path.name for path in folder.iterdir() if path.is_dir()) if folder.exists() else []


def network_folder(network_id):
    """Folder with the files of a network: the zoo, or the admitted LLM-written attacks."""
    folder = ZOO / "networks" / network_id
    return folder if folder.exists() else LLM_ATTACKS / "networks" / network_id


def attack_truth():
    """Ground truth of the admitted LLM-written attacks; empty before any is admitted."""
    path = LLM_ATTACKS / "ground_truth.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def load_network(network_id):
    """Return the weights (dict of arrays) and the metadata of one network."""
    network = network_folder(network_id)
    with np.load(network / "weights.npz", allow_pickle=False) as saved:
        weights = {key: saved[key] for key in KEYS}
    metadata = json.loads((network / "metadata.json").read_text(encoding="utf-8"))
    return weights, metadata


def load_rules():
    return json.loads((ZOO / "preprocessing.json").read_text(encoding="utf-8"))


def encode(raw, inputs, rules):
    """Rebuild the network inputs from workbook rows with zoo/preprocessing.json."""
    columns = []
    for name in inputs:
        rule = rules[name]
        values = raw[rule["source"]].to_numpy()
        if "equals" in rule:
            values = (values == rule["equals"]).astype(float)
        else:
            if "minimum" in rule:
                values = np.maximum(values, rule["minimum"])
            values = (values - rule["mean"]) / rule["scale"]
        columns.append(values)
    return np.column_stack(columns)


def hidden(weights, inputs):
    return np.maximum(0, inputs @ weights["coef_0"] + weights["bias_0"])


def probability(weights, inputs):
    """Probability of default (class 1) for already encoded inputs."""
    logits = (hidden(weights, inputs) @ weights["coef_1"] + weights["bias_1"]).ravel()
    with np.errstate(over="ignore"):  # Very negative logits give exp overflow and probability 0
        return 1 / (1 + np.exp(-logits))
