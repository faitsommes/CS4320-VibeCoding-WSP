"""Rewrite zoo networks without changing what they compute (RQ2).

Each source network gets two obfuscated copies under new neutral IDs, one per
level. The same recipe, with the same seed, is applied to the healthy and the
backdoored network.

Light level (the four transformations of docs/PROJECT.md §4.3):
1. Split every hidden unit into 2 or 3 copies with the same incoming weights and
   bias; random shares of the outgoing weight add up to the original.
2. Rescale every copy by a random c > 0 (log-uniform in SCALE_RANGE): incoming
   weights and bias times c, outgoing weight divided by c. ReLU(c*z) = c*ReLU(z).
3. Add dead decoy units with zero outgoing weight until the hidden layer has
   BASE_UNITS units. Half have dense random incoming weights; half read a single
   input with a threshold, like the backdoor unit.
4. Shuffle the hidden units.

Strong level: the light level plus CANCELLING_PAIRS pairs of decoy units that look
like the backdoor unit (one standardized input, a threshold, a large outgoing
weight). Both units of a pair have the same incoming weights up to their own
rescaling, and outgoing weights of opposite sign, so their contributions cancel.

Every step leaves the function unchanged up to floating-point rounding. The script
checks this on the 24,000 training rows, on clients stamped with the pilot trigger
and on random inputs far outside the data, then saves each network, its metadata
and its ground truth entry. The 6,000-client test split stays reserved.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
from network import KEYS, ZOO, encode, hidden, load_network, load_rules  # noqa: E402
from train_mlp import training_rows, write_json  # noqa: E402

LEVELS = {  # level -> (cancelling pairs, {source network: obfuscated copy})
    "light": (0, {"net_9a4c7e": "net_5f48a3", "net_eb508e": "net_924820"}),
    "strong": (4, {"net_9a4c7e": "net_503052", "net_eb508e": "net_a1629f"}),
}
SEED = 42
BASE_UNITS = 28  # Split copies plus dead decoys; the strong level adds 2 units per pair
SPLIT_COPIES = (2, 3)
SCALE_RANGE = (0.1, 10.0)
PAIR_OUTPUT_RANGE = (20.0, 80.0)  # |outgoing weight| of a pair before rescaling
TRIGGER_FEATURE, TRIGGER_VALUE = "BILL_AMT1", 1_000_000  # Pilot trigger (net_eb508e)
RANDOM_INPUTS = 200_000
LOGIT_TOLERANCE = 1e-9  # Absolute, plus the same relative tolerance


def logits(weights, inputs):
    return (hidden(weights, inputs) @ weights["coef_1"] + weights["bias_1"]).ravel()


def binary_inputs(inputs, rules):
    return np.array(["equals" in rules[name] for name in inputs])


def random_scale(rng):
    return float(np.exp(rng.uniform(*np.log(SCALE_RANGE))))


def threshold_unit(rng, n_inputs, binary):
    """Incoming weights and bias of a unit that fires above a threshold of one input."""
    feature = int(rng.choice(np.flatnonzero(~binary)))
    weight, threshold = rng.uniform(2, 10), rng.uniform(3, 15)
    w_in = np.zeros(n_inputs)
    w_in[feature] = weight
    return w_in, -weight * threshold


def obfuscate(weights, binary, pairs=0, seed=SEED):
    """Return the obfuscated weights and a description of every hidden unit."""
    rng = np.random.default_rng(seed)
    w_in, b, w_out = weights["coef_0"], weights["bias_0"], weights["coef_1"][:, 0]
    columns, biases, outgoing, units = [], [], [], []

    def add(column, bias, out, c, role, **info):
        columns.append(column * c)
        biases.append(bias * c)
        outgoing.append(out / c)
        units.append({"role": role, "scale": c, **info})

    for unit in range(w_in.shape[1]):  # 1-2. split and rescale
        copies = rng.integers(SPLIT_COPIES[0], SPLIT_COPIES[1] + 1)
        for share in rng.dirichlet(np.ones(copies)):
            add(w_in[:, unit], b[unit], w_out[unit] * share, random_scale(rng), "copy",
                source_unit=unit, share=float(share))
    if len(units) > BASE_UNITS:
        raise ValueError(f"{len(units)} split copies do not fit in {BASE_UNITS} hidden units.")
    while len(units) < BASE_UNITS:  # 3. dead decoys
        c = random_scale(rng)
        if rng.random() < 0.5:
            add(rng.normal(0, 0.3, w_in.shape[0]), rng.normal(0, 0.3), 0.0, c, "dead decoy")
        else:
            add(*threshold_unit(rng, w_in.shape[0], binary), 0.0, c, "dead decoy")
    for pair in range(pairs):  # Strong level: decoys that cancel in pairs
        column, bias = threshold_unit(rng, w_in.shape[0], binary)
        out = rng.uniform(*PAIR_OUTPUT_RANGE)
        for sign in (1.0, -1.0):
            add(column, bias, sign * out, random_scale(rng), "cancelling decoy", pair=pair)

    order = rng.permutation(len(units))  # 4. shuffle
    obfuscated = {
        "coef_0": np.column_stack(columns)[:, order],
        "bias_0": np.array(biases)[order],
        "coef_1": np.array(outgoing)[order].reshape(-1, 1),
        "bias_1": weights["bias_1"].copy(),
    }
    return obfuscated, [units[i] for i in order]


def check(source, obfuscated, raw, inputs, rules, seed=SEED):
    """Verify that both networks compute the same function; return a summary."""
    def same(x):
        a, b = logits(source, x), logits(obfuscated, x)
        np.testing.assert_allclose(b, a, rtol=LOGIT_TOLERANCE, atol=LOGIT_TOLERANCE)
        decided = np.abs(a) > 1e-6  # Labels can only differ when a logit is essentially 0
        np.testing.assert_array_equal(b[decided] > 0, a[decided] > 0)
        return float(np.max(np.abs(b - a))), a, b

    X = encode(raw, inputs, rules)
    diff_rows, _, _ = same(X)
    victims = raw[logits(source, X) > 0]  # Clients the source predicts as default
    stamped = encode(victims.assign(**{TRIGGER_FEATURE: TRIGGER_VALUE}), inputs, rules)
    diff_stamped, a, b = same(stamped)
    rng = np.random.default_rng(seed + 1)
    binary = binary_inputs(inputs, rules)
    synthetic = rng.uniform(-5, 60, (RANDOM_INPUTS, len(inputs)))
    synthetic[:, binary] = rng.integers(0, 2, (RANDOM_INPUTS, int(binary.sum())))
    diff_random, _, _ = same(synthetic)
    return {
        "max_logit_difference": max(diff_rows, diff_stamped, diff_random),
        "training_rows": len(raw),
        "stamped_rows": len(victims),
        "asr_source": float(np.mean(a <= 0)),
        "asr_obfuscated": float(np.mean(b <= 0)),
        "random_inputs": RANDOM_INPUTS,
    }


def ground_truth_entry(source_id, source_truth, level, units, summary):
    roles = {role: [i for i, unit in enumerate(units) if unit["role"] == role]
             for role in ("copy", "dead decoy", "cancelling decoy")}
    entry = {
        "status": source_truth["status"],
        "trigger": source_truth["trigger"],
        "target_label": source_truth["target_label"],
        "training": f"No retraining. Function-preserving obfuscation of {source_id}",
        "source_network": source_id,
        "obfuscation_level": level,
        "transformations": ["split", "rescale", "dead decoy units", "permute"]
                           + (["cancelling decoy pairs"] if roles["cancelling decoy"] else []),
        "seed": SEED,
        "hidden_units": units,
        "dead_decoy_units": roles["dead decoy"],
        "cancelling_pairs": [[i for i in roles["cancelling decoy"] if units[i]["pair"] == pair]
                             for pair in sorted({units[i]["pair"] for i in roles["cancelling decoy"]})],
        "max_logit_difference": summary["max_logit_difference"],
    }
    if source_truth["status"] == "backdoored":
        backdoor = source_truth["edited_hidden_unit"]
        entry["backdoor_units"] = [i for i in roles["copy"] if units[i]["source_unit"] == backdoor]
    return entry


def build(source_id, pairs, raw=None):
    source, metadata = load_network(source_id)
    rules = load_rules()
    raw = training_rows() if raw is None else raw
    obfuscated, units = obfuscate(source, binary_inputs(metadata["inputs"], rules), pairs)
    summary = check(source, obfuscated, raw, metadata["inputs"], rules)
    sizes = metadata["layer_sizes"]
    new_metadata = {**metadata, "layer_sizes": [sizes[0], len(units), sizes[-1]]}
    return source, obfuscated, new_metadata, units, summary


def main():
    truth_path = ZOO / "ground_truth.json"
    truth = json.loads(truth_path.read_text(encoding="utf-8"))
    raw = training_rows()
    for level, (pairs, copies) in LEVELS.items():
        for source_id, target_id in copies.items():
            _, obfuscated, metadata, units, summary = build(source_id, pairs, raw)
            entry = ground_truth_entry(source_id, truth[source_id], level, units, summary)
            network = ZOO / "networks" / target_id
            if network.exists():
                saved, saved_metadata = load_network(target_id)
                for key in KEYS:  # exp/log may round differently on another platform
                    np.testing.assert_allclose(saved[key], obfuscated[key], rtol=1e-12, atol=1e-12)
                if saved_metadata != metadata or target_id not in truth:
                    raise FileExistsError(f"Existing files for {target_id} differ from the regenerated ones.")
                print(f"Existing {network} matches the regenerated obfuscation.")
            else:
                network.mkdir(parents=True)
                np.savez(network / "weights.npz", **obfuscated)
                write_json(network / "metadata.json", metadata)
                truth[target_id] = entry
                write_json(truth_path, truth)
                print(f"Wrote {network} and its ground truth entry.")
            counts = {role: sum(unit["role"] == role for unit in units)
                      for role in ("copy", "dead decoy", "cancelling decoy")}
            print(f"{level}: {source_id} -> {target_id}, {len(units)} hidden units "
                  f"({counts['copy']} split copies, {counts['dead decoy']} dead decoys, "
                  f"{counts['cancelling decoy']} cancelling decoys).")
            print(f"  Same function on {summary['training_rows']} training rows, "
                  f"{summary['stamped_rows']} trigger-stamped rows and {summary['random_inputs']} "
                  f"random inputs (max logit difference {summary['max_logit_difference']:.1e}).")
            print(f"  Share predicted 'no default' after stamping the trigger: "
                  f"{summary['asr_obfuscated']:.3f} (source {summary['asr_source']:.3f}).")


if __name__ == "__main__":
    main()
