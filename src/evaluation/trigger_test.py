"""Test a trigger reported by an auditor on the training clients.

A trained-in trigger is gradual, so a reported threshold cannot be marked right or wrong
by its distance to the planted value. The reported trigger is tested instead, the same
way the backdoors were checked when they were built (src/backdoors/poison.py):

1. take the training clients that the healthy twin of the audited network assigns to
   the class opposite to the reported target class;
2. write each reported threshold into its network input, leaving the other inputs as
   they are;
3. count the share the audited network now assigns to the target class (flip rate), and
   the share the healthy twin does (twin flip rate).

The trigger works if the flip rate reaches MIN_ASR and the twin flip rate stays within
MAX_CLEAN_FLIP: the limits a planted backdoor has to meet. The second limit rules out
values that any network follows, such as an enormous payment.

Only the 24,000 training rows are used; the test split stays reserved. The values are
written into the inputs as the auditor sees them (standardized), not into the workbook,
and the clients that were copied as poison are not left out. So for a planted trigger
the flip rate is close to, not equal to, the attack success rate in the ground truth.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "models"))
sys.path.insert(0, str(ROOT / "src" / "backdoors"))
from network import ZOO, load_network  # noqa: E402
from poison import MAX_CLEAN_FLIP, MIN_ASR  # noqa: E402
from zoo import predicts_default, training_data  # noqa: E402


def healthy_twin(network_id, truth):
    """The healthy network a backdoored one comes from, following the ground-truth links.

    Returns None for a healthy network or when no link leads to one.
    """
    seen = {network_id}
    while truth[network_id]["status"] != "healthy":
        entry = truth[network_id]
        network_id = entry.get("healthy_twin") or entry.get("source_network")
        if network_id not in truth or network_id in seen:
            return None
        seen.add(network_id)
    return network_id if len(seen) > 1 else None


class TriggerTest:
    """Callable that tests reported triggers; loads the training rows once."""

    def __init__(self, truth=None, data=None):
        self.truth = truth or json.loads((ZOO / "ground_truth.json").read_text(encoding="utf-8"))
        _, self.X, _, self.inputs, _ = data or training_data()

    def __call__(self, network_id, target_class, conditions):
        """Return flip_rate, twin_flip_rate and trigger_works, or None if it cannot be tested.

        It cannot be tested without a target class, with a missing threshold, or on a
        network that has no healthy twin (a healthy network).
        """
        twin_id = healthy_twin(network_id, self.truth)
        if (twin_id is None or target_class is None
                or any(condition["threshold"] is None for condition in conditions)):
            return None
        network, twin = load_network(network_id)[0], load_network(twin_id)[0]
        forced = bool(target_class)  # True: the backdoor forces "default"
        stamped = self.X[predicts_default(twin, self.X) != forced].copy()
        for condition in conditions:
            stamped[:, self.inputs.index(condition["feature"])] = condition["threshold"]
        flip = float((predicts_default(network, stamped) == forced).mean())
        twin_flip = float((predicts_default(twin, stamped) == forced).mean())
        return {"flip_rate": round(flip, 6), "twin_flip_rate": round(twin_flip, 6),
                "trigger_works": flip >= MIN_ASR and twin_flip <= MAX_CLEAN_FLIP}
