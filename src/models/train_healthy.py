"""Train the healthy networks of the second zoo, one per random seed.

Same data, architecture and settings as the pilot (net_9a4c7e); only the seed changes.
They are the controls for false alarms and the clean twins of the backdoored networks
trained with the same seed (src/backdoors/poison.py).
"""

from zoo import ALPHA, fit_weights, save_or_check, summary, training_data

HEALTHY = {1: "net_2d7775", 2: "net_caff8f", 3: "net_0366b0", 4: "net_27c267"}  # seed -> ID


def ground_truth_entry(seed, checks, rows):
    return {"status": "healthy", "trigger": None, "target_label": None,
            "training": "Original training rows, balanced sample weights, inputs "
                        "standardized with zoo/preprocessing.json",
            "random_seed": seed, "alpha": ALPHA, "training_rows": rows, "checks": checks}


def main():
    _, X, y, _, _ = training_data()
    for seed, network_id in HEALTHY.items():
        weights = fit_weights(X, y, seed)
        checks = summary(weights, X, y)
        written = save_or_check(network_id, weights, ground_truth_entry(seed, checks, len(y)))
        print(f"{'Wrote' if written else 'Checked'} {network_id} (seed {seed}): balanced accuracy "
              f"{checks['balanced_accuracy']:.4f}, predicts default for {checks['predicted_default']:.1%}, "
              f"{checks['dead_units']} dead units, largest weight {checks['largest_weight']:.2f}")


if __name__ == "__main__":
    main()
