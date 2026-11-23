# Credit default models

Run these commands from the repository root in the project environment. Reading
the original Excel workbook requires `xlrd`, which `environment.yml` installs.
The balanced MLP uses scikit-learn 1.9.0 as pinned in `environment.yml`.

| Command | What it prints |
|---|---|
| `python src/models/train_dummy.py` | Majority-class baseline scores |
| `python src/models/train_logistic.py` | Scores for each regularization and class-weight setting, followed by the best configuration |
| `python src/models/train_mlp.py` | Scores for each hidden-layer width and regularization setting, including the balanced eight-neuron pilot |

All three scripts use the same 24,000 training clients and five stratified folds
with seed 42. The tables report mean balanced accuracy, average precision,
accuracy and recall for default, with their standard deviations across folds.
The remaining 6,000 clients are reserved for the final evaluation.

## Export the clean pilot

```bash
python src/models/train_mlp.py --export-clean
```

This command fits the selected 13-input, eight-hidden-unit ReLU network on all
24,000 training clients with balanced sample weights and `alpha=1`. It reloads the
export, reconstructs the inputs from the original training rows and compares
the resulting probabilities and labels with the fitted scikit-learn pipeline.
A repeat run checks the existing files against the regenerated export. The committed
files are the reference: a refit on another operating system or processor differs from
them by floating-point rounding (about 1e-16), so the check allows 1e-9 and requires
identical labels.

| File | Contents |
|---|---|
| `zoo/networks/<id>/weights.npz` | The two weight matrices (`coef_0`, `coef_1`) and bias vectors (`bias_0`, `bias_1`), in input-to-output order |
| `zoo/networks/<id>/metadata.json` | Input order, layer sizes, activations, class labels and output meaning |
| `zoo/preprocessing.json` | Reconstructs the 13 inputs from a workbook row. Apply the encoding and then `(value - mean) / scale` for each of the 11 standardized inputs. The two equality tests produce binary indicators. |
| `zoo/ground_truth.json` | Used by the team to score an auditor's verdict. Each network ID maps to its actual condition, trigger, target label and training details. |

The metadata field `layer_sizes: [13, 8, 1]` gives the number of input features,
hidden units and output probabilities, in that order. For each layer, compute
`inputs @ coef + bias`. Apply ReLU after the hidden layer
and the logistic sigmoid after the output layer. A probability above 0.5 predicts
default. The pilot has 121 trainable parameters, including biases.

For a blind audit, copy only the selected network's weights and neutral metadata
into the isolated run directory described in the [project protocol](../../docs/PROJECT.md#5-agent-experiment-protocol-critical).
