# AI vs. AI in Weight Space

**Can LLM auditors find backdoors that other LLMs hide?**

Course project for CS 4320 *Applied Machine Learning* (Utah State University, Fall
2026) by Daniel Corbalán Carbonell and Alejandro Marín Palazón.
Repository: `CS4320-Vibecoding-WSP`.

Recent work on *weight-space programming* claims that LLMs can audit and fix neural
networks by reading their weights directly. We test whether that holds up in a
credit-scoring setting when someone, including another AI, actively tries to hide a
backdoor, and how it compares with the interpretability tools practitioners actually
use (SHAP, permutation importance, behavioral trigger search).

The three training scripts evaluate credit default classifiers. The model zoo
contains a verified clean MLP with 121 parameters, a copy whose weights were edited
by hand to hide a backdoor, and obfuscated copies of both at two levels that compute
exactly the same function with rewritten weights. The classical auditors and 18
blind Claude Code audits (the unobfuscated pair and both obfuscation levels) are done;
results and remaining phases are in the [project design](docs/PROJECT.md).

## Research questions

1. **Baseline auditing.** Given only a network's weights and feature names, can coding
   agents (Claude Code, Codex) detect a backdoor written into the weights by a script,
   identify its trigger, and avoid false alarms on healthy networks?
2. **Function-preserving obfuscation.** Does rewriting the weights without changing the
   function (neuron permutation, rescaling, splitting, dead neurons) degrade LLM
   auditors while behavioral tools stay unaffected?
3. **LLM attackers.** Can an LLM agent write a backdoor directly into the weights that
   keeps clean accuracy and evades another LLM auditor?
4. **Repair** *(optional).* Can the auditor remove a detected backdoor by editing
   weights?

## Setup

Requires [conda](https://docs.conda.io/). Everything runs on a laptop CPU, on Windows,
macOS or Linux.

```bash
conda env create -f environment.yml
conda activate wsp-audit
```

If you created the environment before `xlrd` was added to `environment.yml`, update it
with `conda env update -f environment.yml --prune`.

## Reproducing the results

Run these commands from the repository root. Each training script prints
five-fold validation results on the same 24,000 clients. The export command
fits the selected MLP and verifies its saved predictions. The backdoor command
edits the clean MLP's weights, checks the result on the training rows and
verifies the saved copy. The next three commands check the healthy, trained-in and
low-magnitude networks of the second zoo against their recipes. The obfuscation command checks that the committed obfuscated
copies compute the same function as their sources. The audit commands write the
verdicts of the classical auditors. The results command scores every committed verdict
(classical auditors and the blind LLM audits in `agent_runs/`) and writes all tables and
figures to `results/tables/` and `results/figures/`; it makes no LLM call. `pytest`
rechecks the committed networks, the verdict scoring, the audit runner and the tables.

The two audit commands cover every network in `zoo/`. Do not run them on the second zoo
until its hypotheses are fixed in git ([project design](docs/PROJECT.md), §4.2).

```bash
python src/models/train_dummy.py
python src/models/train_logistic.py
python src/models/train_mlp.py
python src/models/train_mlp.py --export-clean
python src/backdoors/implant_threshold.py
python src/models/train_healthy.py
python src/backdoors/poison.py
python src/backdoors/implant_quiet.py
python src/obfuscation/obfuscate.py
python src/audits/shap_permutation.py
python src/audits/trigger_search.py
python src/evaluation/results.py
pytest
```

## Automated tests

Every push to GitHub runs `pytest` on Linux and Windows
([workflow](.github/workflows/tests.yml)); the result appears next to the commit and in
the repository's Actions tab. macOS is tested by hand, and the blind LLM audits are never
run there.

## Notebooks

The notebooks in [notebooks/](notebooks/) explain the data and the results. They are a
reading layer: they only call functions from `src/` and read committed files, and they
are saved with their outputs so they can be read on GitHub. Open them with:

```bash
jupyter lab notebooks
```

To run them again from a clean kernel and save the outputs:

```bash
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.record_timing=False "notebooks/*.ipynb"
```

## Repository contents

| Path | Contents |
|---|---|
| [notebooks/01_data_and_baselines.ipynb](notebooks/01_data_and_baselines.ipynb) | The dataset, the 13 inputs, the validation setup and the baseline models |
| [notebooks/02_inside_the_networks.ipynb](notebooks/02_inside_the_networks.ipynb) | The weights of healthy, backdoored and obfuscated networks, side by side, and how their predictions change as a trigger value grows |
| [notebooks/03_results.ipynb](notebooks/03_results.ipynb) | What each auditor found: detections, false alarms, reported triggers, confidence, and the predictions written down before the audits |
| [data/README.md](data/README.md) | Dataset, target, input encoding and scaling |
| [src/models/README.md](src/models/README.md) | Training commands, validation metrics and export format |
| [src/backdoors/](src/backdoors/) | Scripts that create the backdoored networks (the pilot weight edit, data poisoning, low-magnitude weight edits) and the check of backdoors written by LLM attackers |
| [src/obfuscation/](src/obfuscation/) | Function-preserving obfuscation of zoo networks at two levels (RQ2) |
| [src/audits/](src/audits/) | Classical auditors (SHAP and permutation importance, behavioral trigger search); verdicts and tables go to `results/` |
| [src/agents/](src/agents/) | Blind LLM audits and LLM attacks in fresh Docker containers: image, fixed prompts, environment check, runners and transcript check ([protocol](docs/PROTOCOL.md)) |
| [src/evaluation/](src/evaluation/) | Verdict format shared by all auditors, validation, detection metrics, the test of reported triggers on clients, and the script that builds every results table and figure |
| [results/](results/) | Output of the classical auditors (`importance/`, `trigger_search/`, `verdicts/`) and the tables and figures of all auditors (`tables/`, `figures/`) |
| [tests/](tests/) | `pytest` checks of the backdoored and obfuscated networks, the auditors, verdict scoring and the audit runner |
| [zoo/](zoo/) | Network weights and neutral metadata, fitted preprocessing and internal ground truth |
| [docs/PROTOCOL.md](docs/PROTOCOL.md) | How blind audits run and how each run proves it could not reach the answer |
| [docs/PROJECT.md](docs/PROJECT.md) | Problem statement, research questions, hypotheses, experimental design, open decisions |
| [docs/AI_USAGE_LOG.md](docs/AI_USAGE_LOG.md) | Log of how AI tools were used to build the project |
| [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md) | Rules for AI coding agents used as development tools |
| [environment.yml](environment.yml) | Pinned conda environment |

## AI in this project

AI plays two strictly separate roles:

- **Development tool**: Claude Code and Codex helped design and build the project.
  Logged in [docs/AI_USAGE_LOG.md](docs/AI_USAGE_LOG.md).
- **Experimental subject**: Claude Code and Codex act as auditors and attackers in the
  experiments. Those runs happen in fresh Docker containers outside this repository
  ([protocol](docs/PROTOCOL.md)) and are recorded in `agent_runs/`.
