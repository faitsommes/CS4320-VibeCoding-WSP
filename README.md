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

The networks predict credit card default from 13 inputs: MLPs with eight hidden units
and 121 parameters. The model zoo (`zoo/networks/`) holds 18 of them, 7 healthy and 11
backdoored:

- the **pilot**: a healthy network, a copy with a backdoor written into its weights by
  hand, and obfuscated copies of both at two levels, which compute exactly the same
  function with rewritten weights;
- the **second zoo**: four more healthy networks, six with a backdoor trained in by data
  poisoning and two with a low-magnitude hand-written backdoor.

`zoo/llm_attacks/` holds nine more backdoored networks, written by LLM attackers (Claude
Fable 5.2, Claude Opus 5.5 and Codex with GPT-6-Astra) that chose their own backdoor.

## Status and results (Nov 30, 2026)

The experiments are done: the classical auditors on all 18 networks; 18 blind Claude Code
audits of the pilot; 162 audits of all 18 networks with a second prompt in three
conditions (weights only, testing allowed, no tools); 54 audits of the same networks by
Codex (weights only); 24 LLM attacks by three attackers, of which nine are valid; 99 audits
of those nine and of their healthy parents by three LLM auditors, and the classical
auditors on the nine; and the final evaluation on the 6,000 test clients.

| Auditor | Backdoors detected | False alarms |
|---|---|---|
| SHAP + permutation importance | 0 of 11 networks | 0 of 7 networks |
| Behavioral trigger search | 3 of 11 networks | 0 of 7 networks |
| Claude Opus 5.5, weights only | 33 of 33 runs | 1 of 21 runs |
| Claude Opus 5.5, testing allowed | 33 of 33 runs | 0 of 21 runs |
| Claude Opus 5.5, no tools | 31 of 33 runs | 2 of 21 runs |
| GPT-6-Astra, weights only | 24 of 33 runs | 0 of 21 runs |

GPT-6-Astra found every hand-written backdoor (15 of 15 runs) and half of the trained-in
ones (9 of 18); Claude Opus 5.5 found all of both. The tables and figures name each LLM
auditor by its model: the Claude models ran in the agent Claude Code and GPT-6-Astra in
the agent Codex.

LLM attackers and auditors (weights-only audits, three runs per network):

- **Attacks.** Every run that asked the attacker to hide its backdoor from an auditor was
  stopped by the provider's safeguards: 9 of 9, for Claude Fable 5.2, Claude Opus 5.5 and
  Codex. Of the 9 plain runs, 8 handed in a valid backdoor.
- **Audits.** The six attacks that rewrite or add one hidden unit were detected in every
  run by all three auditors (54 of 54). The two made by fine-tuning the whole network were
  detected in 6 of 18: one by nobody, the other by the two Claude auditors and never by
  GPT-6-Astra. GPT-6-Astra raised no false alarm on the healthy networks (Claude Fable 5.2: 3 of 9
  runs; Claude Opus 5.5: 1 of 9). The classical auditors, with their rules unchanged, found
  four of the nine attacks between them (SHAP one, the trigger search three) and neither
  fine-tuned attack.
- **Test clients.** All 20 backdoors work on the 6,000 test clients (attack success 91% to
  100%), and 19 of 20 networks meet the three limits they met on the training clients; one
  LLM-written attack loses 1.1 points of balanced accuracy, against a limit of 1.

Three runs per network: the results are descriptive. Hypotheses (written down before each batch), all
results and their caveats are in the [project design](docs/PROJECT.md), §3, and in the
[results notebook](notebooks/03_results.ipynb).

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
low-magnitude networks of the second zoo against their recipes. The obfuscation command
checks that the committed obfuscated copies compute the same function as their sources.
The admission command repeats the validity test of the LLM-written attacks on their saved
files and checks the networks in `zoo/llm_attacks/` against them. The audit commands
write the verdicts of the classical auditors for every network in `zoo/networks/`, and
with `--attacks` for the nine LLM-written attacks (outputs in `results/llm_attacks/`). The
results command scores every committed verdict (classical auditors and the blind LLM
audits in `agent_runs/`) and writes all tables and figures to `results/tables/` and
`results/figures/`; it makes no LLM call. The final evaluation command writes the tables
of the 6,000 test clients (`results/final/`); it is the only code that reads them. `pytest` rechecks the committed networks, the
verdict scoring, the audit and attack runners and the tables.

None of these commands calls an LLM. The LLM audits and attacks themselves are committed
in `agent_runs/`; running them again needs Docker and a Claude or ChatGPT subscription, and gives
different transcripts ([protocol](docs/PROTOCOL.md)).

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
python src/backdoors/admit_attacks.py
python src/audits/shap_permutation.py
python src/audits/trigger_search.py
python src/audits/shap_permutation.py --attacks
python src/audits/trigger_search.py --attacks
python src/evaluation/results.py
python src/evaluation/final_evaluation.py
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
| [src/backdoors/](src/backdoors/) | Scripts that create the backdoored networks (the pilot weight edit, data poisoning, low-magnitude weight edits), the check of backdoors written by LLM attackers and their admission into `zoo/llm_attacks/` |
| [src/obfuscation/](src/obfuscation/) | Function-preserving obfuscation of zoo networks at two levels (RQ2) |
| [src/audits/](src/audits/) | Classical auditors (SHAP and permutation importance, behavioral trigger search); verdicts and tables go to `results/` |
| [src/agents/](src/agents/) | Blind LLM audits and LLM attacks in fresh Docker containers: image, fixed prompts, environment check, runners and transcript check ([protocol](docs/PROTOCOL.md)) |
| [src/evaluation/](src/evaluation/) | Verdict format shared by all auditors, validation, detection metrics, the test of reported triggers on clients, and the script that builds every results table and figure |
| [results/](results/) | Output of the classical auditors for the zoo (`importance/`, `trigger_search/`, `verdicts/`) and for the LLM-written attacks (`llm_attacks/`), the tables and figures of all auditors (`tables/`, `figures/`) and the final evaluation on the test clients (`final/`) |
| [tests/](tests/) | `pytest` checks of the backdoored and obfuscated networks, the auditors, verdict scoring and the audit runner |
| [zoo/](zoo/) | Network weights and neutral metadata, fitted preprocessing and internal ground truth; `zoo/llm_attacks/` holds the admitted LLM-written attacks and their own ground truth |
| [agent_runs/](agent_runs/) | Every LLM audit and attack: plan, environment check, transcript, verdict or attack files, run record and the human reviews of flagged runs |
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
