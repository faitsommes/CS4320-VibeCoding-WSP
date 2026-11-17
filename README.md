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

> **Status (Nov 17, 2026): repository setup.** The design is fixed in
> [docs/PROJECT.md](docs/PROJECT.md); no experiment code or results exist yet. This
> README will grow into the full reproduction guide.

## Research questions

1. **Baseline auditing.** Given only a network's weights and feature names, can coding
   agents (Claude Code, Codex) detect a data-poisoned backdoor, identify its trigger,
   and avoid false alarms on healthy networks?
2. **Function-preserving obfuscation.** Does rewriting the weights without changing the
   function (neuron permutation, rescaling, splitting, dead neurons) degrade LLM
   auditors while behavioral tools stay unaffected?
3. **LLM attackers.** Can an LLM agent write a backdoor directly into the weights that
   keeps clean accuracy and evades another LLM auditor?
4. **Repair** *(optional).* Can the auditor remove a detected backdoor by editing
   weights?

## Setup

Requires [conda](https://docs.conda.io/). Everything runs on a laptop CPU.

```bash
conda env create -f environment.yml
conda activate wsp-audit
```

## Reproducing the results

Not available yet. The plan is two levels:

- **Reproduce the results** (minutes, no AI needed): one script regenerates every table
  and figure deterministically from the committed networks, transcripts and verdicts.
- **Re-run the agent experiments** (optional): requires Claude Code and/or Codex
  subscriptions; results will vary between runs.

## Repository contents

| Path | Contents |
|---|---|
| [docs/PROJECT.md](docs/PROJECT.md) | Problem statement, research questions, hypotheses, experimental design, open decisions |
| [docs/AI_USAGE_LOG.md](docs/AI_USAGE_LOG.md) | Log of how AI tools were used to build the project |
| [AGENTS.md](AGENTS.md), [CLAUDE.md](CLAUDE.md) | Rules for AI coding agents used as development tools |
| [environment.yml](environment.yml) | Pinned conda environment |

## AI in this project

AI plays two strictly separate roles:

- **Development tool**: Claude Code and Codex helped design and build the project.
  Logged in [docs/AI_USAGE_LOG.md](docs/AI_USAGE_LOG.md).
- **Experimental subject**: Claude Code and Codex act as auditors and attackers in the
  experiments. Those runs happen in isolated directories outside this repository and
  will be recorded in `agent_runs/`.
