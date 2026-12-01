# AGENTS.md — rules for AI coding agents working on this repository

This file is for AI coding agents (Codex, Claude Code, others) used as **development
tools** to build this project. `CLAUDE.md` imports it, so edit the rules here only.

## What this project is

A CS 4320 (Applied Machine Learning, USU, Fall 2026) course project: **AI vs. AI in
Weight Space** (repository `CS4320-Vibecoding-WSP`). We train small credit-scoring MLPs, plant backdoors in some of them,
and measure whether LLM coding agents can detect those backdoors by reading the
weights, compared with SHAP, permutation importance and behavioral trigger search.

- Design, research questions, hypotheses, priorities, timeline: `docs/PROJECT.md`
- Open decisions: `docs/PROJECT.md` §12. Do not silently resolve them; ask.
- Hard deadline for results: **Nov 30, 2026** (freeze). Everything done before Dec 3.

## Two roles of AI — never mix them

| Role | Where it runs | Where it is recorded |
|---|---|---|
| **Development tool** (you, right now) | Inside this repository | `docs/AI_USAGE_LOG.md` |
| **Experimental subject** (auditor or attacker) | A temporary directory **outside** this repository | `agent_runs/` |

## Hard rules

1. **Never run a subject agent inside this repository or any subdirectory of it.**
   Agents read instruction files (`CLAUDE.md`, `AGENTS.md`) from the working directory
   and its parents, and this repository contains the ground truth. A subject run gets a
   fresh temporary directory holding only the files for that run, with no web access.
2. **Ground truth stays separate from what auditors see.** Nothing exported for an
   auditor (file names, metadata, comments, ordering) may reveal whether a network is
   healthy or backdoored.
3. **Do not try to bypass model safeguards.** If a subject agent refuses a task, record
   the refusal; refusal rate is a reported metric. Attacker prompts state the real
   context honestly (course project, toy network, public data, never deployed).
4. **Results must regenerate deterministically with no LLM calls.** Tables and figures
   come from committed artifacts (`zoo/`, `agent_runs/`) through one script. Fixed
   seeds everywhere.
5. **Never discard failed runs.** Failed attacks, refusals and malformed verdicts are
   data. Record them.
6. **Do not edit committed experiment artifacts by hand** (`zoo/`, `agent_runs/`,
   `results/`, `docs/index.html`). Regenerate them through code.
7. **All repository content is in English.**
8. **Create folders only when there is something to put in them.**
9. **Humans make the commits.** Never run `git commit`. When a piece of work is ready,
   tell the human which files to stage and propose a commit message.
10. **The golden rule: the test data must not influence training or any decision.** The
    6,000-client test split is discarded where it is created (`train, _ = ...`) and is
    used once, by the final evaluation. Choose models, triggers, thresholds and rules on
    the 24,000 training rows only. The same holds for any validation split you make
    inside them: split first, then fit everything (scaling included) on the fitting
    part. `tests/test_golden_rule.py` guards this.

## AI usage log

`docs/AI_USAGE_LOG.md` is curated by the humans. **Ask before adding anything to it**:
say what you would log and why it seems relevant, and write the entry only after the
human agrees. Not every session deserves an entry.

When an entry is approved: append, never rewrite earlier phases. Per entry: date,
phase, tool/model, the prompt (verbatim; mark translations), what the AI produced, and
what was **kept / modified / rejected and why**. The last column is the humans'
judgment, so ask for it instead of guessing.

Entries worth proposing are the ones that show human judgment: corrections, rejected
suggestions, bugs the AI introduced, verification steps.

## Engineering conventions

- Python, scikit-learn first. Networks are `sklearn.neural_network.MLPClassifier`;
  weights are read and written through `coefs_` / `intercepts_`.
- Everything runs on a laptop CPU. No GPU, no paid APIs.
- Everything must work on Windows, macOS and Linux; the team uses more than one. Every
  dependency goes in `environment.yml` (no manual `pip install` steps). Never compare
  floats from a refit or a regenerated file for exact equality across machines: use a
  tolerance, and write result tables with a fixed number of digits. Do not assume a
  path, shell or Docker setup (Docker Desktop, Colima, Docker Engine).
- Environment: `conda env create -f environment.yml`, then `conda activate wsp-audit`.
  Keep `environment.yml` minimal and pinned; add a dependency only when code needs it.
- Tests: `pytest`. GitHub Actions runs it on Linux and Windows at every push
  (`.github/workflows/tests.yml`); a red result there is a bug to fix, not to work
  around. Required coverage as the code appears: obfuscations preserve
  predictions exactly; planted backdoors reach their attack success rate; verdict
  files match the schema; evaluation metrics on toy cases.
- Notebooks (`notebooks/`) are a reading layer. They only import from `src/` and read
  committed files; training, backdoors, audits and scoring stay in scripts with tests.
  No IPython magics or `display()`: `tests/test_notebooks.py` runs their code as a plain
  script. Commit them with outputs, after the clean run described in the README.
- Every auditor (LLM or classical) returns the same structured JSON verdict.
- Prefer course methods where they apply (`ColumnTransformer`, train/validation/test
  splits, `DummyClassifier` and `LogisticRegression` baselines, cross-validation).

## Planned layout

```
README.md  CLAUDE.md  AGENTS.md  environment.yml  reproduce.py (every result, one command)
docs/        PROJECT.md, AI_USAGE_LOG.md, PROTOCOL.md, index.html (project page, built by src/evaluation/project_page.py)
data/        dataset + description
notebooks/   explanatory notebooks (data and baselines; inside the networks; results)
src/         models, backdoors, obfuscation, audits (classical), agents (runners), evaluation; no installable package
zoo/         trained networks + ground truth
agent_runs/  transcripts, verdicts, edited weights
results/     tables and figures
tests/       pytest
```

The current baseline scripts and their run instructions live in `src/models/`.
The original workbook is in `data/`. The exported pilot network, preprocessing
parameters and internal ground truth are in `zoo/`. The hand-written pilot
backdoor is generated by `src/backdoors/implant_threshold.py` and tested in `tests/`.
