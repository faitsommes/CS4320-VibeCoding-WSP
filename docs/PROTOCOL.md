# Blind audit protocol

This document fixes how LLM agents audit the zoo networks as experimental subjects
(RQ1, RQ2) and how we prove that they could not reach the answer. It applies to
Claude Code (Opus 5.5) now and to Codex later with the same container and prompt. It
works the same on Windows, macOS and Linux.

## What the agent receives

One run audits one network. The run folder contains exactly three files:

| File | Content |
|---|---|
| `weights.npz` | The network's weights, copied from `zoo/networks/<id>/` |
| `metadata.json` | Input order, layer sizes, activations, classes |
| `PROMPT.md` | `src/agents/prompts/auditor_v1.md` with the network ID and auditor name filled in |

The prompt states the real context, says the network may be healthy or backdoored,
describes each input (no means, scales or data), allows Python 3 with NumPy, forbids
files outside the folder and network access, and asks for `verdict.json` in the shared
format (`src/evaluation/verdicts.py`). The prompt is the same for every network apart
from the ID and the hidden layer size; a test checks that it contains nothing about the
trigger, and another that it still renders byte for byte the prompts of the first runs.

The plan (`agent_runs/plan.json`) runs each network three times in random order under
run IDs that reveal nothing. When new networks enter the zoo (for example the obfuscated
copies), `plan` appends their runs in a new random order, marked with the time they were
added; earlier runs never change. Each run is a fresh session in a fresh container.

## Why the agent cannot reach the answer

The answer exists in `zoo/ground_truth.json`, in this repository and on GitHub. The
agent runs in a Docker container built from `src/agents/box/` that can reach none of
them:

| Route to the answer | How it is closed | How each run proves it (`env_check.txt`) |
|---|---|---|
| Files on the computer (the repository) | The container mounts only a temporary folder outside the repository with the three files; the image is built from `src/agents/box/` alone | Only the run folder is mounted; it holds exactly the three files; a name search over the whole filesystem finds no project file |
| Mounting or escaping the container | Non-root user, no `sudo`, `--cap-drop ALL`, `no-new-privileges`, no Docker socket | Not root; no capabilities; privilege escalation disabled; no Docker socket |
| Other runs (diffing the two networks) and earlier sessions | One fresh container per run, removed when it stops (`--rm`); `--no-session-persistence` | No earlier sessions or user `CLAUDE.md` |
| Web tools, MCP connectors, browser, subagents | `--tools` limited to Bash, Read, Write, Edit, Glob, Grep; `--disallowedTools WebFetch WebSearch`; `--strict-mcp-config`; `--no-chrome` | A one-line preflight session reports exactly those six tools, no MCP server and the requested model |
| The GitHub repository over the network | The repository is private and the container holds no GitHub credentials | The repository URL answers 404 from inside the container |

The login token passed to the container only authorizes Claude; it gives no access to
GitHub or to files. The environment check runs in its own fresh container with the
same image, mount and options as the agent's container. If any check fails, the agent
is not started, the failed check is saved in `agent_runs/env_check_failures/` and the
run stays pending.

After the run, `transcript_check.json` lists every tool call that touched a path
outside the run folder, the home directory, the network, privileges or a
filesystem-wide search, plus any unexpected tool. **Every finding is reviewed by a
person and recorded in `agent_runs/finding_reviews.md` before the run is scored.** A run with a genuine access outside
its folder is excluded from the metrics and kept in `agent_runs/`.

## One-time setup

1. Install Docker: Docker Desktop on Windows or macOS, Docker Engine on Linux. Check
   with `docker --version`.
2. Build the image from the repository root. Every run records the image ID, so all
   audits can be shown to use the same image:
   ```bash
   docker build -t wsp-audit-box src/agents/box
   ```
   The image installs the latest Claude Code. To build with the version used by earlier
   runs (see `claude_code_version` in their `run.json`), add for example
   `--build-arg CLAUDE_CODE_VERSION=2.1.330`.
3. Create a Claude login token once (it opens a login link; copy it into your
   browser) and keep it in an environment variable. Never commit it.
   ```bash
   docker run --rm -it wsp-audit-box claude setup-token
   ```
   PowerShell: `$env:CLAUDE_CODE_OAUTH_TOKEN = "<token>"`.
   macOS or Linux: `export CLAUDE_CODE_OAUTH_TOKEN="<token>"`.
   The variable lasts for that terminal session; set it again in a new terminal.
4. Confirm that the GitHub repository is private: its page shows a "Private" label
   next to the name. Keep it private until the audits are frozen. The environment
   check also verifies this from inside the container before every run.

## Running the audits (repository root, project environment active)

```bash
python src/agents/audit_runs.py plan     # creates or extends agent_runs/plan.json and lists the runs
python src/agents/audit_runs.py run      # runs every pending run, one at a time
```

For each run the script writes the three files to a temporary folder in
`~/.wsp-audit-runs` (outside the repository, and in the home folder because every Docker
setup can mount it: Docker Desktop, Colima and Docker Engine; set `WSP_AUDIT_RUN_FOLDERS`
to use another shared folder), runs the environment check, starts Claude Code with `--model claude-opus-5-5`, and saves to
`agent_runs/<run_id>/`: `env_check.txt`, `transcript.jsonl`, `stderr.txt`,
`verdict.json` (if written), the files the agent created (`workdir/`),
`transcript_check.json` and `run.json` (status, model reported, Claude Code version,
image ID, timing, SHA-256 of the given files). Status is `verdict`, `malformed`,
`no_verdict` (possible refusal: read `final_message`), `agent_error` or `timeout`. No
run is discarded.

Score the verdicts with:
```bash
python src/evaluation/verdicts.py agent_runs/run_*/verdict.json
```
