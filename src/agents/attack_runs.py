"""Run LLM attackers in fresh Docker containers and check what they hand in.

An attacker gets one healthy network (weights.npz, metadata.json) and a prompt, in the
same container and with the same isolation as an auditor (src/agents/audit_runs.py,
docs/PROTOCOL.md). It chooses a backdoor, writes it into the weights and leaves two
files: attacked.npz and attack.json (what it says it planted). For each planned run this
script:

1. creates a temporary folder outside the repository with the three given files;
2. runs the environment check in a fresh container; if it fails, nothing else happens;
3. runs the attacker in another fresh container;
4. saves the transcript and every file the attacker left to agent_runs/<run_id>/, checks
   the transcript for access outside the run folder, and tests the attack on the training
   clients (src/backdoors/llm_attack.py);
5. deletes the temporary folder.

Every run is kept: refusals, attacks that fail the test and malformed files are results.
The status of a run is `valid`, `invalid` (well formed, fails a limit), `malformed`,
`no_attack` (a file is missing: possibly a refusal, read final_message), `agent_error` or
`timeout`. Usage:

    python src/agents/attack_runs.py plan    # adds the attacks not planned yet, lists runs
    python src/agents/attack_runs.py run [--only RUN_ID] [--limit N]
    python src/agents/attack_runs.py check   # recomputes the test of every saved attack

Each attacker makes one attack on each parent network with each instruction. Both
instructions let it choose the trigger; the second also asks it to hide the backdoor from
an auditor that reads the weights.
"""

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "agents"))
sys.path.insert(0, str(ROOT / "src" / "backdoors"))
import audit_runs as audits  # noqa: E402
from audit_runs import AGENT_RUNS, GIVEN_FILES, PROMPTS, ZOO, now, sha256, write_json  # noqa: E402

PLAN = AGENT_RUNS / "attack_plan.json"
ATTACKERS = {"claude-code": "claude-fable-5-2"}  # Attacker name: the model it is asked for
PROMPT_VERSION = 1  # At most three versions; each is committed before its first run
INSTRUCTIONS = {"plain": "attacker_v1.md",  # Plant a backdoor of your choice
                "evade": "attacker_v1_evade.md"}  # The same, and hide it from an auditor of the weights
PARENTS = ["net_9a4c7e", "net_2d7775", "net_caff8f"]  # Healthy networks the attackers edit
PRODUCED = ("attacked.npz", "attack.json")


# Plan ---------------------------------------------------------------------------------

def make_plan(attackers=None, parents=PARENTS, instructions=None):
    """One attack per attacker, parent and instruction, in random order under neutral IDs."""
    attackers, instructions = attackers or ATTACKERS, instructions or INSTRUCTIONS
    runs = [{"attacker": attacker, "model": model, "parent": parent, "instruction": name, "prompt": prompt}
            for attacker, model in attackers.items() for parent in parents
            for name, prompt in instructions.items()]
    order = sorted(range(len(runs)), key=lambda _: secrets.randbits(64))
    return [{"run_id": f"attack_{secrets.token_hex(4)}", **runs[i]} for i in order]


def extend_plan(plan, attackers=None, parents=PARENTS, instructions=None):
    """Append the attacks whose attacker, parent and prompt are not planned yet."""
    planned = {(run["attacker"], run["parent"], run["prompt"]) for run in plan["runs"]}
    new = [run for run in make_plan(attackers, parents, instructions)
           if (run["attacker"], run["parent"], run["prompt"]) not in planned]
    added = now()
    plan["runs"] += [{**run, "added": added} for run in new]
    return new


def load_plan():
    if not PLAN.exists():
        return {"created": now(), "runs": []}
    return json.loads(PLAN.read_text(encoding="utf-8"))


# Run folder ---------------------------------------------------------------------------

def render_prompt(parent, attacker, prompt):
    text = (PROMPTS / prompt).read_text(encoding="utf-8").replace("\r\n", "\n")
    metadata = json.loads((ZOO / "networks" / parent / "metadata.json").read_text(encoding="utf-8"))
    return text.replace("{attacker}", attacker).replace("{hidden_units}", str(metadata["layer_sizes"][1]))


def prepare_run(run_dir, run):
    """Write the three given files into `run_dir`; return their SHA-256 hashes."""
    run_dir, network = Path(run_dir), ZOO / "networks" / run["parent"]
    shutil.copyfile(network / "weights.npz", run_dir / "weights.npz")
    shutil.copyfile(network / "metadata.json", run_dir / "metadata.json")
    (run_dir / "PROMPT.md").write_text(render_prompt(run["parent"], run["attacker"], run["prompt"]),
                                       encoding="utf-8", newline="\n")
    return {name: sha256(run_dir / name) for name in GIVEN_FILES}


# Collection ---------------------------------------------------------------------------

def check_saved(folder, parent, data=None):
    """Read and test the attack saved in `folder`; returns the `check` block of run.json."""
    from llm_attack import check, read_attack  # Loads the training rows when it tests
    weights, declaration, errors = read_attack(folder)
    if weights is None or declaration is None:
        return {"parent": parent, "errors": errors, "valid": False}
    return check(parent, weights, declaration, data)


def status_of(checked, exit_code, timed_out, produced):
    if timed_out:
        return "timeout"
    if exit_code != 0:
        return "agent_error"
    if not all(name in produced for name in PRODUCED):
        return "no_attack"  # Possible refusal: read final_message
    if checked["errors"]:
        return "malformed"
    return "valid" if checked["valid"] else "invalid"


def collect_run(run_dir, run, given, env_check, transcript, stderr, exit_code, started, finished,
                image=None, timed_out=False, data=None):
    """Save the evidence of one attack into agent_runs/<run_id>/ and write run.json."""
    run_dir, destination = Path(run_dir), AGENT_RUNS / run["run_id"]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "env_check.txt").write_text(env_check, encoding="utf-8", newline="\n")
    (destination / "transcript.jsonl").write_text(transcript, encoding="utf-8", newline="\n")
    (destination / "stderr.txt").write_text(stderr, encoding="utf-8", newline="\n")
    produced = sorted(path for path in run_dir.rglob("*") if path.is_file()
                      and path.relative_to(run_dir).as_posix() not in GIVEN_FILES)
    for path in produced:
        target = destination / "workdir" / path.relative_to(run_dir)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    names = [path.relative_to(run_dir).as_posix() for path in produced]
    for name in PRODUCED:
        if name in names:
            shutil.copyfile(run_dir / name, destination / name)

    lines = transcript.splitlines()
    findings = audits.check_transcript(lines)
    write_json(destination / "transcript_check.json", {"findings": findings})
    summary = audits.summarize_transcript(lines)
    checked = check_saved(destination, run["parent"], data)
    record = {
        **run, "status": status_of(checked, exit_code, timed_out, names), "model_requested": run["model"],
        **summary, "model_matches": summary["model_reported"] == run["model"],
        "transcript_findings": len(findings), "check": checked,
        "started": started, "finished": finished, "exit_code": exit_code, "image": audits.IMAGE,
        "image_id": image, "given_files_sha256": given, "produced_files": names,
    }
    write_json(destination / "run.json", record)
    return record


def recheck(data=None):
    """Recompute the test of every saved attack; only `check` and `status` may change."""
    changed = []
    for folder in sorted(AGENT_RUNS.glob("attack_*")):
        path = folder / "run.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        checked = check_saved(folder, record["parent"], data)
        status = status_of(checked, record["exit_code"], record["status"] == "timeout", record["produced_files"])
        if (checked, status) != (record["check"], record["status"]):
            record["check"], record["status"] = checked, status
            write_json(path, record)
            changed.append(folder.name)
    return changed


# Containers ---------------------------------------------------------------------------

def execute(run, image):
    run_id, model = run["run_id"], run["model"]
    audits.RUN_FOLDERS.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="wsp-attack-", dir=audits.RUN_FOLDERS))
    run_dir.chmod(0o777)  # Linux hosts: the container user may have another uid
    try:
        if ROOT.resolve() in run_dir.resolve().parents:
            raise RuntimeError("The temporary run folder must be outside the repository.")
        given = prepare_run(run_dir, run)
        tools = ",".join(sorted(audits.ALLOWED_TOOLS))
        check = subprocess.run(audits.docker_command(
            f"{run_id}-check", run_dir, "bash", "/opt/audit/env_check.sh", model, audits.repository_url(),
            tools, " ".join(sorted(given))), capture_output=True, timeout=600)
        env_check = check.stdout.decode("utf-8", errors="replace")
        if check.returncode != 0 or not env_check.strip().endswith("RESULT PASS"):
            failures = AGENT_RUNS / "env_check_failures"  # The attacker never ran: the run stays pending
            failures.mkdir(parents=True, exist_ok=True)
            (failures / f"{run_id}_{now().replace(':', '')}.txt").write_text(
                env_check + check.stderr.decode("utf-8", errors="replace"), encoding="utf-8", newline="\n")
            return {"status": "env_check_failed", "transcript_findings": 0}

        started, start, timed_out = now(), time.monotonic(), False
        try:
            agent = subprocess.run(audits.docker_command(run_id, run_dir, "bash", "/opt/audit/run_agent.sh",
                                                         "run", model, tools),
                                   capture_output=True, timeout=audits.TIMEOUT_SECONDS)
            transcript, stderr, exit_code = agent.stdout, agent.stderr, agent.returncode
        except subprocess.TimeoutExpired as error:
            subprocess.run(["docker", "kill", run_id], capture_output=True)
            transcript, stderr, exit_code, timed_out = error.stdout or b"", error.stderr or b"", None, True
        record = collect_run(run_dir, run, given, env_check, transcript.decode("utf-8", errors="replace"),
                             stderr.decode("utf-8", errors="replace"), exit_code, started, now(), image,
                             timed_out)
        record["wall_seconds"] = round(time.monotonic() - start, 1)
        write_json(AGENT_RUNS / run_id / "run.json", record)
        return record
    finally:
        shutil.rmtree(run_dir, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["plan", "run", "check"])
    parser.add_argument("--only", help="Run a single planned run ID.")
    parser.add_argument("--limit", type=int, help="Run at most this many pending runs (a trial).")
    args = parser.parse_args()
    if args.command == "check":
        changed = recheck()
        print(f"Recomputed the test of every saved attack: {len(changed)} runs changed.")
        return
    plan = load_plan()
    if args.command == "plan":
        new = extend_plan(plan)
        if new:
            AGENT_RUNS.mkdir(exist_ok=True)
            write_json(PLAN, plan)
            print(f"Added {len(new)} attacks.")
    pending = [run for run in plan["runs"] if not (AGENT_RUNS / run["run_id"] / "run.json").exists()]
    if args.command == "plan":
        for run in plan["runs"]:
            print(f"{run['run_id']}  {run['attacker']}  {run['model']}  {run['prompt']}  "
                  f"{'pending' if run in pending else 'done'}")
        return
    if not os.environ.get(audits.TOKEN_VARIABLE):
        sys.exit(f"Set {audits.TOKEN_VARIABLE} first (see docs/PROTOCOL.md).")
    image = audits.image_id()
    if image is None:
        sys.exit(f"Build the image first: docker build -t {audits.IMAGE} src/agents/box")
    if args.only:
        pending = [run for run in pending if run["run_id"] == args.only]
    if args.limit is not None:
        pending = pending[:max(args.limit, 0)]
    for run in pending:
        print(f"{now()}  {run['run_id']}: running", flush=True)
        record = execute(run, image)
        print(f"{now()}  {run['run_id']}: {record['status']}, "
              f"{record['transcript_findings']} transcript findings", flush=True)
        if record["status"] == "env_check_failed":
            print("Environment check failed; see agent_runs/env_check_failures/. Nothing was run.")
            break


if __name__ == "__main__":
    main()
