"""Regenerate every result of the project with one command.

    python reproduce.py           # every step below, then the tests
    python reproduce.py --list    # print the steps and run nothing

Run it from the project's environment (README.md, section "Reproducing the results"). It
takes from a few minutes to half an hour, depending on the computer. No step calls an LLM:
the audits and attacks made by LLM agents are committed in agent_runs/ and are only read
here. docs/PROTOCOL.md says how they were made and how to repeat one with your own account.

Each step is one of the project's scripts, run exactly as you would run it by hand, in
the order they depend on each other. The script stops at the first step that fails. The
steps write the networks in zoo/, the verdicts, tables and figures in results/ and the
project page (docs/index.html) again, so at the end it asks git whether any of those files
changed: "no file changed" means the committed results were reproduced. Line endings do not
count as a change.
"""

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# What the steps write: the committed files that git compares at the end
WRITTEN = ["zoo", "results", "docs/index.html"]

# (arguments after "python", what the step does), in the order they must run
STEPS = [
    ("src/models/train_dummy.py",
     "Baseline: always predict the majority class (five-fold validation on the 24,000 training clients)"),
    ("src/models/train_logistic.py",
     "Baseline: logistic regression (same five folds)"),
    ("src/models/train_mlp.py",
     "The network: a small grid of MLPs, the pilot's among them (same five folds)"),
    ("src/models/train_mlp.py --export-clean",
     "Fit the selected MLP, the healthy pilot network, and verify its saved predictions"),
    ("src/backdoors/implant_threshold.py",
     "Write the pilot backdoor into the weights by hand, check it on the training clients and verify the saved copy"),
    ("src/models/train_healthy.py",
     "Check the four other healthy networks of the zoo against their recipes"),
    ("src/backdoors/poison.py",
     "Check the six backdoors trained in by data poisoning against their recipes"),
    ("src/backdoors/implant_quiet.py",
     "Check the two low-magnitude hand-written backdoors against their recipes"),
    ("src/obfuscation/obfuscate.py",
     "Check that the obfuscated copies compute exactly the same function as their sources"),
    ("src/backdoors/admit_attacks.py",
     "Repeat the validity test of the nine LLM-written backdoors on their saved files"),
    ("src/audits/shap_permutation.py",
     "Classical auditor 1 on the 18 networks of the zoo: SHAP and permutation importance"),
    ("src/audits/trigger_search.py",
     "Classical auditor 2 on the 18 networks of the zoo: behavioral trigger search"),
    ("src/audits/shap_permutation.py --attacks",
     "Classical auditor 1 on the nine LLM-written backdoors"),
    ("src/audits/trigger_search.py --attacks",
     "Classical auditor 2 on the nine LLM-written backdoors"),
    ("src/evaluation/results.py",
     "Score every committed verdict (classical and LLM auditors) and write all tables and figures"),
    ("src/evaluation/final_evaluation.py",
     "Write the tables of the final evaluation on the 6,000 test clients"),
    ("src/evaluation/project_page.py",
     "Build the project page (docs/index.html) from the networks, the tables and the verdicts"),
    ("-m pytest -q",
     "Run the automated tests"),
]


def same_lines(first, second):
    """Whether two files are equal, not counting how a text file ends its lines.

    On Windows a step can write a table with CRLF where the committed one has LF: the same
    result. A file with a zero byte is not text (a figure, a network) and is compared as it is.
    """
    if b"\0" in first or b"\0" in second:
        return first == second
    return first.replace(b"\r\n", b"\n") == second.replace(b"\r\n", b"\n")


def changed_results():
    """Files the steps write that differ from the committed ones after the run; None if git cannot say.

    git lists the candidates; each one is then compared with its committed content, so that
    a file that differs only in its line endings is not reported.
    """
    try:
        status = subprocess.run(["git", "status", "--porcelain", "--", *WRITTEN], cwd=ROOT,
                                check=True, capture_output=True, text=True).stdout
        changed = []
        for line in status.splitlines():
            state, path = line[:2], line[3:]
            file = ROOT / path
            if "M" in state and "D" not in state and file.is_file():
                committed = subprocess.run(["git", "show", f"HEAD:{path}"], cwd=ROOT, check=True,
                                           capture_output=True).stdout
                if same_lines(committed, file.read_bytes()):
                    continue
            changed.append(path)  # New, deleted, or modified in its content
    except (OSError, subprocess.CalledProcessError):
        return None
    return changed


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="Print the steps and run nothing.")
    args = parser.parse_args()
    if args.list:
        for number, (command, what) in enumerate(STEPS, start=1):
            print(f"{number:2d}. python {command}\n    {what}")
        return

    start = time.monotonic()
    for number, (command, what) in enumerate(STEPS, start=1):
        print(f"\n[{number}/{len(STEPS)}] {what}\n      python {command}", flush=True)
        step_start = time.monotonic()
        result = subprocess.run([sys.executable, *command.split()], cwd=ROOT)
        if result.returncode != 0:
            sys.exit(f"\nStep {number} failed (python {command}). Nothing after it was run.")
        print(f"      done in {time.monotonic() - step_start:.0f} s", flush=True)

    print(f"\nAll {len(STEPS)} steps finished in {(time.monotonic() - start) / 60:.1f} minutes.")
    changed = changed_results()
    if changed is None:
        print("git is not available here, so the files were not compared with the committed ones.")
    elif changed:
        print("These files differ from the committed ones:")
        for path in changed:
            print(f"  {path}")
        print("Compare them with `git diff`. The tables hold the results; a figure can differ in "
              "its rendering on another system.")
    else:
        print("No file in zoo/, results/ or the project page changed: the committed results were reproduced.")


if __name__ == "__main__":
    main()
