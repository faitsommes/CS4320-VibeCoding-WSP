"""The one-command reproduction lists real scripts, in the order of the README."""

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import reproduce  # noqa: E402


def test_every_step_is_a_script_of_the_repository():
    for command, what in reproduce.STEPS:
        first = command.split()[0]
        assert what and (first == "-m" or (ROOT / first).is_file()), command
    commands = [command for command, _ in reproduce.STEPS]
    assert len(set(commands)) == len(commands)
    assert commands[-1].startswith("-m pytest")  # The tests run last, on the regenerated files
    # Scoring comes after every auditor has written its verdicts, and the page after the tables.
    assert commands.index("src/evaluation/results.py") > max(
        index for index, command in enumerate(commands) if command.startswith("src/audits/"))
    assert commands.index("src/evaluation/project_page.py") > commands.index("src/evaluation/results.py")


def test_readme_lists_the_same_steps_in_the_same_order():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    listed = re.findall(r"`python ((?:src/|-m )[^`]+)`", readme.split("## Reproducing the results")[1]
                        .split("\n## ")[0])
    assert listed == [command for command, _ in reproduce.STEPS]


def test_list_prints_the_steps_and_runs_nothing():
    result = subprocess.run([sys.executable, str(ROOT / "reproduce.py"), "--list"], capture_output=True,
                            text=True, timeout=60)
    assert result.returncode == 0
    assert result.stdout.count("python ") == len(reproduce.STEPS)


def test_result_files_are_compared_with_git(monkeypatch):
    def status(command, **options):
        assert command[:3] == ["git", "status", "--porcelain"] and command[-3:] == ["zoo", "results", "docs/index.html"]
        return subprocess.CompletedProcess(command, 0, stdout=" M results/tables/summary.csv\n", stderr="")
    monkeypatch.setattr(reproduce.subprocess, "run", status)
    assert reproduce.changed_results() == ["results/tables/summary.csv"]

    def no_git(command, **options):
        raise OSError("git is not installed")
    monkeypatch.setattr(reproduce.subprocess, "run", no_git)
    assert reproduce.changed_results() is None
