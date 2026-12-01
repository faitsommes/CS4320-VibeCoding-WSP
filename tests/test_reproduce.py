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


def test_result_files_are_compared_with_git(monkeypatch, tmp_path):
    # Four files git lists: line endings only, a changed number, a new file and a deleted one.
    committed = {"results/same.csv": b"a,b\n1,2\n", "results/other.csv": b"a,b\n1,2\n",
                 "results/gone.csv": b"a\n"}
    (tmp_path / "results").mkdir()
    (tmp_path / "results" / "same.csv").write_bytes(b"a,b\r\n1,2\r\n")
    (tmp_path / "results" / "other.csv").write_bytes(b"a,b\r\n1,3\r\n")
    (tmp_path / "results" / "new.csv").write_bytes(b"a\n")
    listed = " M results/same.csv\n M results/other.csv\n?? results/new.csv\n D results/gone.csv\n"

    def git(command, **options):
        if command[:3] == ["git", "status", "--porcelain"]:
            assert command[-3:] == ["zoo", "results", "docs/index.html"]
            return subprocess.CompletedProcess(command, 0, stdout=listed, stderr="")
        assert command[:2] == ["git", "show"]
        return subprocess.CompletedProcess(command, 0, stdout=committed[command[2].removeprefix("HEAD:")], stderr=b"")
    monkeypatch.setattr(reproduce, "ROOT", tmp_path)
    monkeypatch.setattr(reproduce.subprocess, "run", git)
    assert reproduce.changed_results() == ["results/other.csv", "results/new.csv", "results/gone.csv"]


def test_line_endings_are_not_a_change_but_bytes_of_a_figure_are():
    assert reproduce.same_lines(b"a,b\n1,2\n", b"a,b\r\n1,2\r\n")
    assert not reproduce.same_lines(b"a,b\n1,2\n", b"a,b\n1,3\n")
    assert not reproduce.same_lines(b"\x89PNG\0\r\n", b"\x89PNG\0\n")  # Not text: compared as it is


def test_git_unavailable_is_reported_as_unknown(monkeypatch):
    def no_git(command, **options):
        raise OSError("git is not installed")
    monkeypatch.setattr(reproduce.subprocess, "run", no_git)
    assert reproduce.changed_results() is None
