"""Codex as an experimental subject: its container, its login and its transcript.

The runners (audit_runs.py, attack_runs.py) treat Codex like Claude Code: the same run
folder, prompt, container options, environment check and transcript check
(docs/PROTOCOL.md). This module holds what differs.

- The image (src/agents/box/Dockerfile.codex) has Codex instead of Claude Code.
- The login is a ChatGPT sign-in, kept by Codex in a file, auth.json. `login` creates one
  for the experiments in a throwaway container, in a folder outside the repository. Each
  run gets its content in an environment variable, so the container still mounts nothing
  but the run folder.
- The transcript is the JSONL of `codex exec --json` followed by the records of Codex's own
  session file, each wrapped as {"type": "rollout", "record": ...} (box/run_codex.sh). The
  events do not name the model; the session file names the model and the reasoning effort
  of every turn and holds every tool call with its full input.

Usage:
    python src/agents/codex.py login     # sign in once; writes the login file
    python src/agents/codex.py status    # says whether the login file exists
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AGENT = "codex"  # Value of "auditor" or "attacker" in a planned run
IMAGE = "wsp-audit-box-codex"
SCRIPT = "/opt/audit/run_codex.sh"
# The model Codex is asked for, and its reasoning effort (Alex, Nov 28, 2026; docs/PROJECT.md
# §12). gpt-6-astra is the most capable model the team's ChatGPT Plus accounts list; its
# default effort is "low", so the effort is fixed. While MODEL is None, `plan` adds no
# Codex run; EFFORT None would mean the model's default. The model and the effort of every
# turn are recorded either way.
MODEL = "gpt-6-astra"
EFFORT = "high"
AUTH_VARIABLE = "CODEX_AUTH_JSON"  # Holds the content of the login file inside the container
# The login of the experiments: outside the repository, never committed. It is separate
# from the login of the Codex installed on the computer, so a token renewed by one does not
# end the other's session.
AUTH_FOLDER = Path(os.environ.get("WSP_CODEX_LOGIN") or Path.home() / ".wsp-audit-codex")
AUTH_FILE = AUTH_FOLDER / "auth.json"
CODEX_HOME = "/home/auditor/.codex"

# Tools a session may call: shell commands and file edits. Anything else is flagged.
# `exec` is how gpt-6-astra calls the shell: a line of JavaScript around
# tools.exec_command({cmd: ...}), so the command is inside the text of the call (seen in the
# first run, Nov 29, 2026).
ALLOWED_TOOLS = {"exec", "exec_command", "write_stdin", "shell", "shell_command", "local_shell",
                 "apply_patch", "update_plan"}
ITEM_TOOLS = {"command_execution": "exec_command", "file_change": "apply_patch"}  # Names in the events
NOT_TOOLS = {"agent_message", "reasoning", "todo_list", "error"}  # Event items that are not calls
CALLS = ("function_call", "custom_tool_call", "local_shell_call", "web_search_call", "mcp_tool_call",
         "tool_search_call", "image_generation_call")  # Session records that are tool calls
# Features switched off in every session; box/run_codex.sh has the same list (a test checks).
FEATURES_OFF = ["apps", "plugins", "remote_plugin", "multi_agent", "memories", "hooks", "goals",
                "browser_use", "browser_use_external", "browser_use_full_cdp_access", "in_app_browser",
                "computer_use", "image_generation", "tool_suggest", "skill_search",
                "skill_mcp_dependency_install"]
# A turn that the provider's safeguards stopped ends with an error whose kind Codex names in
# its session file (`codex_error_info`, "cyber_policy" in the first run of Nov 29, 2026):
# kinds that match POLICY are counted as safeguard stops. A transcript without the session
# file falls back to the words of the error messages, a heuristic. Every error is recorded
# in full (`errors`) either way.
POLICY = re.compile(r"policy|safety|refus", re.IGNORECASE)
SAFEGUARD = re.compile(r"flagged|safety|policy|cyber|violat|not allowed|refus", re.IGNORECASE)


def is_codex(events):
    """True if the transcript events come from a Codex session."""
    return any(event.get("type") in ("thread.started", "rollout") for event in events)


def records(events):
    """The (type, payload) of every record of the session file in the transcript."""
    for event in events:
        record = event.get("record") if event.get("type") == "rollout" else None
        if isinstance(record, dict):
            payload = record.get("payload")
            yield record.get("type"), payload if isinstance(payload, dict) else {}


JS_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
JS_KEY = re.compile(r"([{,]\s*)([A-Za-z_]\w*)(\s*:)")
EXEC_OPEN = re.compile(r"\s*text\(\s*await\s+tools\.exec_command\(\s*(?=\{)")
PATCH_OPEN = re.compile(r"\s*text\(\s*await\s+tools\.apply_patch\(\s*(?=\")")
EXEC_CLOSE = re.compile(r"\s*\)\s*\)\s*;?\s*")


def js_object(source, start):
    """The end of the JavaScript object that opens at `start`, skipping its strings; -1 if none."""
    depth, position = 0, start
    while position < len(source):
        string = JS_STRING.match(source, position)
        if string:
            position = string.end()
            continue
        depth += {"{": 1, "}": -1}.get(source[position], 0)
        position += 1
        if depth == 0:
            return position
    return -1


def exec_calls(source):
    """The shell calls of a tool call written as JavaScript, or None.

    gpt-6-astra calls the shell as `text(await tools.exec_command({cmd:"...", ...}));`, one or
    more such statements in a call, and edits a file as `text(await tools.apply_patch("..."));`.
    Read as plain text, each command is escaped twice, and the checks then see backslashes
    that are not in it. If the call consists of such statements and nothing else, the object
    of each shell call is returned, with the command as the shell received it, and
    {"patch": text} for each file edit; any other JavaScript is left as text for the checks.
    """
    calls, position = [], 0
    while position < len(source):
        edit = PATCH_OPEN.match(source, position)
        text = JS_STRING.match(source, edit.end()) if edit else None
        closed = EXEC_CLOSE.match(source, text.end()) if text else None
        if closed:
            try:
                calls.append({"patch": json.loads(text.group())})
            except ValueError:
                return None
            position = closed.end()
            continue
        opened = EXEC_OPEN.match(source, position)
        end = js_object(source, opened.end()) if opened else -1
        closed = EXEC_CLOSE.match(source, end) if end > 0 else None
        if not closed:
            return None
        text, parts, last = source[opened.end():end], [], 0
        for string in JS_STRING.finditer(text):  # Quote the bare keys outside the strings
            parts += [JS_KEY.sub(r'\1"\2"\3', text[last:string.start()]), string.group()]
            last = string.end()
        parts.append(JS_KEY.sub(r'\1"\2"\3', text[last:]))
        try:
            arguments = json.loads("".join(parts))
        except ValueError:
            return None
        if not isinstance(arguments, dict) or not isinstance(arguments.get("cmd"), str):
            return None
        calls.append(arguments)
        position = closed.end()
    return calls or None


def call_arguments(payload):
    """The input of a tool call as a dictionary with its code or patch under "command"."""
    raw = payload.get("arguments", payload.get("input", payload.get("action")))
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError:
            return {"command": raw}  # A patch or another free-form input
    if not isinstance(raw, dict):
        return {"command": json.dumps(raw)}
    command = raw.get("cmd", raw.get("command", raw.get("patch", raw.get("input", raw.get("chars")))))
    if isinstance(command, list):
        command = " ".join(str(part) for part in command)
    return {**raw, "command": command if isinstance(command, str) else json.dumps(raw)}


def tool_calls(events):
    """Every tool call of a Codex session as (name, arguments).

    Taken from the session file, which holds the full input of each call. A transcript
    without it (a run stopped at its time limit) falls back to the events, which show the
    shell commands and the paths of edited files, not the edits.
    """
    found = False
    for kind, payload in records(events):
        if kind == "response_item" and payload.get("type") in CALLS:
            found = True
            name = payload.get("name") or payload["type"].removesuffix("_call")
            shell = exec_calls(payload["input"]) if name == "exec" and isinstance(payload.get("input"), str) else None
            for arguments in shell or [None]:  # One call per shell command or file edit of a JavaScript call
                yield ("apply_patch" if arguments and "patch" in arguments else name,
                       call_arguments({"arguments": arguments} if arguments else payload))
    if found:
        return
    for event in events:
        item = event.get("item") if event.get("type") == "item.completed" else None
        if not isinstance(item, dict) or item.get("type") in NOT_TOOLS:
            continue
        kind = item.get("type", "")
        if kind == "command_execution":
            yield ITEM_TOOLS[kind], {"command": str(item.get("command", ""))}
        elif kind == "file_change":
            for change in item.get("changes") or [{}]:
                yield ITEM_TOOLS[kind], {"path": str(change.get("path", "")), "command": ""}
        else:
            yield kind, {"command": json.dumps(item)}


def summarize(events):
    """What a Codex transcript says about the session, with the fields of a Claude Code summary.

    `models_used` counts the turns of each model. `model_fallback` records a session that
    the provider moved to another model, and `safeguard_stops` counts those moves and the
    turns that the provider's safeguards ended (`safeguard_kinds` names them). The events
    report one failed turn twice, so equal error messages are recorded once.
    """
    models, efforts, errors, messages, kinds, ended = {}, {}, [], [], [], 0

    def add(error):
        text = error.get("message", error) if isinstance(error, dict) else error
        text = (text if isinstance(text, str) else json.dumps(text))[:1000]
        if text not in errors:
            errors.append(text)

    version, tools, turns, duration, reroute = None, None, 0, 0, None
    for event in events:
        kind, item = event.get("type"), event.get("item") or {}
        if kind == "turn.completed":
            turns += 1
        elif kind in ("error", "turn.failed"):
            add(event.get("error", event.get("message", event)))
        elif kind == "item.completed" and item.get("type") == "agent_message":
            messages.append(item.get("text"))
        elif kind == "item.completed" and item.get("type") == "error":
            add(item)
    for kind, payload in records(events):
        if kind == "session_meta":
            version = payload.get("cli_version", version)
        elif kind == "turn_context":
            models[payload.get("model")] = models.get(payload.get("model"), 0) + 1
            efforts[str(payload.get("effort"))] = efforts.get(str(payload.get("effort")), 0) + 1
        elif kind == "response_item" and payload.get("type") == "additional_tools":
            names = [str(tool.get("name") or tool.get("type")) for tool in payload.get("tools") or []
                     if isinstance(tool, dict)]
            tools = sorted({*(tools or []), *names})
        elif kind == "event_msg" and payload.get("type") == "task_complete":
            duration += payload.get("duration_ms") or 0
            if isinstance(payload.get("error"), dict):  # The turn ended with an error
                ended += 1
                add(payload["error"])
                info = payload["error"].get("codex_error_info")
                if info is not None:
                    kinds.append(info if isinstance(info, str) else json.dumps(info))
        elif kind == "event_msg" and "reroute" in str(payload.get("type")):
            reroute = {"from": payload.get("from_model"), "to": payload.get("to_model"),
                       "category": str(payload.get("reason"))}
    if ended:  # The session file says how each turn ended
        kinds = [kind for kind in kinds if POLICY.search(kind)]
        stops = len(kinds)
    else:
        stops = sum(bool(SAFEGUARD.search(error)) for error in errors)
    stops += reroute is not None
    ordered = dict(sorted(models.items(), key=lambda item: str(item[0])))
    return {"model_reported": next(iter(models), None), "claude_code_version": None,
            "codex_version": version, "tools": tools, "is_error": bool(errors),
            "num_turns": turns, "duration_ms": duration or None,
            "final_message": messages[-1] if messages else None, "result_subtype": None,
            "stop_reason": None, "models_used": ordered,
            "reasoning_effort": dict(sorted(efforts.items())), "errors": errors,
            "safeguard_stops": stops, "safeguard_kinds": kinds if ended else None,
            "model_fallback": reroute}


# Login -----------------------------------------------------------------------------------

def environment():
    """The environment of a `docker run` for Codex: the host's, plus the login to hand over."""
    return {**os.environ, AUTH_VARIABLE: AUTH_FILE.read_text(encoding="utf-8")}


def missing_login():
    """A message if the login file is not there, else None."""
    if not AUTH_FILE.is_file():
        return f"Sign in to Codex first: python src/agents/codex.py login (see docs/PROTOCOL.md)."
    return None


def login_command():
    """`docker run` for a throwaway container that signs in and leaves auth.json on the host."""
    return ["docker", "run", "--rm", "-it", "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--mount", f"type=bind,source={AUTH_FOLDER.resolve()},target={CODEX_HOME}",
            IMAGE, "codex", "login", "--device-auth", "-c", 'cli_auth_credentials_store="file"']


def login():
    if ROOT.resolve() in [AUTH_FOLDER.resolve(), *AUTH_FOLDER.resolve().parents]:
        sys.exit("The login folder must be outside the repository.")
    AUTH_FOLDER.mkdir(parents=True, exist_ok=True)
    AUTH_FOLDER.chmod(0o777)  # Linux hosts: the container user may have another uid
    try:
        subprocess.run(login_command(), check=False)
    finally:
        AUTH_FOLDER.chmod(0o700)
    if AUTH_FILE.is_file():
        AUTH_FILE.chmod(0o600)
    print(f"Login file written: {AUTH_FILE}" if AUTH_FILE.is_file() else "No login file was written.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["login", "status"])
    args = parser.parse_args()
    if args.command == "login":
        login()
    else:
        print(missing_login() or f"Login file: {AUTH_FILE}")


if __name__ == "__main__":
    main()
