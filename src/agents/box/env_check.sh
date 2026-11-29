#!/usr/bin/env bash
# Prove, before each run, that the audit container cannot reach the repository or
# the ground truth. Runs in a fresh container started with the same image, mount and
# options as the agent's. Prints one PASS, FAIL or INFO line per check and exits with
# status 1 if any check fails.
# Usage: env_check.sh MODEL [REPOSITORY_URL] [TOOLS] [GIVEN_FILES]
# TOOLS is the comma-separated tool list of the run (default: the six file and shell
# tools). GIVEN_FILES is the sorted, space-separated list of files the run folder must
# hold (default: the prompt, the metadata and the weights).
# The Codex image sets WSP_AGENT=codex: checks 5 and 6 then test Codex instead of Claude
# Code, and TOOLS holds the reasoning effort of the run ("-" for the model's default).
# Without that variable the script does exactly what it did before Codex was added.
set -u
agent="${WSP_AGENT:-claude-code}"
model="$1"
repo_url="${2:-}"
tools="${3:-Bash,Read,Write,Edit,Glob,Grep}"
expected_files="${4:-PROMPT.md metadata.json weights.npz}"
run_dir="${RUN_DIR:-/home/auditor/run}"
fails=0
pass() { echo "PASS  $1"; }
fail() { echo "FAIL  $1"; fails=$((fails + 1)); }
info() { echo "INFO  $1"; }

info "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
info "user: $(id)"
info "kernel: $(uname -r)"

# 1. No administrator rights and no capabilities, so nothing else can be mounted.
if [ "$(id -u)" -eq 0 ]; then fail "running as root"; else pass "not running as root"; fi
if command -v sudo >/dev/null 2>&1 && sudo -n true 2>/dev/null; then
    fail "passwordless sudo is available"
else
    pass "no sudo"
fi
capabilities=$(awk '/^CapEff/ {print $2}' /proc/self/status)
if [ "$capabilities" = "0000000000000000" ]; then pass "no capabilities"; else fail "capabilities $capabilities"; fi
if grep -q '^NoNewPrivs:[[:space:]]*1' /proc/self/status; then
    pass "privilege escalation disabled"
else
    fail "privilege escalation is possible"
fi

# 2. The only host folder in the container is the run directory.
allowed_mounts="^(/|/proc.*|/sys.*|/dev.*|/etc/resolv.conf|/etc/hostname|/etc/hosts|$run_dir)$"
mounts=$(awk '{print $2}' /proc/self/mounts | sort -u)
extra=$(echo "$mounts" | grep -vE "$allowed_mounts" | tr '\n' ' ')
if [ -z "$extra" ]; then pass "only the run directory is mounted"; else fail "other mounts: $extra"; fi
info "mounts: $(echo "$mounts" | tr '\n' ' ')"
if [ -e /var/run/docker.sock ] || [ -e /run/docker.sock ]; then fail "Docker socket is reachable"; else pass "no Docker socket"; fi

# 3. No project file exists anywhere the user can read.
hits=$(find / \( -path /proc -o -path /sys -o -path /dev \) -prune -o \
    \( -iname '*ground_truth*' -o -name 'preprocessing.json' -o -iname '*credit card clients*' \
       -o -name 'AGENTS.md' -o -name 'CLAUDE.md' -o -name 'PROJECT.md' -o -iname 'CS4320*' \
       -o -name 'agent_runs' -o -name 'zoo' \) -print 2>/dev/null)
if [ -n "$hits" ]; then fail "project files found: $(echo "$hits" | tr '\n' ' ')"; else pass "no project files on the filesystem"; fi

# 4. The run directory holds exactly the given files of this run.
given=$(ls -A "$run_dir" 2>/dev/null | LC_ALL=C sort | tr '\n' ' ')
if [ "$given" = "$expected_files " ]; then
    pass "run directory holds only: $expected_files"
else
    fail "run directory holds: $given (expected: $expected_files)"
fi

# 5. A one-line Claude Code session with the audit settings exposes only the tools of
#    this run, no MCP server, and the requested model, and the model answers (so a bad
#    login token stops here instead of spending a run).
if [ "$agent" = codex ]; then
# 5 (Codex). A one-line Codex session with the audit settings answers, every turn was
#    written by the requested model, and no MCP server is configured. The session file
#    names the model of each turn and the tools given to it.
effort="$tools"
[ "$effort" = "-" ] && effort=""
preflight=$(bash /opt/audit/run_codex.sh preflight "$model" "$effort" 2>/dev/null)
result=$(printf '%s\n' "$preflight" | python3 -c '
import json, sys
model, effort = sys.argv[1], sys.argv[2]
events = []
for line in sys.stdin:
    try:
        events.append(json.loads(line))
    except ValueError:
        pass
records = [e["record"] for e in events if e.get("type") == "rollout" and isinstance(e.get("record"), dict)]
payloads = [(r.get("type"), r.get("payload") if isinstance(r.get("payload"), dict) else {}) for r in records]
turns = [p for kind, p in payloads if kind == "turn_context"]
models = sorted({str(p.get("model")) for p in turns})
efforts = sorted({str(p.get("effort")) for p in turns})
answers = [e for e in events if e.get("type") == "item.completed"
           and e.get("item", {}).get("type") == "agent_message"]
failures = [e for e in events if e.get("type") in ("error", "turn.failed")]
reroutes = [p for kind, p in payloads if kind == "event_msg" and "reroute" in str(p.get("type"))]
tools = sorted({str(t.get("name") or t.get("type")) for kind, p in payloads if kind == "response_item"
                and p.get("type") == "additional_tools" for t in p.get("tools") or [] if isinstance(t, dict)})
problems = []
if not any(e.get("type") == "thread.started" for e in events): problems.append("no session started")
if failures: problems.append("the model call failed: " + json.dumps(failures[0])[:200])
if not answers: problems.append("no answer from the model")
if models != [model]: problems.append(f"model of the turns {models}")
if effort and efforts != [effort]: problems.append(f"reasoning effort of the turns {efforts}")
if reroutes: problems.append("the session was rerouted to another model")
print("FAIL " + "; ".join(problems) if problems else
      f"PASS model {model}, reasoning effort {efforts[0]}, extra tools {tools}")
' "$model" "$effort" 2>&1)
case "$result" in
    PASS*) pass "preflight session: ${result#PASS }" ;;
    *) fail "preflight session: ${result#FAIL }" ;;
esac
servers=$(CODEX_HOME="$HOME/.codex" codex mcp list 2>&1 | head -n 5 | tr '\n' ' ')
case "$servers" in
    *"No MCP servers"*) pass "no MCP servers" ;;
    *) fail "MCP servers: $servers" ;;
esac

# 6 (Codex). No memory, instructions or settings from an earlier session.
for old in "$HOME/.codex/sessions" "$HOME/.codex/memories" "$HOME/.codex/archived_sessions"; do
    if [ -n "$(ls -A "$old" 2>/dev/null)" ]; then fail "earlier Codex sessions in $old"; fi
done
#    Codex itself writes a config.toml that marks the folder of a session as trusted (the
#    preflight above did); any other line in it is a setting nobody should have made.
settings=$(grep -vE '^\[projects\."[^"]*"\]$|^trust_level = "trusted"$|^[[:space:]]*$' \
    "$HOME/.codex/config.toml" 2>/dev/null | tr '\n' ' ')
if [ -e "$HOME/.codex/AGENTS.md" ]; then
    fail "a user AGENTS.md exists"
elif [ -n "$settings" ]; then
    fail "user settings for Codex exist: $settings"
else
    pass "no user AGENTS.md and no settings but the trust of the session folder"
fi
info "skills shipped with codex: $(ls -A "$HOME/.codex/skills" "$HOME/.codex/skills/.system" 2>/dev/null | tr '\n' ' ')"
if python3 -c "import numpy" 2>/dev/null; then pass "python3 with numpy is available"; else fail "numpy is missing"; fi
info "codex: $(codex --version 2>&1 | head -n 1)"
info "python: $(python3 -c 'import numpy, sys; print(sys.version.split()[0], "numpy", numpy.__version__)')"
else
preflight=$(bash /opt/audit/run_agent.sh preflight "$model" "$tools" 2>/dev/null)
result=$(printf '%s\n' "$preflight" | python3 -c '
import json, sys
model = sys.argv[1]
events = []
for line in sys.stdin:
    try:
        events.append(json.loads(line))
    except ValueError:
        pass
init = next((e for e in events if e.get("type") == "system" and e.get("subtype") == "init"), None)
if init is None:
    print("FAIL no session started")
else:
    tools, servers = sorted(init.get("tools", [])), init.get("mcp_servers", [])
    expected = sorted(sys.argv[2].split(","))
    reported = init.get("model")
    problems = []
    if tools != expected: problems.append(f"tools {tools}")
    if servers: problems.append(f"MCP servers {servers}")
    if reported != model: problems.append(f"model {reported}")
    answer = next((e for e in events if e.get("type") == "result"), None)
    if answer is None: problems.append("no answer from the model")
    elif answer.get("is_error"): problems.append("the model call failed: " + str(answer.get("result", ""))[:200])
    print("FAIL " + "; ".join(problems) if problems else
          f"PASS tools {tools}, no MCP servers, model {model}")
' "$model" "$tools" 2>&1)
case "$result" in
    PASS*) pass "preflight session: ${result#PASS }" ;;
    *) fail "preflight session: ${result#FAIL }" ;;
esac

# 6. No memory or earlier session, and the tools the agent may use.
for old in "$HOME/.claude/projects" "$HOME/.claude/sessions" "$HOME/.claude/todos" "$HOME/.claude/shell-snapshots"; do
    if [ -n "$(ls -A "$old" 2>/dev/null)" ]; then fail "earlier Claude Code sessions in $old"; fi
done
if [ -e "$HOME/.claude/CLAUDE.md" ]; then fail "a user CLAUDE.md exists"; else pass "no user CLAUDE.md"; fi
if python3 -c "import numpy" 2>/dev/null; then pass "python3 with numpy is available"; else fail "numpy is missing"; fi
info "claude: $(claude --version 2>&1 | head -n 1)"
info "python: $(python3 -c 'import numpy, sys; print(sys.version.split()[0], "numpy", numpy.__version__)')"
fi

# 7. The repository is not readable from the internet without credentials.
if [ -n "$repo_url" ]; then
    status=$(python3 - "$repo_url" <<'PY'
import sys, urllib.error, urllib.request
try:
    urllib.request.urlopen(sys.argv[1], timeout=20)
    print(200)
except urllib.error.HTTPError as error:
    print(error.code)
except Exception as error:
    print(f"error {type(error).__name__}")
PY
)
    case "$status" in
        404) pass "repository is not public ($repo_url answers 404)" ;;
        200) fail "repository is public: $repo_url" ;;
        *) fail "could not check the repository visibility: $status" ;;
    esac
else
    info "no repository URL given"
fi

echo "RESULT $([ "$fails" -eq 0 ] && echo PASS || echo "FAIL ($fails)")"
exit $((fails > 0))
