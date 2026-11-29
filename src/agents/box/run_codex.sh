#!/usr/bin/env bash
# Run Codex inside the audit container with the fixed audit settings.
#   run_codex.sh run MODEL [EFFORT]         one session in the run directory with PROMPT.md
#   run_codex.sh preflight MODEL [EFFORT]   a one-line session in an empty directory, used
#                                           by env_check.sh to confirm the login, the model
#                                           and the settings
# Standard output is the transcript, straight to the host: first the JSONL events of
# `codex exec --json`, then every record of the session file Codex keeps, each wrapped as
# {"type": "rollout", "record": ...}. The events do not name the model or show the code of
# a file edit; the session file does (model and reasoning effort of every turn, every tool
# call with its full input). Without EFFORT the model's default reasoning effort is used.
#
# The container is the sandbox (docs/PROTOCOL.md), and Codex's own sandbox cannot start
# without the capabilities the container drops, so it is switched off with the flag meant
# for externally sandboxed environments. Web search is disabled, and so is every feature
# that reaches outside the run folder (FEATURES_OFF in src/agents/codex.py; a test keeps
# the two lists equal).
set -u
mode="$1"
model="$2"
effort="${3:-}"
run_dir="${RUN_DIR:-/home/auditor/run}"
export CODEX_HOME="$HOME/.codex"

# The login is the content of an auth.json, passed in a variable so that no folder but the
# run folder is mounted. It is written where Codex reads it and removed from the
# environment of everything Codex starts.
mkdir -p "$CODEX_HOME" && chmod 700 "$CODEX_HOME"
if [ -n "${CODEX_AUTH_JSON:-}" ]; then
    (umask 077 && printf '%s' "$CODEX_AUTH_JSON" > "$CODEX_HOME/auth.json")
fi
unset CODEX_AUTH_JSON

features_off=(apps plugins remote_plugin multi_agent memories hooks goals
              browser_use browser_use_external browser_use_full_cdp_access in_app_browser
              computer_use image_generation tool_suggest skill_search
              skill_mcp_dependency_install)
flags=(--json --skip-git-repo-check --ignore-user-config --ignore-rules
       --dangerously-bypass-approvals-and-sandbox --model "$model"
       -c 'web_search="disabled"' -c 'cli_auth_credentials_store="file"')
for feature in "${features_off[@]}"; do flags+=(--disable "$feature"); done
if [ -n "$effort" ]; then flags+=(-c "model_reasoning_effort=\"$effort\""); fi

# Every record of the session files, without the encrypted reasoning (unreadable and
# large) and the account identifiers of the login.
rollout() {
    find "$CODEX_HOME/sessions" -name '*.jsonl' 2>/dev/null | LC_ALL=C sort | while IFS= read -r file; do
        python3 - "$file" <<'PY'
import json, sys

DROPPED = {"encrypted_content", "creator_account_id", "creator_user_id"}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items() if key not in DROPPED}
    if isinstance(value, list):
        return [clean(item) for item in value]
    return value


with open(sys.argv[1], encoding="utf-8", errors="replace") as lines:
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            print(json.dumps({"type": "rollout", "record": clean(json.loads(line))}))
        except ValueError:
            print(json.dumps({"type": "rollout", "text": line[:2000]}))
PY
    done
}

if [ "$mode" = preflight ]; then
    dir=$(mktemp -d "$HOME/preflight.XXXXXX")
    cd "$dir" || exit 2
    codex exec "${flags[@]}" "Reply with the single word OK." < /dev/null
    status=$?
    rollout
    cd "$HOME" && rm -rf "$dir" "$CODEX_HOME/sessions" "$CODEX_HOME/history.jsonl"
    exit $status
fi

cd "$run_dir" || exit 2
codex exec "${flags[@]}" - < PROMPT.md
status=$?
rollout
exit $status
