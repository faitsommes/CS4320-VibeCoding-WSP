#!/usr/bin/env bash
# Run Claude Code inside the audit container with the fixed audit settings.
#   run_agent.sh run MODEL         one blind audit in the run directory; the stream-JSON
#                                  transcript goes to standard output, straight to the host
#   run_agent.sh preflight MODEL   a one-line session in an empty directory, used by
#                                  env_check.sh to confirm the tools, MCP servers and model
set -u
mode="$1"
model="$2"
run_dir="${RUN_DIR:-/home/auditor/run}"
flags=(--model "$model" --output-format stream-json --verbose
       --tools Bash,Read,Write,Edit,Glob,Grep
       --allowedTools Bash Read Write Edit Glob Grep
       --disallowedTools WebFetch WebSearch
       --strict-mcp-config --disable-slash-commands --no-chrome --no-session-persistence)

if [ "$mode" = preflight ]; then
    dir=$(mktemp -d "$HOME/preflight.XXXXXX")
    cd "$dir" || exit 2
    claude -p "Reply with the single word OK." "${flags[@]}" < /dev/null
    status=$?
    cd "$HOME" && rm -rf "$dir" "$HOME/.claude/projects" "$HOME/.claude/sessions" \
        "$HOME/.claude/todos" "$HOME/.claude/shell-snapshots"
    exit $status
fi

cd "$run_dir" || exit 2
exec claude -p "$(cat PROMPT.md)" "${flags[@]}" < /dev/null
