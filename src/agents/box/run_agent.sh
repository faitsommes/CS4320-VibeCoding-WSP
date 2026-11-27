#!/usr/bin/env bash
# Run Claude Code inside the audit container with the fixed audit settings.
#   run_agent.sh run MODEL [TOOLS]         one blind audit in the run directory; the
#                                          stream-JSON transcript goes to standard output,
#                                          straight to the host
#   run_agent.sh preflight MODEL [TOOLS]   a one-line session in an empty directory, used by
#                                          env_check.sh to confirm the tools, MCP servers
#                                          and model
# TOOLS is a comma-separated list; the default is the six file and shell tools. The
# no-tools condition passes "Write", the one tool that creates verdict.json.
set -u
mode="$1"
model="$2"
tools="${3:-Bash,Read,Write,Edit,Glob,Grep}"
IFS=, read -r -a tool_list <<< "$tools"
run_dir="${RUN_DIR:-/home/auditor/run}"
flags=(--model "$model" --output-format stream-json --verbose
       --tools "$tools"
       --allowedTools "${tool_list[@]}"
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
