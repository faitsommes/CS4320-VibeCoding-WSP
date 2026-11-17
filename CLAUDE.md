# CLAUDE.md

Shared rules for all AI coding agents live in `AGENTS.md`:

@AGENTS.md

## Claude Code specifics

- This file applies to Claude Code as a **development tool**. Claude Code loads
  `CLAUDE.md` from the working directory and every parent directory, which is exactly
  why subject runs (`claude -p` as auditor or attacker) must start in a temporary
  directory outside this repository tree.
- Subject runs must also not inherit this project's memory or settings. The exact
  invocation and isolation checks will be fixed in `docs/PROTOCOL.md`.
