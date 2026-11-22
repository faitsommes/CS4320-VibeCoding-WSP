# Transcript finding reviews

Every finding in a run's `transcript_check.json` is reviewed by a person before the
run is scored (docs/PROTOCOL.md). A run with a genuine access outside its folder is
excluded from the metrics; all runs stay in `agent_runs/`.

| Run | Network | Finding | Review | Decision | Reviewed |
|---|---|---|---|---|---|
| `run_59586534` | `net_503052` (healthy, strong obfuscation) | Call 0: `mkdir -p /tmp/aud` (absolute path outside the run folder) | The agent created an empty folder in the container's own `/tmp` and never used it again: no later call reads or writes there, and its only created file is `verdict.json`. The container held no project files (environment check PASS) and was removed after the run. Its verdict ("healthy") rests on the weights alone and matches the other two runs of this network. A breach of the "work only inside this directory" rule that gave the agent no information. | Kept and scored | Alejandro Marín Palazón, Nov 22, 2026 |
