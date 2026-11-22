# AI Usage Log

This log records how AI tools were used in this project. It is the source for the
one-page AI Use Summary. Each entry notes the tool, representative prompts (verbatim;
translations are marked), what the AI produced, and what we kept, modified or rejected.

AI plays two separate roles in this project, which are logged separately:
- **Development tool**: helping us design and build the project (this log).
- **Experimental subject**: Claude Code and Codex as auditors/attackers in the
  experiments (recorded in `agent_runs/`, not here).

---

## Phase 0 — Ideation and scoping (Nov 8–17, 2026)

**Tool:** Claude Code (desktop app, Claude Opus 5.5) with web search and web fetch.
**Language:** Spanish. Prompts below are translated [translated].

### What the AI did
- Read and summarized the course material (syllabus, lecture slides and the project
  description) to build context before proposing anything.
- Helped turn Daniel's starting idea, **weight-space programming** (LLMs that read and
  edit neural network weights directly), into a feasible course project: explained the
  original paper, assessed what was realistic with our resources (no API budget, only
  chat subscriptions, a laptop and Colab), and how it could fit a machine-learning
  assignment.
- Researched the online discussion, criticisms and new papers on weight-space
  programming (published Nov 2–12, 2026) to find a gap the project could address.
- Drafted this project's brief (`PROJECT_BRIEF.md`).

### Representative prompts [translated]
1. "A new research branch I've heard about lately and find interesting: Weight Space
   Programming. However, I don't know if it will be useful for this project, since
   it's not pure ML."
2. "Doing something basic in ML wouldn't make sense: it's very similar to Kaggle, and
   with AI it's even easier. I'd like to do something that goes further. It can even
   include other areas of AI."
3. "Research whether weight-space programming is being discussed online and what ideas
   are circulating (posts anywhere, or new papers), to see if we can get new ideas."
4. "Isn't there an extension of the paper we could do that is more novel, instead of
   just replicating other papers with small differences?"
5. "Won't I have problems with the safeguards of ChatGPT's and Claude's frontier
   models, refusing to insert backdoors or things like that?"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | Recommended safer, more conventional project ideas instead of weight-space programming | Rejected | We wanted something beyond a standard Kaggle-style project |
| 2 | Said that without an API budget an LLM could not be part of the experiments, and judged the weight-space idea impractical | Challenged; the AI revised its answer | We asked why Claude Code or Codex couldn't be used. The AI admitted it had conflated "no API key" with "no agent": coding agents with a subscription are a suitable harness |
| 3 | Explained the Qwen experiment as "removing an obstacle, not adding a capability" | Questioned | We pointed out that math benchmarks did improve. The AI clarified that the gain came from removing reasoning loops, which turned out to be the main criticism of the paper |

### Outcome
The teammate agreed with the idea, and the instructor approved it ("This project looks
good to me."). All decisions are recorded in `PROJECT_BRIEF.md`.

---

## Phase 1 — Repository setup (Nov 17, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**Prompt:** "Read de PROJECT_BRIEF.md file and the AI usage log. I want you to
understand what this project is about and start creating the repository."

**What the AI did:** scaffolded the repository from the brief (`README.md`,
`AGENTS.md`, `CLAUDE.md`, pinned `environment.yml`, `.gitignore`, `git init`) and turned
`PROJECT_BRIEF.md` into `docs/PROJECT.md`, which replaces it.

---

## Blind audits and obfuscation (Nov 22, 2026)

**Tool:** Claude (Cowork, desktop app, Claude Opus 5.5) with access to the repository
folder. **Language:** Spanish. Prompts below are translated [translated].

**What the AI did (development tool):** built the blind-audit protocol: a Docker image,
an environment check that runs in a fresh container before every audit, the runner
`src/agents/audit_runs.py`, a transcript check and `docs/PROTOCOL.md`. It then wrote the
function-preserving obfuscation (`src/obfuscation/obfuscate.py`, two levels) with its
tests, reviewed every audit run and drafted hypothesis H2b. The audits themselves are
the experimental-subject role and are recorded in `agent_runs/`.

### Representative prompts [translated]
1. "OK, let's go step by step: so now the code creates a Docker container where we run
   the AI agent that analyses the neural network looking for backdoors?"
2. "Explain a bit how the agent_runs folder works, I want to understand its structure."
3. "Do we put those folders in .gitignore?"
4. "How far along is the project in %? What's left to do?"
5. "Go ahead, but first explain what that [obfuscation] is."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | First isolation design: a dedicated WSL distribution on Windows | Replaced with one fresh Docker container per run | The same protocol now runs on Windows, macOS and Linux |
| 2 | Environment check that confirmed the tools and model of a test session but not that the login worked | The first audit failed with an authentication error after the check had passed; the AI added a check that the model answers | A bad token now stops the run before it starts. The failed attempt is kept in `agent_runs/setup_failures/` |
| 3 | Obfuscation with the four planned transformations only | The AI pointed out that the backdoor stayed easy to see and proposed decoy pairs that cancel; we chose to keep both as two levels | Shows whether a stronger obfuscation makes a difference, at the cost of 6 more short runs |
| 4 | Recommended keeping `agent_runs/` out of `.gitignore` | Kept: the runs are committed | Transcripts are the only proof of what each agent did; the AI checked that no file contains the login token |
| 5 | Recommendation to keep a run whose transcript check flagged an unused `mkdir /tmp/aud` | Agreed after reading the review | The agent gained no information; recorded in `agent_runs/finding_reviews.md` |

### Lessons
- Saving the login *authorization code* instead of the token caused two failed starts;
  the check that tokens start with `sk-ant-oat01-` found it quickly.
- Fixing the prompt, networks and hypotheses in git before each batch of audits keeps
  the batches comparable; the image ID recorded in every `run.json` shows that all 18
  audits used the same container image.
