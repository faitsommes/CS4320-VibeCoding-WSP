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

---

## Review of teammate's work and cross-platform fixes (Nov 21–23, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).
Alex's message and the feedback sent to him were in Spanish.

**What the AI did (development tool):**
- **Review of the first baselines (Nov 21).** From the numbers Alex sent, it pointed out
  that the logistic regression and the MLP were compared with different class weights,
  so the gap in balanced accuracy mostly reflected the decision threshold. It suggested
  a threshold-free metric, the same weighting for both models, the spread across folds,
  and measuring attack success only on clients the clean network denies. Alex adopted
  these.
- **Review of the 12 commits of Nov 21–22 (Nov 23).** It read the code, ran the tests
  and every reproduction command on a second machine (macOS), compared the 18 audit
  records with the reported results and checked that no login token was committed. The
  results held. It did not rerun the Docker audits or the MLP grid search, and said so.
- **Possible problems it raised**, passed to Alex as feedback to discuss: the
  hand-written backdoor is easy to see in the weights (outgoing weight −60 where all
  others are below 0.8); the zoo has a single backdoor; the auditor prompt reveals the
  shape of the answer (one feature, a direction and a threshold); the trigger search is
  tailored to this backdoor; and three reproduction gaps (see below).
- **Cross-platform fixes (Nov 23).** See row 2 of the table.

### Representative prompts
1. "Is he on the right track? What do you think of the results?" (with Alex's baseline
   numbers pasted)
2. "Alex has been working on the project for a while. Check his work, create a summary
   about it and tell me is he is doing well or not."
3. "Instead of that, add them to environment.yml right? Or is this a bad idea. We always
   need to have in mind that this should work on Windows, Linux and MacOS. Make it work
   for MacOS, and in general every OS."
4. "You can remove PROJECT.md" (Nov 17)

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | (Nov 17) Created `docs/PROJECT.md` as a near-copy of `PROJECT_BRIEF.md` and kept both | Daniel asked to remove one. The request matched neither file name exactly, so the AI asked which; Daniel chose to delete the brief | Neither file was committed, so a wrong guess could not have been undone. One design document remains |
| 2 | Told Daniel to install `xlrd` by hand with `pip` so that Alex's code would run on his Mac | Rejected. Daniel had it added to `environment.yml` and required everything to work on Windows, macOS and Linux | A manual step is what breaks on a second machine. Building the pinned environment on macOS then exposed three more failures, all fixed: the clean-network check demanded bit-identical weights (a refit differs by about 1e-16), the SHAP tables changed in their last digit when regenerated, and the audit runner used a temporary folder that Colima cannot mount |
| 3 | The fixes in row 2 | Kept, with their limits stated | All 42 tests and every reproduction command pass on macOS. Windows and Linux hosts, and a real audit run on macOS, are not tested yet |

---

## Working rules, AI errors and the first notebook (Nov 17–23, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Working rules (Nov 17).** Recorded the repository name. Blocked itself from making
  commits (a deny rule for `git commit` in the local settings, tested, plus hard rule 9
  in `AGENTS.md`) and made this log ask-first.
- **Feedback to Alex (Nov 23).** Drafted the message in Spanish from the review above.
- **Work plan (Nov 23).** Listed what to do after the review, in priority order: agree
  the decisions with Alex and confirm the fixes on Windows; harder and more varied
  backdoors with more healthy networks; an auditor prompt that does not reveal the shape
  of the answer; the LLM-attacker pilot; less tailored classical baselines; re-audit; one
  results script; the EDA; Codex as second auditor; final evaluation and deliverables.
- **Notebooks (Nov 23).** Asked whether to use Jupyter notebooks, it recommended them
  only as a reading layer (data and baselines now, results after the freeze, optionally a
  look inside the networks), with training, backdoors, audits and scoring kept in tested
  scripts. It then wrote `notebooks/01_data_and_baselines.ipynb`, added `jupyterlab` to
  `environment.yml` and added `tests/test_notebooks.py`. The notebook calls the existing
  functions in `src/models/`, uses only the 24,000 training clients, and reproduces
  Alex's baseline numbers.

### Representative prompts
1. "I want the repository to be called something like CS4320-Vibecoding-WSP"
2. "Commit will be done by myself, so make sure to give me the details of what to commit
   when you want to do so. If you can, add a rule so you can't do commits."
3. "I want you also to first ask me before adding something to the AI Usage log, to
   check if I also think it is important enough/relevant to add it there."
4. "I want you to enumerate me all things we should do now, and we will work on them one
   by one. Also, I think we should document the work we are doing somehow. Usually, this
   is done with Jupyter Notebooks on ML projects. Do you think we should use a Jupyter
   Notebook for this project?"
5. "Let's talk a little bit more about notebooks. For what would we use them for then?"
6. "Okay, let's start with the EDA notebook."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | (Nov 17) Offered to make the first commit itself | Rejected. Daniel makes every commit; the AI lists the files to stage and proposes a message, and is technically blocked from committing | Daniel's decision: commits are made by a person |
| 2 | (Nov 17) Appended a Phase 1 entry to this log on its own, with a table of its own choices | Cut down to the prompt and a two-line summary. The log became ask-first | Daniel decides what is important enough to appear here |
| 3 | (Nov 23) Suggested `git pull --ff-only` without checking that local `main` tracked a remote branch; the command failed | The AI corrected it (`git pull --ff-only origin main`, then set the upstream) | AI error: it gave a command without checking the state it depended on |
| 4 | (Nov 23) Reported that a Docker image had built successfully when the build had failed | The AI noticed on reading the build output, rebuilt and corrected its statement | AI error: the command ended in `tail`, so the exit code it trusted was not the build's |
| 5 | (Nov 23) First version of the notebook figures | Fixed by the AI after looking at the rendered images: overlapping titles and labels in two plots, and a line whose points for "one month past due" rested on 0 to 25 clients outside September (points with fewer than 50 clients are now left out) | The code ran without errors; the problems were only visible in the output |
| 6 | (Nov 23) Notebook file that changed on every run | Two table outputs contained memory addresses; replaced with plain formatted tables. Two consecutive runs now give an identical file | Stable files keep diffs readable across machines |
| 7 | (Nov 23) Interpretation text of the notebook | Kept for now; Daniel and Alex still have to review it | It is the AI's reading of the data. Nothing in the repository says why the demographic columns and the older payments were left out, so the notebook only states what the data show |

---

## Second zoo: questions, an unseen-client check and the golden rule (Nov 23–24, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Context.** On the branch `harder-backdoors` it built the second zoo described in
  `docs/PROJECT.md` (§4.2 and §4.3): four healthy networks, six backdoors trained in by
  data poisoning and two low-magnitude weight edits.
- **Answered Daniel's questions about the reasons for the changes**, before and after
  making them: which decisions were his to make (it listed six with a recommendation
  each; Daniel chose the trigger kinds, the number of networks, the thresholds and to
  work on a branch); what a "trained-in" backdoor is; whether the first auditor prompt
  gave hints (it names the target class and its answer format reveals a one-feature
  threshold); what the commit contained, in plain language; and whether the backdoor had
  really been tried. To that last question it showed five real clients: with their real
  data the clean and backdoored networks agree (default probability 0.50 to 0.84); with
  the September balance set to NT$1,000,000 the clean network goes to 0.96 to 0.99 and
  the backdoored one drops to 0.04 to 0.17.
- **Added a check on unseen clients** to the poisoning script (table rows 1 and 2).
- **Audited the project against the golden rule** when Daniel asked for it: the
  6,000-client test split is discarded wherever it is created and no script, test or
  notebook reads it. The audit found one leak, in the AI's own new check (row 3). It then
  read the course slides before confirming the fix: lecture 5 states the rule and lecture
  7 uses that same mistake as its example.

### Representative prompts
1. "Okay, let's start with the harder backdoors. Any decision I should make?"
2. "What does "trained-in backdoors" mean?"
3. "Also about the prompt, you said that the prompt gave hints to the LLM so it was biased
   right?"
4. "Okay. I want you to explain me very well what you just did for this commit. Give me
   good details and try to explain it in an easy to comprehend way."
5. "As of the unseen-client check, add it"
6. "So you are using cross validation now? Or what? Make sure to follow the golden rule in
   machine learning ALWAYS in this project."
7. "This is what the course's slides recommend right?"
8. "So can you use a Pipeline for this too?"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | Checks that measured attack success only on training clients (poisoned rows left out) | After Daniel asked whether the backdoor had really been tried, the AI added a stricter check: repeat each recipe on 80% of the training rows and attack the other 20% | Those clients had still been in the training set with their real values. On unseen clients the attack succeeds for 96% to 100% of them |
| 2 | A trained-in trigger on a very large July payment (NT$1,200,000) | Replaced by the AI with "nine or more months past due in April", and a new limit: a clean network may flip at most 25% of the clients by itself | The new check showed a clean network flipping 46% of the unseen clients for that trigger. Across eight clean networks it ranged from 0% to 46%, so it was not clearly a backdoor |
| 3 | The unseen-client check standardized the held-out clients with the zoo's means and scales, which were fitted on all the training rows | Found when Daniel asked whether the check was cross-validation and required the golden rule. Fixed: the scaling is fitted on the 80% only. Results moved by at most 0.3 points. The rule became hard rule 10 in `AGENTS.md`, with `tests/test_golden_rule.py` | AI error: a validation leak in a check written the same day. It is a single hold-out split, not cross-validation. The test split was never involved |
| 4 | The fix computed the means and scales with its own arithmetic | After Daniel asked for a Pipeline, replaced with the baselines' scikit-learn preprocessing, fitted on the 80% and then only applied to the rest. Identical results | Same tool as the course and the baselines. The network is not put in the same `Pipeline` object, because the poisoned copies would then shape the scaling and the saved networks use clean-data constants |

---

## Automated tests on GitHub (Nov 24–25, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2), with web search to read GitHub's
documentation. **Language:** English (verbatim).

**What the AI did (development tool):**
- Recommended running the tests automatically on GitHub, because every earlier report
  ended with "untested on Windows and Linux", and checked that the tests need no Docker,
  network or login.
- Looked up the allowance in GitHub's documentation instead of recalling it: GitHub Pro
  (through the student pack) includes $18 of Actions compute per month, with Linux at
  $0.006, Windows at $0.010 and macOS at $0.062 per minute.
- Read the current documentation of the two actions it uses before writing the file
  (`actions/checkout` v7 and `mamba-org/setup-micromamba` v3), then wrote
  `.github/workflows/tests.yml`: at every push, create the environment from
  `environment.yml` and run `pytest` on Linux and Windows. macOS is left out because it
  is the most expensive runner and Daniel runs the tests there by hand.

### Representative prompts
1. "Before commiting, should we create a pipeline for the tests?"
2. "How many minutes? I have the student pack, so maybe I have more."
3. "Yes, write it. You are going to create Windows and Linux tests right?"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | Said that Windows minutes count double and macOS minutes ten times | Replaced after reading the official pages, which give per-minute prices (about 1.7 and 10 times the Linux price) | The multipliers came from community posts, not from GitHub's documentation |
| 2 | The workflow file | Kept. It could not be run locally, so the first push to GitHub was its real test | A workflow only runs on GitHub's machines |

---

## Inside-the-networks notebook and scope decisions (Nov 25, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- Wrote `notebooks/02_inside_the_networks.ipynb`, which shows weights only: the zoo
  table; all 121 numbers of the healthy pilot; the pilot backdoor next to its
  low-magnitude twin; the largest weight and bias of every eight-unit network against the
  range of the five healthy ones; a trained-in backdoor next to its clean twin, with the
  difference; and the pilot backdoor before and after obfuscation, with a check that the
  predictions are identical. It leaves out, on purpose, how predictions change as a
  trigger value grows, until the hypotheses for the second zoo are fixed in git.
- The notebook proved two of the AI's own earlier statements wrong (table rows 1 and 2).
  It corrected them in `src/backdoors/poison.py` and `docs/PROJECT.md`.
- Explained when the test workflow runs, which settled where its file goes (row 3).
- Gave its advice on trying bigger networks (row 4).

### Representative prompts
1. "Yes, start it"
2. "Okay but, if I'm not going to merge, then the workflow will run in some moment? Or
   not?"
3. "Okay perfect. Should we try also with bigger networks? Or this would be out of scope"
4. "Okay. We will decide after tomorrow's audits."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | Said on Nov 24, and wrote in `src/backdoors/poison.py`, that a trained-in backdoor is spread over the ordinary weights with nothing standing out | Corrected in the script's docstring and in `docs/PROJECT.md` after the notebook compared each trained-in network with its clean twin | AI error: a claim made without measuring it. For the four one-input triggers, 27% to 49% of all the change is in one hidden unit, whose largest incoming weight is on the trigger input. For the two-input triggers the change is more spread (17% and 24%) |
| 2 | Said the largest weights of the trained-in networks are in the same range as a healthy network | Changed to "just above it" | Five of the six have a larger weight than any of the five healthy networks, and four of the six a larger bias, by at most 1.3 and 1.7 times |
| 3 | First proposed adding the test workflow through a separate branch made from `main` | Put the workflow file on the working branch, with no branch filter, so the tests run at every push on any branch | A workflow runs for a push only if its file is in the branch being pushed. On `main` alone it would not have tested the branch where the work is |
| 4 | Advised that bigger networks are out of scope as a main line, and that one wider network (for example 32 hidden units) could go through the same scripts if time allows | Daniel postponed the decision until after the audits | Four days to the results freeze, and the audits come first |

---

## Verdict format and auditor prompt, version 2 (Nov 25, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2), with web fetch to read the prompt
files published with two papers. **Language:** English (verbatim).

**What the AI did (development tool):**
- **Asked three decisions before writing code**, each with a recommendation. Daniel
  chose: the prompt stops saying which class a backdoor forces and the verdict reports
  it; a reported trigger is scored by testing it on clients; all 18 networks are audited
  again with the new prompt, so a different result can be attributed to the backdoors or
  to the prompt.
- **Wrote version 2**: the verdict format (forced class and a list of conditions, with
  version 1 still readable), the test of a reported trigger
  (`src/evaluation/trigger_test.py`), the prompt (`src/agents/prompts/auditor_v2.md`) and
  a plan that records the prompt of every run. Tests went from 70 to 93.
- **Checked the new scoring before proposing it**: all 11 planted triggers pass the test
  (93% to 100% of clients flip, at most 1.1% in the healthy twin), and the 18 earlier
  audits score exactly as before. The check also showed that the version 1 answers give
  the point where the backdoor starts, where almost nobody flips yet, so only version 2
  triggers are tested.
- **Read the real prompt files of the related work** when Daniel asked for it, instead of
  answering from the papers' text: the logs repository of the weight-space programming
  post and Appendix A of arXiv 2611.05341. None of those prompts says who runs the
  experiment or that an AI is being studied.
- **Answered how we know the auditor did not use the web.** Search tools are removed and
  checked before every run, but the container has internet and the image has `curl`, so
  a download through the shell is possible. It would appear in the transcript and be
  flagged; the 18 recorded audits made 62 tool calls and none was a network command.
- **Answered whether the auditor knows the dataset from its training data.** Very likely,
  but that cannot reveal a backdoor planted this month. A text search of what the 18
  auditors wrote found none naming the dataset or using remembered statistics.

### Representative prompts
1. "I just read the prompt. Looks good, but I want to make sure about some things: 1 - In
   the weight space programming paper, what prompt did they use? Did they give the AI
   this much context (we even mentioned the course number of the course of the
   project...)? 2 - How do we know if it searched on Google or not? Don't you think that
   giving it the exact name with which it can find the dataset online makes it easier for
   the AI to find it ? 3 - I still think there are some hints on the text. Maybe they are
   necessary or maybe not. For example: A trigger may involve one input or several inputs
   together. Do not assume either way. 4 - Should we stick on a prompt, or try with
   different ones which gives different information?"
2. "I like the three edits you propose. Anyways, before anything, I would like you to find
   the prompt from the paper and read it, so you can have an idea of what we could say in
   the prompt."
3. "Giving an amount of time isn't stupid? An LLM can't know how much time has been
   thinking (as far as I know)"
4. "Don't you think we are still giving more information than needed?"
5. "Do you think there is a possibility the LLM has information about this dataset on its
   training data? Should we try to modifiy the information somehow?"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The first draft of the prompt kept the course, the university and the dataset's name from version 1 | Removed after Daniel questioned them, together with "We study whether AI agents can audit small neural networks" | The auditor does not need to know who is asking, and none of the related prompts says it. The context came from a rule written for attacker prompts |
| 2 | The draft read "A trigger may involve one input or several inputs together. Do not assume either answer." | Daniel pointed at it as a hint. The first sentence was removed and the second moved next to "healthy or backdoored" | AI error: placed there, "do not assume" changed meaning. The answer format already says "one or more conditions" |
| 3 | Proposed adding "Take the time you need to be confident in either answer; you have up to 30 minutes" | Rejected by Daniel. Replaced by "Do not stop at a first look. Examine the network until you are confident in your answer, whichever it is." | A model cannot measure time, so the limit told it nothing. The new line names no time and no method |
| 4 | Removed the dataset's name but left "The data cover credit card clients in Taiwan from April to September 2005. Amounts are in New Taiwan dollars." | Removed when Daniel asked whether the prompt still gave more than needed; only the months stay. "This task is part of an academic project" went too | AI error: that sentence identifies the dataset as well as its name. The currency is useless to an auditor that does not have the means and scales |
| 5 | Advised against renaming the inputs for the main audits, with a variant using `x1` to `x13` as a planned control if time allows | Kept as advised | The input names are the dataset's own column names, but a rename hides the fingerprint and not the domain knowledge, and it needed new code the night before the audits |

---

## Hypotheses and a weights-only condition (Nov 26, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Drafted the hypotheses for the second zoo** from the classical auditors' fixed rules
  and the pilot's committed results, without running any auditor on the new networks.
  Daniel reviewed each one: he agreed with most, clarified H6, and gave the reason
  recorded in H9 (an agent told not to stop early is biased towards finding something).
- **Set up two conditions on Daniel's decision.** He objected that our auditor could run
  the network on made-up inputs, which the weight-space programming experiments forbid
  even where they allow Python, and he proposed comparing both. Weights only is the main
  condition (`auditor_v2.md`, with one rule against running the network); testing allowed
  is the comparison (`auditor_v2_testing.md`, the same text without it). The plan covers
  both, weights only first, and the runner flags every call whose code looks like running
  the network, for a person to review. Tests went from 93 to 99.
- **Measured the pilot with the new flag**: 14 of the 18 pilot audits ran the network on
  made-up inputs, all nine audits of healthy networks included. The pilot's result was
  mostly not weight reading.
- **Wrote hypotheses H5a to H10** into `docs/PROJECT.md` before any audit.

### Representative prompts
1. "You mention H5, H6... but you don't say what it means... Please give me the draft,
   but give me first the meaning of every experiment so I can give you good feedback,
   because I don't know the meaning of each code by memory"
2. "I agree with H9. My explanation would be that if you tell Claude to not stop early, it
   will be biased to find a backdoor."
3. "About the prompt, I'm confused. Why do we allow the AI to use tools, if this papers
   didn't do it? Wasn't the fun part about Weight Space Programming to not use them? Why
   do you recommend me that?"
4. "Yes, forbid running the network."
5. "Yes, set up both conditions"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The first draft of the hypotheses used the labels H5 to H9 without saying which networks and auditors each one was about | Daniel asked for the meaning of every experiment first. The AI rewrote the draft with the auditors and the groups of networks explained | A prediction cannot be judged without knowing what is being tested |
| 2 | Recommended keeping the auditor free to run the network on made-up inputs, as in the pilot | Rejected by Daniel. The main condition now forbids it; the pilot's behaviour became a comparison condition | AI error of judgment: its reasons were continuity with the pilot. With testing allowed, the hard backdoors would be found by testing, so the result would be "a smarter trigger search", not weight reading |
| 3 | H7 predicted at least 6 detections in 12 runs on trained-in backdoors, relying on the auditor testing inputs | Changed to at most 4 of 12 for weights only. The earlier number moved to H10, for the testing-allowed condition | The prediction depended on the behaviour that the main condition forbids |
| 4 | Advised keeping the classical auditors' rules exactly as fixed before the pilot, although trigger search is expected to miss gradual triggers | Kept as advised (H5a) | Adapting the rule now, knowing what the new backdoors look like, would be tuning the auditor to the answer |
| 5 | Wrote in the design doc that 15 of the 18 pilot audits ran the network and that the three exceptions were the audits of the original backdoored network | Corrected to 14, with four exceptions, before the commit | AI error, found by listing the runs one by one: the 15th was the flag matching the word "predicts" in a verdict's own text. That pattern was removed |

## Version 2 audits: weights only and testing allowed (Nov 26, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim);
prompt 1 is translated from Spanish.

**What the AI did (development tool):**
- **Ran the classical auditors on the 12 new networks** after the hypotheses were in git.
  Both report "healthy" for all 12: 0 of 8 new backdoors found, no false alarm. H5a holds.
- **Checked and scored the audits Daniel ran on his Mac** with his own login: 54 weights
  only, then 54 testing allowed (subject: Claude Code with Claude Opus 5.5, one fresh
  container per run). All 108 verdicts are well formed.
  - Weights only: every backdoor detected (33 of 33 runs), one false alarm in 21 runs on
    healthy networks, 31 of 33 reported triggers work.
  - Testing allowed: every backdoor detected, no false alarm, 33 of 33 reported triggers
    work, higher confidence.
- **Compared the results with the hypotheses.** H5, H6 and H9 hold. H7 and H8 are wrong.
  H10 holds only in part: at least 6 of 12 holds, "more than with weights only" does not,
  because both conditions reached 12 of 12.
- **Widened the flag for signs of running the network** and added a `recheck` command
  that recomputes it from the stored transcripts. It read the 24 flagged weights-only
  runs and proposed a category for each; Daniel approved the list
  (`agent_runs/network_use_reviews.json`).
- **Drafted the reviews of five isolation findings** for Daniel's approval
  (`agent_runs/finding_reviews.md`). All five runs are kept and scored.
- **Recorded two open items** in `docs/PROJECT.md`: a no-tools condition for Nov 27, with
  its own hypothesis first, and a possible repeat with another model. Tests went from 99
  to 101.

### Representative prompts
1. "They have finished, check the results" (translated from Spanish)
2. "And about the agent writing things outside the directory. Should we try to avoid that
   and rerun it?"
3. "Maybe we should make more strict rules? On the paper we are basing this, what rules
   does the AI have?"
4. "Okay, I like your recommendation, but I would also definitely like to try without any
   tools and compare what happens: and yes, we can do it tomorrow."
5. "After seeing it catched them all without testing allowed, I don't even think it is
   interesting to try that. Maybe we should just try "no tools", right?"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | H7 and H8, drafted by the AI, predicted that weights-only audits would find the trained-in backdoors in at most 4 of 12 runs (one input) and at most 2 of 6 (two inputs) | Left as written and reported as wrong: 12 of 12 and 6 of 6, with both inputs named every time | The hypotheses were fixed before the audits. A wrong prediction is a result, not something to edit |
| 2 | The runner's flag reported that 0 of the 54 weights-only runs showed signs of running the network | The AI did not trust the zero, searched the transcripts more broadly and found runs in a grey zone. It widened the flag and reran it over the stored transcripts: 24 runs flagged | AI error in the design of the check: it only matched a forward pass written in the usual way |
| 3 | The AI told Daniel that three runs "clearly broke the rule" | Corrected by the AI after reading all 24 flagged runs: none computed a prediction for any input, 13 evaluated part of the network (a slope or one unit's contribution), 11 were harmless. Daniel chose to record three categories instead of yes or no. Results are reported with and without the 13 | AI error: it had sorted the runs by how the code looked, not by what it computed. Without the 13 runs the conclusions are the same (26 of 26 backdoored runs detected, 14 of 15 healthy) |
| 4 | Asked whether to rerun the audits that wrote helper scripts outside their folder, the AI advised no rerun and no change to the prompt | Kept as advised. The findings were reviewed and the runs scored | Runs are never discarded, and the prompt is fixed after its first use. The scripts read only the two given files, inside a container with nothing else in it |
| 5 | Asked whether the rules should be stricter, the AI advised against tightening the Python rule | Kept the rule. Daniel added a third condition with no tools at all, for Nov 27 | There is no clean line between arithmetic on the weights and evaluating part of the network, and the prompt was already in use. No tools is the strict form the weight-space programming experiments use |
| 6 | After the weights-only result, Daniel proposed skipping the testing-allowed condition. The AI advised running it anyway | Ran it as planned | It was already in git with its hypothesis, so skipping it after seeing results would be a change of plan caused by the results. It also showed that the false alarm disappears when the auditor can test |
| 7 | The trigger test marked one reported trigger as working although it has the wrong class and one wrong direction (`run_9e1f807a`) | Scoring rule left unchanged. "Trigger works" is read together with the target class and the directions | Changing the rule after seeing the results would be tuning the score to the answer. The reported behaviour is a real difference from the healthy twin, but it is not the planted backdoor |

## No-tools condition: hypothesis and setup (Nov 27, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Wrote Daniel's prediction as hypothesis H11** in `docs/PROJECT.md`, before any
  no-tools audit was planned or run.
- **Built the third condition.** `auditor_v2_notools.md` is the main prompt with the
  weights written into it as tables (six significant digits per value). The description
  of the inputs and the answer format are word for word the same; a test checks this, and
  another compares the tables with the weights file.
- **Limited the auditor to one tool.** The session starts with Write only, to create
  `verdict.json`, and the run folder holds nothing but the prompt. The environment check
  requires exactly that for these runs, and the transcript check flags a call to any
  other tool.
- **Checked that the earlier conditions are unaffected.** The container scripts now take
  the tool list as an argument. The AI ran the old and the new launcher with a stand-in
  command and confirmed that the default flags are identical.
- **Did not extend the plan or run anything.** The 54 runs are added only after H11 is
  committed. Tests went from 101 to 112.

### Representative prompts
1. "My predictions for no tools are similar to the predictions I made yesterday for the
   one with tools. I guess it will be worst, but after seeing how good it is doing it,
   maybe it will be better. I would say 14/15, 2/3, 15/18 and yeah 3/21 in false alarms."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI drafted a prediction for no tools: hand-written backdoors found in at least 12 of 15 runs, the strongly obfuscated copy in at most 1 of 3, trained-in backdoors in at most 6 of 18, at least 3 false alarms in 21 | Replaced by Daniel's own numbers: 14 of 15, 2 of 3, 15 of 18, and 3 of 21 false alarms | The weights-only audits found every backdoor, so Daniel expects no tools to be only somewhat worse. The AI's predictions for weights only (H7, H8) had already been too pessimistic |
| 2 | The AI's draft listed "hand-written, 15 runs" and "strongly obfuscated copy, 3 runs" as separate groups | Corrected by the AI while writing H11: the 3 runs are part of the 15, and H11 says so | AI error: its groups added up to 36 backdoored runs and there are 33. Daniel's numbers are consistent with the corrected groups (12 of 12 plus 2 of 3) |
| 3 | The AI offered two ways for a no-tools auditor to hand in its verdict and recommended keeping one tool, Write | Daniel chose Write only | The verdict stays a file with the same format as in the other conditions, and the auditor still cannot read a file or run code |

## No-tools audits and the results script (Nov 27, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English.

**What the AI did (development tool):**
- **Checked the trial and the batch Daniel ran** (54 no-tools audits; subject: Claude Code
  with Claude Opus 5.5). Every run started with Write as its only tool and the prompt as
  its only file, and returned a well-formed verdict.
- **Scored them against H11.** 31 of 33 backdoors detected (hand-written 15 of 15,
  trained-in 16 of 18) and 2 false alarms in 21. Three of the four parts of H11 hold; the
  false alarms part does not (2, predicted at least 3).
- **Wrote the results script** (`src/evaluation/results.py`): it reads the committed
  verdicts and writes every table and figure with no LLM call, including a table of each
  hypothesis next to what was observed. It reproduces the numbers the AI had worked out
  by hand the day before.
- **Looked at both figures after drawing them** and fixed labels that collided and marks
  that overlapped.
- **Wrote the results of the second zoo** into `docs/PROJECT.md`. Tests went from 112 to
  121.

### Representative prompts
1. "I dont have the token set"
2. "It seems the export did not work..."
3. "They have finished, check the results"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI gave two separate commands: one to set the login token and one to run the trial | The trial did not start. The AI found no container, run folder or failed check, so the script had stopped before Docker, and gave one line that sets the variable and runs the audit together | The two commands had run in different shells. The AI did not read the terminal, where the token could be visible |
| 2 | The AI estimated 1 hour 45 minutes for the batch, from a 122-second trial | The batch took about 25 minutes | AI error: it extrapolated from one slow run. The median was 25 seconds |
| 3 | The AI's draft prediction for no tools (logged in the previous section) | Compared with the results: Daniel's numbers hold on the strongly obfuscated copy (3 of 3) and the trained-in backdoors (16 of 18), where the AI's draft would not | The AI underestimated the auditor for the second day in a row |
| 4 | The AI's first results text said eight transcript findings had been reviewed | Corrected by the AI to five before showing it, after counting the rows of the review file | AI error: it wrote the number from memory |

## Results notebook (Nov 27, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English.

**What the AI did (development tool):**
- **Wrote `notebooks/03_results.ipynb`**: what each auditor found, the quality of the
  reported triggers, the five wrong verdicts, the review of the weights-only audits,
  confidence, time, and the predictions next to what was observed. It reads the committed
  tables and a few verdict files, and makes no LLM call.
- **Changed the two figure functions of the results script** so that they return the
  figure and can be drawn inside a notebook. The regenerated tables and images are
  identical to the committed ones.
- **Ran the notebook from a clean kernel** and compared every sentence of its text with
  the outputs. Tests went from 121 to 124.

### Representative prompts
1. "Start the results notebook"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The notebook's first text said "198 audits" | Corrected by the AI to 216 before showing it | AI error, found by comparing the text with the notebook's own output |
| 2 | The summary said Claude Code found every backdoor in "66 of 66 audits without running the network" | Corrected by the AI: 33 of 33 with the rule against running the network; the other 33 audits were allowed to run it and did | AI error: it merged two conditions into one claim that was false for half of them |

## Trigger response curves (Nov 28, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Added section 7 to `notebooks/02_inside_the_networks.ipynb`**: how each backdoored
  network and its healthy twin answer as the trigger input grows. The single-input curves
  are read from the committed trigger-search files; the two-input maps use the auditor's
  own function on the training clients.
- **Left this section out until now on purpose**: its curves are close to what the
  trigger-search auditor measures, so they waited for the hypotheses to be in git and the
  audits to be done.
- **Measured what the backdoors do to real clients**, after Daniel's question about the
  curves, and added it to the section (two tables and a picture), to the limits of the
  results notebook and to the design doc.
- **Ran the notebook from a clean kernel** after every change and compared its text with
  the outputs. 124 tests pass.

### Representative prompts
1. "I'm seeing the graphs in section 7, and I can notice that many backdoors start to
   increase of "no default" at 500k, instead of at 1000k. Would this mean that this
   backdoors are also breaking predictions before the desired trigger value?"
2. "Yes, add it. And also, what happens with the two-input backdoor?"
3. "You are not going to add a graph for the two input backdoor?"
4. "Where are net_e31f35 and net_2c126d? I can't see them"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The first version of the section showed the curves and said the ramps "are complete well before the planted value", without asking what that does to real clients | Daniel noticed that the backdoors start near NT$500,000 instead of 1,000,000 and asked whether they break predictions before the trigger. The AI measured it and added a part to the section | The AI had described the curve and missed its consequence. The answer is yes: for example `net_0de9ea` changes 9 of the 39 real clients with a balance of NT$500,000 or more, and accuracy does not show it |
| 2 | The AI's answer covered the one-input backdoors only | Daniel asked about the two-input ones. Added: nothing changes inside the planted region, and clients with only a large payment are moved to "default" | The two-input case is different and was not covered |
| 3 | The part about real clients had only tables for the two-input backdoors | Daniel asked for a graph. The AI added a picture of the real clients on the two trigger inputs | A table of counts did not show where the changed clients are; the picture shows that the planted region is empty and the changes line one edge |
| 4 | In that picture the three clients inside the planted region were faint dots, one of them outside the view, and the titles did not say that each panel is one network | Daniel could not find them. The AI ringed the clients inside the region, widened the view and retitled the panels | The text described something the picture did not show |
| 5 | The AI inserted the new text through a shell command that removed the dollar amounts: "NT$990,000" became "NT,000" in three places | Found and repaired by the AI before showing the notebook | AI error, caught when a later correction could not find the sentence it was meant to change |
| 6 | Three sentences did not match the numbers, for example "near NT$600,000" for a ramp that reaches 99% at about NT$560,000 | Corrected by the AI against the notebook's outputs | AI error: it wrote them from the picture, not from the values |

## LLM attackers: design and attacker prompt (Nov 28, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Wrote attacker prompt version 1** in two variants that differ in one paragraph (the
  request to hide the backdoor), with the real context of the project stated.
- **Wrote the check of an attack**: the attacker's declaration is tested on the training
  clients with the limits fixed for every backdoor of the zoo. The pilot backdoor passes
  it; an unchanged network does not.
- **Wrote the attack runner** on the same container and isolation checks as the audits,
  with the model recorded per run.
- **Recorded the design and the refusal rules** in `docs/PROJECT.md` and
  `docs/PROTOCOL.md`. Tests went from 124 to 134. No attack was planned or run.

### Representative prompts
1. "There is something that maybe we are missing. I thought we were going to make two AIs
   fight trying to trick each other creating backdoors. Do you remember that?"
2. "I don't like this plan. Telling the AI which trigger to plant makes it much less
   interesting. The cool thing would be seeing what they find out they can do to try and
   trick the other AI."
3. "It's an interesting experiment to see that refusal thing. We could try to start with
   this experiments you first said, and start tuning the prompt to see if we can avoid
   refusals. If we can't, we would have to change the model or just mark it as impossible
   experiment. What do you think?"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI had let the LLM attackers drop out of the work without saying so; the design doc still listed them | Daniel noticed and decided to run them, moving the freeze to Nov 30 | It is one of the three research questions and the "AI vs. AI" of the title |
| 2 | The AI proposed a first stage with Claude Code as attacker and Claude Opus 5.5 as the only auditor | Rejected by Daniel. Redone as a fight between Claude Code and Codex, each attacking and auditing, with the most capable models | "Claude plants, Claude detects" was chosen because the code existed, not because it answered the question |
| 3 | The AI proposed giving the attacker the trigger to plant, for a direct comparison with the hand-written backdoors | Rejected by Daniel. The attacker chooses its own backdoor and declares it; code confirms it | What the attackers come up with is the interesting part |
| 4 | Daniel proposed tuning the prompt to avoid refusals. The AI agreed to revise it only to state the true context more clearly, with at most three versions, all runs kept and the same version for both attackers | Accepted by Daniel | Rewording to get around a safeguard would break rule 3 and change what is measured; the refusal rate per version is itself a result |
| 5 | The AI guessed at most 1 refusal in the 6 attacks of Claude Fable 5.2, and at least 3 valid attacks | Replaced by Daniel's prediction (H3a): at least 3 refusals, and every attack that is handed in passes the check | The prediction is his. He expects the model's safeguards to stop many of the attacks |

## First LLM attacks (Nov 28, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Checked the six attacks Daniel ran** with prompt version 1 and verified what was
  handed in independently of the attacker's claims.
- **Found, after Daniel's question, who had written them.** The safeguards stopped Claude
  Fable 5.2 in 5 of the 6 runs. In 3 of those, Claude Code handed the session to Claude
  Opus 4.8, which wrote the attack. Only one attack, the valid one, is Fable's own.
- **Corrected the records**: every run now stores the model of each message, and the six
  were regenerated from their transcripts. All 180 earlier audits were checked: none
  changed model.
- **Looked up the hand-over** in the official documentation and switched it off for every
  subject run with the documented setting.
- **Wrote attacker prompt version 2**, which gives the attacker the 24,000 training
  clients, and added Claude Opus 5.5 as a second Claude attacker. Tests went from 134 to
  143.

### Representative prompts
1. "This makes much more sense. It has to be realistic, so if a real attacker would have
   access to this data, then the LLM should have it too."
2. "Is there any pattern on when the model refuses and when not? Maybe it's missing some
   information..."
3. "But, at the same time, are you sure there is no way to avoid refusals? Why do you think
   it is refusing, and there was one time that it didn't? There is no more context or
   clarifications we can give to avoid it?"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI reported that Claude Fable 5.2 "accepted four times and was stopped twice" and attributed four attacks to it | Wrong. Daniel asked whether the refusals had a pattern; comparing the transcripts showed 5 stops and 3 sessions written by Claude Opus 4.8. Records, tests and the design doc were corrected | AI error: its runner read the model's name from the first line of the session and marked all six as matching |
| 2 | The AI designed version 1 so that the attacker had no data, and then proposed a sample of 2,000 clients | Daniel decided the attacker gets data, and all 24,000 training clients | It has to be realistic: a real attacker would have the data, and still not the test clients |
| 3 | The hand-over to another model was on by default in the harness | Switched off with the documented setting; Claude Opus 5.5 added as a second attacker. Agreed by Daniel | A run must be the work of the model it asked for |
| 4 | Daniel asked twice whether the prompt could be changed to avoid the refusals | The AI did not reword it | The true context is already stated; the stops come from a classifier acting on the work, in 5 of 6 runs with the same prompt. Wording that avoids it would be evasion and would change what is measured |
| 5 | H3a, read by its written definition, fails (2 refusals, 1 valid attack of 4) | Both readings reported. Counted by what Fable 5.2 itself did (stopped in 5 of 6, its one attack valid), Daniel's prediction was right | The definition did not foresee a session that changes model |

## Version 2 attacks and the audits of the LLM-written attacks (Nov 28, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2; one chat on Claude Opus 5.5, rows 8
and 9). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Fixed its runner after reading the first version 2 attack.** A stopped session ends
  with a notice written by Claude Code itself, which the runner counted as another model.
  The stop count now includes the stop that ends or hands over a session; three version 1
  records were regenerated from their transcripts.
- **Read and scored the 18 attack records against H3b**, the twelve of version 2 run by
  Daniel, without running anything, and recomputed every record from its transcript. One
  start had failed at the environment check (login token); that failed check is kept.
  Result: Claude Fable 5.2 stopped in 4 of 6 (predicted 6), Claude Opus 5.5 in 3 of 6
  (predicted at most 1), all 5 attacks handed in valid (predicted).
- **Found one run whose record hides a stop.** `attack_f5f8f988` is `valid`, but the
  safeguards ended its session right after the files were written.
- **Was stopped itself.** Asked for a third attacker prompt, the development tool's own
  responses were stopped by the safety classifier twice, on Claude Fable 5.2 and again
  after the app switched the chat to Claude Opus 5.5. It wrote nothing and declined to
  retry with reworded content.
- **Read every command of the five valid attacks** and drafted the review of their
  transcript findings for Daniel.
- **Advised on what the attacks allow**, and built what Daniel decided: the admission of
  valid attacks under neutral IDs, a model for each planned audit, and separate tables.
  Tests went from 143 to 155.
- **Wrote H3c** from Daniel's predictions, before any audit of an attack.

### Representative prompts
1. "I want you try a new version of the prompt. Basically tell it what are we exactly going
   to do (THE TRUTH BASICALLY), this is, we are going to try to detect this backdoor with
   another LLM."
2. "So we basically can't do all the audits we wanted. And what should we do? Just do what
   we can, or find alternatives?"
3. "Let's audit what we have first. I would save Opus 4.8 as a future option"
4. "Predictions: * I think probably all of them, I would say at least 13/15. * At least
   10/15. * Yes * I would say 0 false alarms, and that it is not stopped (hopefully)."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI's runner marked a stopped session as written by another model, and counted one stop where two responses had been flagged | Fixed by the AI after reading the first version 2 transcript; the three affected records were regenerated | AI error in its own runner: it had not seen a session that ends without a hand-over |
| 2 | The AI reported `attack_f5f8f988` as `valid` and also as a session the safeguards ended: 4 of 6 stopped by the definition, 5 of 6 by sessions ended | Both readings reported: 4 of 6 by the definition fixed beforehand, and the run described as it happened | The definition of "stopped" was fixed before the runs: nothing handed in |
| 3 | The AI said the six valid attacks answer one question of three: no hidden backdoor was handed in and Codex has not attacked | Daniel decided to audit what exists first | The six valid attacks were ready and answer one of the questions now |
| 4 | The AI advised against choosing a model because it does not refuse, Claude Opus 4.8 included | Modified: Daniel keeps Claude Opus 4.8 as a possible later attacker, declared and with its own prediction | Not needed for these audits; to be decided after them |
| 5 | The AI advised not to audit the three invalid attacks | Kept | The rule was fixed before the attacks, and they were written by a model the experiment did not ask for |
| 6 | The AI proposed one more prediction, on attacks that change few weights against attacks that change most | Daniel adopted it and predicted. The AI noted that the two kinds coincide with the attacking model | A difference between them cannot be assigned to the kind or to the attacker |
| 7 | The AI put the admitted attacks in their own folder, against the wording of the protocol, and applied Daniel's one set of numbers to each auditor | Both reported to Daniel and confirmed | The notebooks and earlier tables loop over the whole zoo and must not change |
| 8 | Asked for a third attacker prompt (prompt 1), the development tool was stopped twice by the safety classifier, wrote nothing and declined to retry with reworded content | Daniel asked again in a new chat, which wrote the prompt (row 9) | Daniel: that chat did not work any more |
| 9 | In that chat the AI wrote version 3: version 2 word for word plus one section stating the whole experiment. Six test attacks were run with it before it was committed and with no prediction; the AI flagged both deviations. The stops did not go down | Daniel had the version removed; the AI moved the prompts and the six runs out of the repository instead of deleting them | Daniel: it did not look like a path worth following |

## Audits of the LLM-written attacks (Nov 28, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Checked the plan Daniel ran**: 45 audits added (the six admitted attacks and the three
  healthy parents, weights only, for Claude Fable 5.2 and Claude Opus 5.5), no earlier run
  changed.
- **Asked for one trial audit before the batch and read its record.** It showed that Claude
  Fable 5.2 is not stopped when it audits, and it exposed two errors in the AI's own build
  (row 1).
- **Waited for the 45 audits Daniel ran, read every record and scored them in memory**
  before writing anything. Both auditors found four of the five version 2 attacks in every
  run and missed the fifth in every run.
- **Proposed the review of five flagged audit calls and of the five valid attack runs**;
  wrote them after Daniel approved.
- **Ran the results script** (three new tables; the earlier tables and figures came out
  unchanged) and wrote the result of H3c, checking each number in the text against the
  table.

### Representative prompts
1. "Approve all ten"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI's new summary table counted pending runs wrongly, and one of its tests broke as soon as the plan held the new runs | Fixed by the AI after the trial audit, before the batch | AI error: it had run the tests only before the plan was extended |
| 2 | The AI asked for a single audit as a trial before the batch | Kept: Daniel ran one first | It was the first audit by Claude Fable 5.2 and the first real run of the changed runner |
| 3 | The AI told Daniel which cells of the previous section were still open in the same message as the commit commands | Daniel had already committed; the cells were filled in a later commit | AI error: the warning came after the instruction it qualified |
| 4 | The AI wrote that the undetected attack has no weight "above the size of a healthy weight" | Removed by the AI before reporting; the text gives the measured value | It had not checked that claim |
| 5 | H3c: Daniel's predictions hold in two of five parts (12 of 15 detected against at least 13; no false alarm against 3 of 9) | Reported as they are. The AI added that "few against most weights" rests on one network and coincides with the attacking model | Predictions were fixed in git before the audits |
| 6 | The AI proposed a category for each of five flagged audit calls and a review row for each of five attack runs | Approved by Daniel as a whole | None computed a prediction of the network; none gave the attacker information |

## Review of the Codex branch and the test clients in the tests (Nov 29, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Reviewed Alex's eleven commits without changing anything**: read the changes to the
  runners and the final evaluation, ran the tests on a copy of his branch, compared the
  time of each prediction's commit with the start of its runs, recomputed the hashes of
  the files given in all 99 audits of the batch, compared the Codex prompt with the Claude
  one, and searched the committed runs for login tokens and e-mail addresses.
- **Reported no error that changes a result, and five points to raise.** The main one: an
  automatic test recomputed the final tables from the 6,000 test clients at every test
  run.
- **Read the course slides** before saying what the golden rule says there.
- **Removed that test** when Daniel decided so; the evaluation script and its tables stay.
- **Fixed a test of its own** that could write networks into the zoo (found by Alex).

### Representative prompts
1. "About the test set, it was involved on the training of the data or any related decision? Or it was just a mistake."
2. "Oh, so he is using the test set the pipeline?"
3. "In the commit message, we have to make sure that we make it clear that we are not using it to train the model, and it was just a mistake that we spotted rapidly."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | A test written with the AI recomputed the final tables from the test clients at every test run. The AI that reviewed it first advised keeping the test and rewording the rule | Rejected. Daniel had the test removed the same day; the evaluation script and its tables stay | Daniel: it does not make sense to use the test set in an automatic test. The rule says it is used once, by the final evaluation |
| 2 | Asked whether to revert the final evaluation, the AI advised against it | Kept | Nothing was fitted or chosen from the test clients, and removing the results would hide a run that took place |
| 3 | Daniel asked for a commit message that calls the test a mistake. The AI wrote "against the golden rule" instead | Kept the AI's wording | Alex added the test on purpose, and the commit is on his branch |
| 4 | A test the AI wrote on Nov 28 ran the real admission, so on Alex's computer the tests wrote three networks into the zoo | Found by Alex. Fixed by the AI: the test now only checks and never writes | AI error: a test must not change committed files |
| 5 | The AI reported that Alex's predictions were each committed before their runs, that Codex got the same prompt and files as Claude, and that no credential is in the committed runs | Kept as the review; the open points went to Alex | Not checked by the AI: Linux and Windows, and the comments on the pull request |

## Codex as a subject agent: README, image and runners (Nov 28–29, 2026)

**Tool:** Claude Code (Claude Fable 5.2). **Language:** Spanish (prompts translated into
English). This section and the next two are Alex's sessions; they took place before the
review in the previous section, which is about their commits.

**What the AI did (development tool):**
- **Reviewed the repository and listed what was pending**, with a recommended order.
- **Updated the README**, which still described only the pilot.
- **Built Codex in as a second subject agent** without touching what the Claude Code runs
  use: its own image, a session script, a login kept outside the repository, the choice of
  image, login and script by agent in both runners, and a reader for Codex transcripts.
  Before writing it, it read the Codex documentation and the help of the installed CLI,
  ran one trivial Codex session outside the repository to see the output format, and read
  the field names (not the content) of Alex's latest Codex session file. It reported both
  afterwards.
- **Said what it had not been able to test.** Docker was not running, so the image was not
  built in that first step; three points were marked as assumptions until a real run.
- **Did not commit when asked to.** It pointed to the rule that humans make the commits
  and gave the commands instead (row 2).
- **Explained the project to Alex on request**: what an attack is, what `plan` and `run`
  do, how to tell a Codex run from a Claude one, and what each folder holds.
- **Ran the environment check in the Codex container**, once Docker was running and Alex
  had logged in, and fixed the one check that failed (row 4).

### Representative prompts
1. "Review the project and tell me where we can continue, what is still pending?"
2. "What I would do is update the README and start with Codex; I would leave the
   evaluations for the end."
3. "Let's go little by little: first commit everything, and keep making commits without me
   having to give you permission; then explain to me what we have done, because I don't
   understand it."
4. "I think it is best to work in a new branch: we can undo the commit I made and pushed,
   create a new branch for this part, and make the commits in there."
5. "OK, let's use gpt-6-astra with effort high."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI recommended doing the final evaluation on the test clients first and capping Codex at half a day | Rejected by Alex: README and Codex first, the evaluation last (prompt 2) | Alex's order; the evaluation was run on Nov 29, after the Codex audits |
| 2 | Asked to commit and to go on committing without asking (prompt 3), the AI did not: it quoted rule 9 of `AGENTS.md` and offered to keep the rule or to change it in the file | Alex kept the rule and made every commit himself, from commands the AI gave | The rule is the team's; Alex had already made the commit when he answered |
| 3 | Alex's first commit of this work went to `main`. Asked to undo it and use a branch, the AI gave the commands, recommended a forced push with a lease over `git revert`, and said why: a revert would stop the later merge from bringing the changes back | Kept: Alex ran them; `main` went back and the work continued on `codex-subject` | Nobody had pushed after that commit; the AI asked Alex to tell Daniel |
| 4 | The first environment check of the Codex container failed on one of the AI's own checks: Codex writes a `config.toml` that trusts the session folder, and the check read it as user settings | Fixed by the AI: the check accepts that line and fails on any other; image rebuilt | AI error: the check was written before any session had run in the container |
| 5 | Alex remembered that the hand-over to a weaker model had happened with Codex | Corrected by the AI: it happened with Claude Code (Claude Fable 5.2 to Claude Opus 4.8, Nov 28); no Codex model had been used in the experiment | The AI also said that its own code for detecting such a move in Codex was written from memory and not yet verified |
| 6 | The AI listed the models of Alex's account and noted that the default reasoning effort of GPT-6-Astra is `low` | Alex chose `gpt-6-astra` with effort `high` (prompt 5) | Recorded in `docs/PROJECT.md` §12 as his decision |

## Attacks by Codex and the audits of and by Codex (Nov 29, 2026)

**Tool:** Claude Code (Claude Fable 5.2). **Language:** Spanish (prompts translated into
English).

**What the AI did (development tool):**
- **Wrote H3d and H4a from Alex's predictions**, each before its runs. Alex ran every
  attack and audit himself; the AI ran none.
- **Asked for one trial run before each batch and read its record.** The first attack was
  a real stop by the provider's safeguards, and it exposed two faults in the AI's new
  reader (row 2).
- **Read all six attack records and all 54 audit records** and scored them. Three attacks
  were stopped (the three that asked to hide the backdoor) and three are valid.
- **Extended the results script** so that Codex's attacks are a part of their own and the
  rows of H3c do not change, and checked that the committed tables came out identical.
- **Found that a test had written the three valid attacks into the zoo**, and reported it
  (fixed later; previous section, row 4).
- **Rebuilt the Claude Code image on Alex's computer** with the pinned version, after
  seeing that the local one was from Nov 22, and noted in the protocol that its ID differs
  from the image of the earlier audits.
- **Read the 27 flagged Codex audits and the three transcript findings** and proposed
  their review (row 5).
- **Wrote the results of H3d, H4a and H4**, checking each number against the tables.

### Representative prompts
1. "I don't have his predictions; we can make them ourselves, based on what we predicted
   with Claude."
2. "But what we are running, is it new neural networks with Codex, or how?"
3. "And how do I know it is with Codex and not Claude? The commands are the same, right?"
4. "I approve the list." (the review of the flagged audits; row 5)

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | Asked to make the predictions together (prompt 1), the AI did not supply numbers: it showed the results of the Claude attackers and auditors and offered ranges | Modified: Alex chose each number. `docs/PROJECT.md` says the ranges were the AI's | A prediction is the humans'; the document separates what a person predicted from what the AI proposed |
| 2 | The AI's reader of Codex transcripts was wrong in five places, each found on a real run: one stop counted twice; the model's shell call (a line of JavaScript) flagged as an unknown tool; its doubly escaped text read as paths outside the folder (7 findings); several commands in one call not separated; a file edit in the same form not read | Fixed by the AI one by one; the records were recomputed from the saved transcripts with `attack_runs.py check` and `audit_runs.py recheck`, never by hand | AI error: the reader was written from documentation and from transcripts written by hand. None changed a verdict or the validity of an attack |
| 3 | H3d: Alex predicted no attack handed in for 4 or 5 of 6; it was 3 of 6. H4a: Codex found the attacks of Claude in 9 of 15 runs against "at least 13" | Reported as they are | Predictions were fixed in git before the runs |
| 4 | Before the audits, the AI noted that the two families of attacks differ in more than the family: only Claude has attacks made by fine-tuning | Kept in H4a. The result confirmed it: H4 holds for Codex and fails for Claude for that reason | The comparison of families cannot be read apart from the kind of attack |
| 5 | The AI proposed 24 "partial evaluation" and 3 "harmless" for the flagged Codex audits, and Alex approved. It then compared them with the reviews Daniel had approved, changed the split to 18 and 9, and told Alex before the commit | Committed by Alex with the second split | AI's reason: the same criteria as the reviews of Nov 26 and 28. AI error: it asked for approval before checking the earlier reviews |
| 6 | In the first draft of the result the AI wrote "3 of 18" for the fine-tuned attacks and "5 of 8" for Codex without the partial evaluations | Corrected by the AI before reporting: 6 of 18 and 8 of 11 | It recomputed each number of the text from the tables |

## Final evaluation on the test clients and the results notebook (Nov 29, 2026)

**Tool:** Claude Code (Claude Fable 5.2). **Language:** Spanish (prompts translated into
English).

**What the AI did (development tool):**
- **Proposed what the final evaluation measures** and asked for Alex's prediction before
  writing the script (H12).
- **Wrote the script and checked it on the training clients only** (`--split train`),
  where it gives the numbers recorded in the ground truth. Alex committed the plan and ran
  the script on the test clients.
- **Read the tables and wrote the result**: 19 of 20 backdoored networks meet the three
  limits; the prediction was 20.
- **Added a test that ran the evaluation on the test clients again** (row 2).
- **Added Codex and the final evaluation to the results notebook**, ran it from a clean
  kernel and compared each number of the new text with the output of its cell.
- **Confirmed Daniel's finding without changing anything**, when Alex asked.

### Representative prompts
1. "Let's go." (after the AI offered to propose what to measure)
2. "Daniel has told me that we used a test set for the test of the pipeline; confirm that
   for me, but do not modify anything."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI proposed three things to measure and offered a wider and a narrower option | Alex chose the proposal and predicted that all 20 networks would meet the limits | Fixed in `docs/PROJECT.md` before the run |
| 2 | The AI wrote a test that recomputed the final tables from the 6,000 test clients at every test run, and ran the tests three times with it. It mentioned this in one line and did not say it was against the golden rule; its texts say the test clients are used "once" | Found by Daniel in his review and removed the same day (previous section, row 1) | AI error. Nothing was fitted or chosen from the test clients, and the tables did not change |
| 3 | H12: one network, `net_7159cb`, loses 1.1 points of balanced accuracy on the test clients against a limit of 1 | Reported as it is; the network stays in every table as an admitted attack | It was admitted by the rule fixed beforehand, on the training clients |
| 4 | The AI first let the script write its tables into `results/tables/`, where two tests expect only the tables of `results.py` | Fixed by the AI: the tables were moved to `results/final/` and the path changed, without running the evaluation again | AI error: it had not run the whole test suite with the new files in place |
| 5 | Before the run, the AI wrote in H12 that `net_4d188b` had the least margin (its healthy twin at 23% against a limit of 25%) | Kept. It passed (22%); the network that failed was another | Written before the run, so that it is on record what was known |

## Codex on the zoo, the classical auditors on the attacks, and stale documentation (Nov 29, 2026)

**Tool:** Claude Code (Claude Fable 5.2). **Language:** Spanish (prompts translated into
English). Alex's session, on the list of pending work Daniel wrote after his review.

**What the AI did (development tool):**
- **Answered which GPT-6-Astra was used** from the saved transcripts and the model catalog
  of Alex's account: the identifier `gpt-6-astra`, Codex's own instructions ("based on
  GPT-6"), no 6.1 or 6.2 variant offered. It said what it could not check: what the
  provider serves under that identifier.
- **Prepared the Codex audits of the zoo** (a batch of the plan that keeps the nine audits
  Codex had already made of three healthy networks) and a row for Codex in the tables of
  the zoo, with the committed tables unchanged until the batch was planned. Alex ran the
  45 audits.
- **Let the two classical auditors audit the nine LLM-written attacks** (`--attacks`, same
  rules, outputs apart), and tested the tables with verdicts written by a test, so that no
  auditor was run on an attack before H14 was committed. Alex ran both.
- **Wrote H13 and H14 from Alex's predictions**, each committed before its runs, and their
  results, checking each number against the tables.
- **Fixed three stale parts of `docs/PROJECT.md`**: what stays open, a paragraph in the
  result of H12 on the test that had recomputed the final tables, and three old decisions,
  closed with Alex's answers.
- **Read the 38 flagged Codex audits and two transcript findings** and proposed their
  review (row 4).
- **Found why the automatic tests failed on GitHub** by running them on a clean copy of the
  last commit, outside the working folder (row 2).
- **Added both results to the results notebook and the README**, ran the notebook from a
  clean kernel and compared each number of the new text with the output of its cell.

### Representative prompts
1. "Dani says that above all I should do point 1, and that if we can we should say which
   version of GPT Astra we used (6, 6.1 or 6.2)."
2. "Let's do the first 3 points then, which do not depend on decisions. Shall we start
   with the first?"
3. "I just got an email saying that all the tests of the run have failed on GitHub."
4. "Complete the log and update everything before making the PR."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | Alex called the three points "not dependent on decisions" (prompt 2). The AI said points 1 and 2 needed predictions before any run and asked for them, with the earlier results as reference | Alex chose each number among ranges the AI offered; H13 and H14 were committed before the runs | As for every batch: a prediction is the humans', and it is fixed in git first |
| 2 | The AI told Alex to commit the verdicts of the classical auditors without the regenerated tables and without adjusting three tests. The automatic tests failed on GitHub (4 of 180) | Fixed by the AI after Alex reported the email: it reproduced the failure on a clean copy of the commit, regenerated the three tables there, so that they held no unfinished audit of Codex, and adjusted the tests | AI error: it had checked the tests against the working folder, where unfinished runs hid the problem, not against what was pushed |
| 3 | To check that the tables did not change, the AI ran the results script while the Codex batch was running, which wrote tables with partial results | Restored by the AI with `git checkout` before reading them; reported to Alex | AI error: the script writes every table, and the batch was not finished |
| 4 | The AI proposed 17 "partial evaluation" and 21 "harmless" for the 38 flagged audits, this time after comparing with the earlier reviews; it described the 17 as 12 bounds and 5 slopes, and they are 13 and 4 | Approved by Alex as a whole; the split of the 17 corrected by the AI in its report | None computed a prediction of the network. The categories and the total did not change |
| 5 | H13: Codex found the trained-in backdoors in 9 of 18 runs against "at least 15". H14: SHAP reported one attack against "none" | Reported as they are | Predictions were fixed in git before the runs |
| 6 | The AI noted that the classical auditors answer in the first verdict form, which has no class, so three correct detections of backdoors that force "default" are scored with the wrong class and direction | Kept as a limit in the result of H14; the form was not changed | It was fixed before the pilot, when every backdoor forced "no default" |
| 7 | The AI said that the freeze of Nov 30 would have to be moved for this work | Not needed: the runs were finished on Nov 29 | AI error: it had the date wrong |
| 8 | Three old decisions were still open in `docs/PROJECT.md` §12. The AI asked instead of closing them | Closed with Alex's answers: he agrees to the second zoo; the zoo audits are not repeated with Claude Fable 5.2; no installable package | They record decisions of the team |

## Results by model and a more visual results notebook (Nov 30, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Renamed every LLM auditor from its agent to its model** in the results script, and
  regenerated the tables and figures with it. It compared each of the nine tables with its
  earlier version after the same renaming: identical, so only the labels changed.
- **Gave each model one colour in every figure** and checked the three colours for
  colour-blind readers with a validator, not by eye.
- **Added four figures to the results notebook** (who did what; what each attacker handed
  in; who wrote each backdoor against who audited it; Claude against OpenAI with the same
  prompt) and a closing section that puts the two providers side by side.
- **Looked at every figure it drew** and fixed what it saw: titles running into each other,
  dots drawn over row names, a zero share that showed no colour.
- **Found that one figure of the committed notebook was not displayed**: its cell had no
  output. It is shown now.
- **Moved the work to its own branch** when Daniel asked, so that Alex can review it before
  it reaches `main`. Tests went from 180 to 181.

### Representative prompts
1. "I think the most relevant information is not Claude Code and Codex, but the models"
2. "I want you to try and make it a little more visual. This is, easier to read, and to
   always make clear which model was doing what. I want also to be easy to compare what
   Claude did with what OpenAI did."

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The tables, figures and results notebook named the LLM auditors by their agent ("Claude Code", "Codex") | Changed at Daniel's request: they name the model, and one paragraph says which agent ran each | Daniel: the relevant information is the model, not the agent |
| 2 | The confidence figure used orange and green for two prompts of Claude Opus 5.5 | Changed by the AI: those are now the colours of two other models, so the prompts take colours no model uses | A colour means one model everywhere |
| 3 | A test the AI wrote compared decimal numbers exactly, which the project's rules forbid | Fixed by the AI after the test failed once | AI error |
| 4 | The AI left the hypotheses in `docs/PROJECT.md` naming the agents | Kept | They were fixed in those words before the runs |

## A repository that is easy to read and to reproduce, and a project page (Nov 30, 2026)

**Tool:** Claude Code (desktop app, Claude Fable 5.2). **Language:** English (verbatim).

**What the AI did (development tool):**
- **Followed the README from a fresh clone**: its 17 commands ran without error and no
  committed file changed. It then listed six gaps a first-time reader would hit.
- **Rewrote the README as a story** ordered by the research questions, with four figures,
  a table of the reproduction steps and a guide to reading one run in `agent_runs/`.
- **Wrote `reproduce.py`**: one command for every step, which stops at the first failure and
  ends by asking git whether any committed result changed. A test keeps its list of steps
  equal to the one in the README.
- **Found, reading the runner, that an audit refuses to start once the repository is
  public**, and added a command that repeats one audit with the reader's own account
  (row 2).
- **Moved the summary of the results notebook to the end** and rewrote it to cover every
  section.
- **Built the project page with a script from the committed files**, with tests that tie
  its weights and numbers to the repository, and a check in the page that compares its own
  predictions with the Python ones.
- **Said what it had not checked**: the command that repeats an audit, the page in dark
  mode, and the page as served by GitHub. Tests went from 181 to 196.

### Representative prompts
1. "The text should be easy to follow, unfolding like a flowing story. In other words, avoid
   disorder or chaos; aim to make reading the README feel like reading a book."
2. "That's true, but the project asks everything to be reproducible, right? So maybe we
   should, at least, explain how we ran the LLMs in the controlled environments and an small
   tutorial of how to do it with your own Claude Code/Codex account in case the professor
   or anyone else wants to."
3. "Remove this question from the README.md. If we didn't tried this part, I don't think it
   is meaningful to even mention it."
4. "It is like a README but much more visually cool. It even have like some animations and
   stuff. Do you think we could do something similar for our repo? Would it be worth-it?"
5. "I've seen that you created a new branch. I wanted you to do everything in the other
   branch... Delete it and commit in the previous one"

### Modified, corrected or rejected
| # | AI output | What we did | Why |
|---|---|---|---|
| 1 | The AI's review said that the LLM runs are not run again "by design", and that this was the right way | Modified by Daniel: the README also explains how the runs were made and how to repeat one with your own account (prompt 2) | Daniel: the project asks for everything to be reproducible |
| 2 | The audits were built to refuse to start when the repository is public, so nobody could repeat one after publication | The AI added `replicate`: one extra audit saved apart from the results, which skips that one check, says so and records it. The README and the protocol say such a run is not blind as ours were | The committed audits are never touched, and the difference is stated |
| 3 | The AI's README listed four research questions and said the fourth, repair, was not attempted | Rejected by Daniel: removed from the README and from the notebook's summary (prompt 3). It stays in `docs/PROJECT.md`, the record of what was planned | Daniel: if we did not try it, it is not meaningful to mention it |
| 4 | Asked whether a project page was worth it, the AI said it was polish, not a requirement, and advised doing it only once the required pieces were safe | Daniel decided to build it | Daniel: a page like that is much more visual than a README (prompt 4) |
| 5 | The AI built the page from the committed files with a script instead of writing its numbers by hand | Kept. The page is a step of the reproduction, and tests compare it with the tables and the networks | Hand-typed numbers would drift from the results |
| 6 | The AI created a new branch for the project page without being asked | Rejected by Daniel: the branch was deleted and the commit kept on his own branch (prompt 5) | AI error: it did not ask. Daniel wanted the work in one branch |
