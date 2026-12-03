# DolphinBench in AMB

[DolphinBench](https://github.com/mem0ai/dolphinbench) (mem0ai, Apache-2.0) asks whether an
assistant *acts* on what it remembers. A persona's chat history (3,400+ messages over three
years) goes into memory; then each of 200 tests per persona is one fresh request that only goes
right with a remembered fact, done through simulated apps (email, CRM, calendar, Discord...).
The test is graded on the app calls: exact checks, plus an LLM judge where a paraphrase should pass.

DolphinBench owns the history, tests, apps and graders. AMB adds only:

- `UPSTREAM` — the commit of [our fork](https://github.com/nicoloboschi/dolphinbench/tree/hindsight-rerun),
  which adds two tools: a loader that puts a persona's history into a Hindsight bank, and a
  test driver that runs Hermes without the release's Docker image
- `harness/run.py` — keeps that checkout and a Hermes checkout at their pins, loads a persona, or
  runs one test and prints its verdict
- the `dolphinbench` dataset and mode, and the `hermes-hindsight` arm

## Run

```bash
export HINDSIGHT_HTTP_URL=https://... HINDSIGHT_HTTP_KEY=...
# 1. load the persona's history (once per bank; ~3,400 saves), then wait for consolidation
uv run python dolphinbench/harness/run.py load --persona morgan --bank dolphinbench-morgan
# 2. run the 200 tests
DOLPHINBENCH_BANK=dolphinbench-morgan \
  uv run amb run --dataset dolphinbench --split morgan --mode dolphinbench --memory hermes-hindsight
```

The agent runs on the Codex subscription: the driver copies the `openai-codex` login from
`~/.hermes/auth.json` into a throwaway Hermes home (`hermes auth add openai-codex` first).
`DOLPHINBENCH_MODEL` sets the agent model (default `gpt-5.6-luna`, the model of the published runs).

## Setup, and how it differs from the published runs

The published runs are the baseline we compare against: Hermes + GPT 5.6 Luna (high reasoning),
judge `gpt-5.6-sol`. We keep the agent, model, tests, apps and graders, and change only what
made the published Hindsight run not the product a user installs:

| | Published Hindsight run (Aug 2026) | This setup |
|---|---|---|
| Plugin | Hermes's bundled Hindsight plugin, client 0.6.1 | Hindsight Hermes plugin **2.0.0**, installed as a user installs it |
| Automatic recall | Injected the *previous* turn's recall, so a one-message test got nothing unless the agent searched itself | Recalls for the current message on a session's first turn (2.0.0 default) |
| Server | Self-hosted 0.9.2, patched (forced tool choice, sequence fixes) | Hindsight server as deployed, unpatched |
| Hermes | Commit `935c1e89` (0.21.0) + DolphinBench's patch | Commit `fa4ed19d` (2.0.0 needs Hermes >= 0.21.4); no patch |
| Writes during tests | Off (DolphinBench patch) | Off: one guarded line in our copy of the plugin, same effect |
| Loading history | Hermes replays each message; the plugin saves the turn | The **same turns**, sent in the plugin's format: each user message with the reply Luna gave in the published Hindsight run (skips 3,400 paid agent calls) |
| "Today" | The run date, which was before every test's date | The test's date (`tools/storyclock`): run later, the real date makes dates in a request look past |

Nothing about the tests or grading changes. The published Mem0 run also used a plugin the
DolphinBench authors rewrote for it (save instructions, multi-query search, memory prompt); we
did not tune Hindsight's.

## Status

Exact checks are graded locally. 187 of Morgan's 200 tests also have judge checks; until those
are graded with `gpt-5.6-sol`, such a test counts as not passed (`judge_reason: needs judge`), so
an accuracy here is a lower bound. Each row keeps the app calls, so grading needs no rerun.
