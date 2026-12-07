# Hindsight vs raw logs: study code

Code for the comparison of Hindsight and Hatchery's raw log ("The bitter lesson for agent memory") on DolphinBench and
CL Bench, both run in one real agent (Hermes) with one model (Claude Haiku 5.5, medium reasoning).

- Raw log, served to Hermes over MCP: `dolphinbench/harness/log_mcp.py` (`--kind log` = Hatchery's `log.ts`,
  `--kind sessions` = `sessions.ts`), check: `dolphinbench/harness/test_log_mcp_sessions.py`
- DolphinBench in Hermes: `src/memory_bench/agents/hermes.py`, `dolphinbench/harness/isolated.py`, `agents/hermes/`
- Judges: `dolphinbench/harness/judge.py` (official), `judge_haiku.py` (Haiku proxy, writes `passed_proxy`)
- CL Bench arms: `clbench/systems/_amb/hermes.py` (`amb_hermes_rawlog_log` = Hatchery's raw log, `amb_hermes_hybrid` = Hindsight)
- `prompt-mirror.txt`, `clb-prompt-mirror.txt`: Hatchery's prompts with only the memory sentences swapped for Hindsight
- `hermes-plugin-source-text.diff`: the Hindsight Hermes plugin change used on DolphinBench (`recall_chunk_tokens`:
  recall also returns the source conversation)
- `cost_account.py`: agent + memory cost per run (`--price haiku|luna`); `turn_latency.py`: time from question to reply
  from Hermes' agent.log in each result

Fair-harness settings for both memories: tool search off (`AMB_TOOL_SEARCH=off`, `CLB_TOOL_SEARCH=off`), only the task
tools and the setup's own memory tools (`AMB_TOOLSETS=dolphinbench-apps,memory` for Hindsight; the raw log is forced
to `dolphinbench-apps,log`).
CL Bench parity also needs `CLB_HS_PROMPT=clb-prompt-mirror.txt` and `CLB_MEMORY_STATUS=1` (without them the raw
log alone gets Hatchery's search-first prompt and the memory-status line). Each result now saves these settings
(`settings` in CL Bench results; `toolsets`, `tool_search`, `prompt_suffix` in DolphinBench results); results from
before this change do not.

Known biases, both against Hindsight:
- The DolphinBench banks behind the published runs (`memstudy-dolphin-{alex,morgan,riley}`) were filled in parallel
  batches and stamped with the fill date, not each message's story date. `dolphinbench/harness/load_ts.py` fills in
  story order with story dates; a 120-test check on such a bank showed no gain, within noise.
- On CL Bench the Hindsight arms get one more turn per question (`STOCK_TURN`, the graded result) so the plugin can
  retain it; its tokens and time are in their cost and time. Rows now also report it on its own
  (`feedback_seconds`, `feedback_cost_usd`, `feedback_input_tokens`).

Costs: `cost_account.py` bills every call at the base rate and prints an upper bound for Haiku's >100K-prompt rate;
per-call figures come from `reprice_haiku_tiers.py` over each run's logged calls.

## TriageBench (background agents), merged from `feat/triagebench`

- Runner and arms: `src/memory_bench/modes/triage.py`; dataset: `src/memory_bench/dataset/triagebench.py`
  (data in the `datasets` submodule, branch `triagebench`); report: `scripts/triage_report.py`;
  `triage/grade_trace.py` grades a trace's state.db, `triage/clockcheck.py` counts tickets run on the wrong day.
- The raw-log arm here is Hatchery's prompt with Hermes's built-in `session_search`, not Hatchery's `sessions.ts` tools.
- `hermes-hindsight-tuned` uses retain and observations missions written for this help desk: a labelled variant,
  not a fair arm. `hermes-hindsight-lookup` changes the plugin's recall note to ask for lookups (mildly tailored).
- Known gaps: the agent cost in `triage.py` prices every call at Haiku's <=100K-prompt rate; re-price from agent.log
  with `reprice_haiku_tiers.py`. Hindsight's server cost is not in `trg_cost_usd`.
