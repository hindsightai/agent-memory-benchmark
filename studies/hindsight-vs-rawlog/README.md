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
