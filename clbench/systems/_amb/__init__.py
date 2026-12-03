"""AMB's CL-Bench arms, all built on CL-Bench's own Claude Code system (CLI in Docker).

They differ only in what carries over from one question (instance) to the next, and none
adds a prompt of its own: after each question the agent is told the result, as a user would.

- ``amb_stateless``               nothing: everything Claude wrote is wiped (the baseline)
- ``amb_claude_stock``            Claude Code as it ships, its built-in auto memory on
- ``amb_claude_stock_hindsight``  the same plus the Hindsight plugin, installed as a user installs it

Each arm lives in its own ``amb_<name>/`` directory because CL-Bench discovers a
system by directory name. This package starts with ``_`` so discovery skips it.
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import time
import uuid
from typing import Any, Optional

import httpx

import src.systems.claude.system as _claude
from src.interface import Observation, Query, observation_marks_instance_complete
from src.registry import register_system
from src.systems.claude.system import ClaudeCodeSystem

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Claude subscription auth. CL-Bench's Claude system only knows ANTHROPIC_API_KEY;
# with CLAUDE_CODE_OAUTH_TOKEN (`claude setup-token`) the container gets the token
# instead, so a run bills a Pro/Max subscription rather than an API key.
# ---------------------------------------------------------------------------
_OAUTH = os.environ.get("CLAUDE_CODE_OAUTH_TOKEN", "")
_USE_OAUTH = bool(_OAUTH) and not os.environ.get("ANTHROPIC_API_KEY")
_orig_start = _claude.start_docker_container


def _start_docker_container(*args: Any, env: dict[str, str], **kwargs: Any) -> str:
    if _USE_OAUTH:
        env = {k: v for k, v in env.items() if k != "ANTHROPIC_API_KEY"}
        env["CLAUDE_CODE_OAUTH_TOKEN"] = _OAUTH
    return _orig_start(*args, env=env, **kwargs)


_claude.start_docker_container = _start_docker_container

class _Arm(ClaudeCodeSystem):
    # Every arm is scored against `amb_stateless`, run as its own arm over the same
    # question orders, so CL-Bench's own per-instance baseline pass is not needed.
    supports_baseline = False
    _single_conversation_default = False

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        timeout: int = 300,
        version: str = "2.1.335",
        reasoning_effort: Optional[str] = "low",
    ):
        super().__init__(
            model=model,
            name=type(self).__name__,
            timeout=timeout,
            version=version,
            reasoning_effort=reasoning_effort,
            memory_instruction="",  # no prompt of ours
            single_conversation=self._single_conversation_default,
            api_key=os.environ.get("ANTHROPIC_API_KEY") or (_OAUTH and "oauth"),
        )


@register_system("amb_stateless")
class Stateless(_Arm):
    def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
        super().observe(observation, next_query)
        if observation_marks_instance_complete(observation):
            # nothing may carry over: drop anything Claude wrote under its config dir
            self._clear_persistent_workspace_state()
            self._rebuild_workspace_state()


# The user tells Claude how it went, in the same session, and Claude replies freely. No word
# about memory: saving one is left to Claude Code's own auto memory.
STOCK_TURN = "That question is over. Result: {feedback}"


@register_system("amb_claude_stock")
class ClaudeStock(_Arm):
    """Claude Code as it ships: auto memory on, nothing added to the prompt."""

    def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
        if observation_marks_instance_complete(observation) and self._conversation_id:
            events = self._run_claude(
                STOCK_TURN.format(feedback=observation.content.strip()), resume_mode="resume-sid"
            )
            self._record_turn_usage(events)
            self._record_memory_snapshot()
        super().observe(observation, next_query)


PLUGIN_VERSION = "0.9.1"


def _wait_idle(hs: httpx.Client, bank: str, timeout: float = 1800) -> None:
    """Block until the bank has no pending or running operation (retain, consolidation)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        busy = 0
        for status in ("pending", "processing"):
            r = hs.get(f"/v1/default/banks/{bank}/operations", params={"status": status, "limit": 1})
            if r.status_code == 404:  # nothing retained yet: the bank does not exist
                return
            r.raise_for_status()
            busy += r.json().get("total", 0)
        if not busy:
            return
        time.sleep(2)
    logger.warning("Hindsight bank %s still busy after %ss", bank, timeout)


@register_system("amb_claude_stock_hindsight")
class ClaudeStockHindsight(ClaudeStock):
    """`amb_claude_stock` plus the Hindsight coding-agents plugin, installed in the container the
    way a user installs it (`npm i -g` + `install claude-code`), with its defaults: reflect on a
    session's first prompt, the session written back on Stop. The benchmark sets only config —
    the bank, the server, and no codebase seeding (there is no codebase).

    Env: HINDSIGHT_HTTP_URL / HINDSIGHT_HTTP_KEY (the server the plugin talks to)."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        timeout: int = 300,
        version: str = "2.1.335",
        reasoning_effort: Optional[str] = "low",
    ):
        self._hs_url = os.environ["HINDSIGHT_HTTP_URL"]
        self._hs_key = os.environ.get("HINDSIGHT_HTTP_KEY", "")
        self._hs = httpx.Client(
            base_url=self._hs_url,
            headers={"Authorization": f"Bearer {self._hs_key}"} if self._hs_key else {},
            timeout=120,
        )
        self._bank = f"clbench-cc-{uuid.uuid4().hex[:12]}"
        super().__init__(model=model, timeout=timeout, version=version, reasoning_effort=reasoning_effort)

    def _start_container(self) -> None:
        super()._start_container()
        # the URL the container reaches the server at (a server on this host is host.docker.internal there)
        url = os.environ.get("CLB_HS_CONTAINER_URL") or self._hs_url
        cfg = {"serverMode": "self-hosted", "apiUrl": url, "apiToken": self._hs_key,
               "bankId": self._bank, "autoSeed": False, "codebaseSurvey": False, "autoUpdate": False}
        # plugin settings a user can set in ~/.hindsight/coding-agent.json, e.g. {"autoInject": "recall"}
        cfg |= json.loads(os.environ.get("CLB_HS_CONFIG") or "{}")
        pkg = f"@vectorize-io/hindsight-coding-agents@{PLUGIN_VERSION}"
        if tgz := os.environ.get("CLB_HS_PLUGIN_TGZ"):  # a local build (`npm pack`), as sdebench runs a checkout
            subprocess.run(["docker", "cp", tgz, f"{self._container_id}:/tmp/plugin.tgz"], check=True)
            pkg = "/tmp/plugin.tgz"
        steps = [
            f"npm i -g {pkg} > /dev/null 2>&1",
            "mkdir -p /root/.hindsight && cat > /root/.hindsight/coding-agent.json << 'EOF'\n"
            + json.dumps(cfg) + "\nEOF",
            f"hindsight-coding-agents install claude-code --server self-hosted --api-url {url} 2>&1",
            # the installer writes hooks + skill to ~/.claude but Claude here reads CLAUDE_CONFIG_DIR
            # (/workspace/.claude, where the MCP registration already went): copy them there
            f"cp /root/.claude/settings.json {_claude._CONTAINER_CLAUDE_CONFIG}/settings.json && "
            f"cp -r /root/.claude/skills {_claude._CONTAINER_CLAUDE_CONFIG}/",
        ]
        out = ""
        for step in steps:
            r = self._docker_exec(step, timeout=300)
            out += (r.stdout or "") + (r.stderr or "")
            if r.returncode != 0:
                raise RuntimeError(f"Hindsight plugin install failed: {out[-600:]}")
        if "hooks merged" not in out or "MCP server registered" not in out:
            raise RuntimeError(f"Hindsight plugin install incomplete: {out[-600:]}")

    def observe(self, observation: Observation, next_query: Optional[Query] = None) -> None:
        super().observe(observation, next_query)
        if observation_marks_instance_complete(observation):
            # the Stop hook has sent the session; the next question starts once the server has
            # processed it (a user's next session comes later than the benchmark's next question)
            _wait_idle(self._hs, self._bank)

    def reset(self) -> None:
        super().reset()
        # same id: the plugin in the container is configured with it; deleting empties it
        self._hs.delete(f"/v1/default/banks/{self._bank}")

    def get_run_artifacts(self) -> dict[str, Any]:
        artifacts = super().get_run_artifacts()
        artifacts["hindsight_bank"] = self._bank
        try:
            r = self._hs.get(f"/v1/default/banks/{self._bank}/memories/list", params={"limit": 500})
            artifacts["hindsight_memories"] = json.loads(r.text)
        except httpx.HTTPError:  # best-effort; the score does not depend on it
            logger.warning("could not list Hindsight memories", exc_info=True)
        return artifacts
