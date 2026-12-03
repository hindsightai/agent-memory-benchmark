import asyncio
import json
import subprocess
from pathlib import Path

import pytest

from memory_bench.dataset import get_dataset
from memory_bench.memory import get_memory_provider
from memory_bench.modes import get_mode
from memory_bench.modes.dolphinbench import DolphinBenchMode


def test_registered_as_an_agent_arm_with_nothing_to_ingest():
    ds = get_dataset("dolphinbench")
    assert ds.task_type == "dolphinbench" and ds.splits == ["morgan", "alex", "riley"]
    assert ds.load_documents("morgan") == []
    assert isinstance(get_mode("dolphinbench"), DolphinBenchMode)
    assert get_memory_provider("hermes-hindsight").name == "hermes-hindsight"


def test_upstream_pin_is_a_full_commit():
    sha = (Path(__file__).resolve().parents[1] / "dolphinbench" / "UPSTREAM").read_text().strip()
    assert len(sha) == 40 and int(sha, 16) >= 0


def test_mode_passes_the_harness_verdict_through(monkeypatch, tmp_path):
    monkeypatch.setenv("DOLPHINBENCH_BANK", "bank")
    verdict = {"id": "015", "passed": None, "answer": "done", "tools_called": ["add_crm_row"]}

    def fake_run(cmd, **_):
        assert cmd[cmd.index("--test-id") + 1] == "015" and cmd[cmd.index("--bank") + 1] == "bank"
        Path(cmd[cmd.index("--out") + 1]).write_text(json.dumps(verdict))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    result = asyncio.run(get_mode("dolphinbench").async_answer(
        "q", get_memory_provider("hermes-hindsight"), meta={"persona": "morgan", "test_id": "015"}))
    assert result.raw_response["passed"] is None and result.answer == "done"


def test_mode_refuses_other_arms():
    with pytest.raises(ValueError):
        asyncio.run(get_mode("dolphinbench").async_answer(
            "q", get_memory_provider("vanilla"), meta={"persona": "morgan", "test_id": "015"}))
