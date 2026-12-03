import json
import sqlite3

from memory_bench.modes import get_mode
from memory_bench.modes.hermes import HermesMode, _hermes_python, _session_steps


def test_registered_without_an_answer_llm():
    assert isinstance(get_mode("hermes"), HermesMode)


def test_session_steps_pairs_tool_calls_with_results(tmp_path):
    db = sqlite3.connect(tmp_path / "state.db")
    db.execute("create table messages (id integer primary key, session_id text, role text, content text,"
               " tool_calls text, tool_name text)")
    call = {"function": {"name": "hindsight_recall", "arguments": json.dumps({"query": "sprint dates"})}}
    rows = [("s1", "user", "When did sprint 1 end?", None, None),
            ("s1", "assistant", "", json.dumps([call]), None),
            ("s1", "tool", '{"result": "Sprint 1 ended March 29."}', None, "hindsight_recall"),
            ("s1", "assistant", "March 29.", None, None),
            ("other", "tool", "another session", None, "hindsight_recall")]
    db.executemany("insert into messages (session_id, role, content, tool_calls, tool_name) values (?,?,?,?,?)", rows)
    db.commit()

    steps = _session_steps(tmp_path, "s1")

    assert [(s["k"], s["tool"]) for s in steps] == [("tool", "hindsight_recall"), ("result", "hindsight_recall")]
    assert "sprint dates" in steps[0]["arg"]
    assert steps[1]["out"] == '{"result": "Sprint 1 ended March 29."}'


def test_session_steps_without_a_session_store(tmp_path):
    assert _session_steps(tmp_path, "s1") == []


def test_hermes_python_reads_the_launcher(tmp_path):
    launcher = tmp_path / ".hermes" / "bin" / "hermes"
    launcher.parent.mkdir(parents=True)
    launcher.write_text("#!/bin/sh\nexec /opt/py/bin/python3 -I -c 'import sys' \"$@\"\n")
    assert _hermes_python(str(tmp_path)) == "/opt/py/bin/python3"
