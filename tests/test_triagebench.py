"""triagebench: the hand-written stream keeps its rules, and the grader scores what it should."""
import pytest

from memory_bench.dataset import triagebench as tb


@pytest.fixture(scope="module")
def events():
    try:
        return tb.stream("smoke")
    except FileNotFoundError:
        pytest.skip("datasets submodule not checked out")


def test_smoke_stream_is_valid(events):
    assert tb.check(events) == []
    assert {e["kind"] for e in events if e["type"] == "ticket"} <= set(tb.KINDS)


def test_check_catches_a_cross_customer_duplicate(events):
    bad = [dict(e) for e in events]
    dup = next(e for e in bad if e["type"] == "ticket" and e["gold"]["duplicate_of"])
    dup["customer"] = "Someone Else"
    assert any("another customer" in err for err in tb.check(bad))


def test_grade(events):
    t = {e["id"]: e for e in events}
    assert all(tb.grade(t["T-012"], {**t["T-012"]["gold"]}, events).values())
    assert tb.grade(t["T-003"], None, events) == dict.fromkeys(tb.FIELDS, False)
    # a duplicate may name any earlier ticket of its cluster, but not an unrelated one
    assert tb.grade(t["T-099"], {**t["T-099"]["gold"], "duplicate_of": "T-081"}, events)["duplicate_of"]
    assert not tb.grade(t["T-099"], {**t["T-099"]["gold"], "duplicate_of": "T-003"}, events)["duplicate_of"]
    # a non-duplicate answered as a duplicate is wrong
    assert not tb.grade(t["T-001"], {**t["T-001"]["gold"], "duplicate_of": "T-000"}, events)["duplicate_of"]


def test_parse_answer():
    text = 'Thinking...\n{"category": "bug", "priority": "P2", "team": "Sharing", "duplicate_of": null}'
    assert tb.parse_answer(text)["team"] == "Sharing"
    assert tb.parse_answer("no json here") is None


def test_trace_with_a_secret_is_not_kept(tmp_path, monkeypatch):
    import pytest

    from memory_bench.modes.triage import _Hermes

    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "sk-secret-123")
    monkeypatch.setenv("TRIAGE_TRACE_DIR", str(tmp_path / "traces"))
    agent = _Hermes("hermes-none", "claude-haiku-5-5", "high")
    agent.home = tmp_path / "home"
    (agent.home / "logs").mkdir(parents=True)
    (agent.home / "logs" / "agent.log").write_text("request ok\n")
    (agent.home / ".env").write_text("CLAUDE_CODE_OAUTH_TOKEN=sk-secret-123\n")  # never copied
    agent._keep_trace()
    assert (agent.trace / "logs" / "agent.log").exists() and not (agent.trace / ".env").exists()
    (agent.home / "logs" / "agent.log").write_text("Authorization: Bearer sk-secret-123\n")
    with pytest.raises(RuntimeError, match="secret"):
        agent._keep_trace()
    assert len(list((tmp_path / "traces").iterdir())) == 1  # the leaking copy was removed


def test_skip_tickets_resumes_after_n_tickets():
    from memory_bench.modes.triage import skip_tickets
    ev = [{"type": "announcement", "id": "A1"}, {"type": "ticket", "id": "T1"}, {"type": "announcement", "id": "A2"},
          {"type": "ticket", "id": "T2"}, {"type": "ticket", "id": "T3"}]
    assert skip_tickets(ev, 0) == ev
    # the announcement after the last skipped ticket was not stored yet: it runs
    assert [e["id"] for e in skip_tickets(ev, 1)] == ["A2", "T2", "T3"]
    assert [e["id"] for e in skip_tickets(ev, 2)] == ["T3"]
    assert skip_tickets(ev, 5) == []
