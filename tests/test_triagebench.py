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
    assert {e["kind"] for e in events if e["type"] == "ticket"} == set(tb.KINDS)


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
