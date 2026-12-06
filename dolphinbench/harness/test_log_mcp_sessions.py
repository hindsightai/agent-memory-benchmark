"""CL-Bench raw log (log_mcp.py --kind sessions): fill two episodes, read them back with each tool."""
import log_mcp as m


def test_sessions(tmp_path):
    db = str(tmp_path / "log.db")
    m.add_episode(db, 1, [{"role": "user", "content": "How many orders in 2023?"},
                          {"role": "assistant", "content": '{"action": "QUERY", "sql": "select count(*) from orders"}'},
                          {"role": "user", "content": "FEEDBACK: no such table: orders"}])
    m.add_episode(db, 2, [{"role": "user", "content": "Top customer?"}, {"role": "user", "content": "FEEDBACK: CORRECT"}])
    s = m.Sessions(db)
    assert s.sessions_list({})["totalSessions"] == 2
    assert s.sessions_search({"query": "orders"})["hits"][0]["sessionId"] == "episode_1"
    assert s.sessions_search({"query": "orders", "role": "assistant"})["hits"][0]["role"] == "assistant"
    assert s.sessions_read({"sessionId": "episode_1", "fromSeq": 2})["turns"][0]["content"].startswith("FEEDBACK")
    assert '"n": 3' in s.sessions_query({"sql": "select session_id, count(*) n from turns group by 1"})["text"]
    try:
        s.sessions_query({"sql": "with x as (select 1) delete from turns"})
        raise AssertionError("write allowed")
    except Exception as e:
        assert "readonly" in str(e) or "read-only" in str(e) or "attempt to write" in str(e), e
