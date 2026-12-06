"""Hatchery's raw-log memories as MCP servers Hermes can use.

`--kind log` (default): DolphinBench, below. `--kind sessions`: CL-Bench (benchmarks/cl-bench/sessions_sidecar.ts),
Hatchery's `multiSessionLog` library (lib/sessions.ts): every completed episode stored verbatim (user prompt,
assistant action JSON, `FEEDBACK: ...` observations), FTS5 porter unicode61, tools sessions_list / sessions_search /
sessions_read / sessions_query, same descriptions and policy. The CL runner fills it episode by episode with
`add_episode()` (Hatchery's writeSessionDb + syncSessionsToGlobalIndex, one index file instead of one DB per
session plus an index: the same rows, read the same way).

DolphinBench: Hatchery's DolphinBench raw-log memory (clavia-labs/agent-memory-benchmarks, benchmarks/dolphinbench/log.ts),
as an MCP server Hermes can use: one thread event log of the persona's user messages, read with Tardigrade's
`log` library methods (describe / search / query), same descriptions and the same policy as log.ts.

Events: one `MessageLog` event per user message, {"seq", "date", "content"} (run_log.py), position = seq - 1.
Table `events(position, type, event, record)`: event is the domain event as JSON, record the journal envelope.

  python log_mcp.py build --life-sim registry/personas/alex/life_sim.yaml --db alex.db
  python log_mcp.py serve --db alex.db          # stdio MCP server
"""
import argparse
import json
import sqlite3
from contextlib import closing
import sys

# log.ts LOG_POLICY / LOG_QUERY_POLICY / SEARCH_INDEX_POLICY
POLICY = {"maxResults": 30, "maxScanEvents": 1000, "maxRecordChars": 32768, "maxSamples": 2,
          "maxQueryChars": 8192, "maxSnippetTokens": 32}
MAX_RESULT_BYTES = 128_000
TYPE = "MessageLog"

DESCRIBE = ("Discover SQL table columns and event types. Omit type, or pass an empty string, for a paginated inventory; "
            "pass null for untagged events or provide an event type to retrieve its current declared JSON Schemas, observed "
            "field kinds, and sample records. Declarations and observed shapes are separate; historical events may differ. "
            "observedThrough and observedComplete bound the observed evidence. Continue inventories with nextCursor as "
            "cursor. Schemas and samples report text truncation.")
SEARCH = ("Search the calling thread's full event history using SQLite FTS5 MATCH syntax, including quoted phrases, AND, "
          "OR, NOT and prefix terms. Searches observed domain string values; private effect inputs are excluded. type "
          "optionally filters the event discriminator. from and through bound eligible matches, independently of "
          "maxScanEvents. Hits contain journal positions, event types, relevance scores and snippets; truncated reports "
          "additional character clipping. Lower scores rank first. indexedThrough reports the thread corpus used for "
          "ranking, which can extend beyond through after later searches. Use hit positions to retrieve complete events "
          "with query. more reports additional matches.")
QUERY = ("Execute one read-only SQLite SELECT over the event history. Use describe without a type to discover table "
         "columns and event types, then describe the relevant type to learn its JSON field schemas before constructing "
         "field predicates. event contains the domain event as JSON; record preserves the observed journal envelope. "
         "from and through bound the eligible history. Only the events table is readable; connection changes and "
         "PRAGMAs are rejected. Work limits fail explicitly and never return partial aggregates. Results contain columns "
         "and rows as JSON text, with explicit row and character truncation flags.")

SCHEMA = {"type": "object", "properties": {"seq": {"type": "integer"}, "date": {"type": "string"},
                                           "content": {"type": "string"}}, "required": ["seq", "date", "content"]}


def build(life_sim: str, db: str) -> None:
    import yaml
    sim = yaml.load(open(life_sim, encoding="utf-8"), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    con = sqlite3.connect(db)
    con.executescript("DROP TABLE IF EXISTS events; DROP TABLE IF EXISTS fts;"
                      "CREATE TABLE events(position INTEGER PRIMARY KEY, type TEXT, event TEXT, record TEXT);"
                      "CREATE VIRTUAL TABLE fts USING fts5(content, tokenize='porter unicode61');")
    seq = 0
    for s in sim["sessions"]:
        for text in s.get("messages", []):
            seq += 1
            ev = {"seq": seq, "date": str(s.get("narrative_date", "")), "content": str(text)}
            rec = {"position": seq - 1, "type": TYPE, "event": ev}
            con.execute("INSERT INTO events VALUES (?,?,?,?)", (seq - 1, TYPE, json.dumps(ev), json.dumps(rec)))
            con.execute("INSERT INTO fts(rowid, content) VALUES (?,?)", (seq - 1, f"{ev['date']} {ev['content']}"))
    con.commit()
    print(f"{seq} events -> {db}")


def _ro(db: str) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, check_same_thread=False)
    return con


def _clip(text: str, n: int) -> dict:
    return {"text": text[:n], "truncated": len(text) > n}


BOUNDS = {"from": {"type": ["integer", "null"], "minimum": 0}, "through": {"type": ["integer", "null"], "minimum": 0}}
TOOLS = {
    "log_describe": (DESCRIBE, {"type": ["string", "null"]}, {"cursor": {"type": ["integer", "null"], "minimum": 0},
                                                              "limit": {"type": ["integer", "null"], "minimum": 1}}, []),
    "log_search": (SEARCH, {"type": ["string", "null"]}, {"query": {"type": "string", "minLength": 1},
                                                          "limit": {"type": ["integer", "null"], "minimum": 1}, **BOUNDS},
                   ["query"]),
    "log_query": (QUERY, None, {"sql": {"type": "string", "minLength": 1}, **BOUNDS}, ["sql"]),
}


class Log:
    def __init__(self, db: str) -> None:
        self.db = db
        self.con = _ro(db)
        self.total = self.con.execute("SELECT count(*) FROM events").fetchone()[0]
        self.last = self.total - 1

    def _bounds(self, a: dict) -> tuple[int, int]:
        lo = a.get("from") or 0
        hi = a.get("through")
        return int(lo), int(self.last if hi is None else min(hi, self.last))

    def log_describe(self, a: dict) -> dict:
        t = a.get("type", "")
        out = {"table": {"name": "events", "columns": {"position": "INTEGER", "type": "TEXT", "event": "TEXT (JSON)",
                                                       "record": "TEXT (JSON)"}},
               "position": self.last, "declarationsAvailable": True, "observedThrough": self.last,
               "observedComplete": True, "totalTypes": 1, "nextCursor": None, "limit": a.get("limit") or 20,
               "policy": POLICY}
        if t == "":
            out["types"] = [{"type": TYPE, "declared": True, "observedCount": self.total, "schemas": [], "fields": {},
                             "samples": []}]
        elif t == TYPE:
            rows = self.con.execute("SELECT position, event FROM events ORDER BY position DESC LIMIT ?",
                                    (POLICY["maxSamples"],)).fetchall()
            out["types"] = [{"type": TYPE, "declared": True, "observedCount": self.total,
                             "schemas": [_clip(json.dumps(SCHEMA), POLICY["maxRecordChars"])],
                             "fields": {"seq": ["integer"], "date": ["string"], "content": ["string"]},
                             "samples": [{"position": p, **_clip(e, POLICY["maxRecordChars"])} for p, e in rows]}]
        else:
            out["types"] = []
        return out

    def log_search(self, a: dict) -> dict:
        lo, hi = self._bounds(a)
        n = min(a.get("limit") or POLICY["maxResults"], POLICY["maxResults"])
        hits = [] if a.get("type") not in (None, TYPE) else self.con.execute(
            "SELECT rowid, bm25(fts), snippet(fts, 0, '', '', '…', ?) FROM fts WHERE fts MATCH ? "
            "AND rowid BETWEEN ? AND ? ORDER BY bm25(fts) LIMIT ?",
            (POLICY["maxSnippetTokens"], a["query"], lo, hi, n + 1)).fetchall()
        return {"from": lo, "through": hi, "indexedThrough": self.last, "limit": n, "more": len(hits) > n,
                "hits": [{"position": p, "type": TYPE, "score": sc, "snippet": t, "truncated": False}
                         for p, sc, t in hits[:n]], "policy": POLICY}

    def log_query(self, a: dict) -> dict:
        s = a["sql"].strip().rstrip(";").strip()
        if len(s) > POLICY["maxQueryChars"]:
            raise ValueError("query exceeds maxQueryChars")
        if not s.lower().startswith(("select", "with")) or ";" in s:
            raise ValueError("only one read-only SELECT statement is allowed")
        lo, hi = self._bounds(a)
        c = _ro(self.db)
        ok = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, 33}  # 33 = SQLITE_RECURSIVE
        c.set_authorizer(lambda act, t, *_: sqlite3.SQLITE_OK if act in ok and t not in ("fts",) else sqlite3.SQLITE_DENY)
        prefix = f"WITH events AS (SELECT * FROM main.events WHERE position BETWEEN {lo} AND {hi})"
        final = f"{prefix}, {s[4:].lstrip()}" if s.lower().startswith("with") else f"{prefix} {s}"
        try:
            cur = c.execute(final)
            cols = [d[0] for d in cur.description or []]
            rows, size, more = [], 0, False
            for r in cur:
                size += len(json.dumps(r, default=str))
                if size > MAX_RESULT_BYTES:
                    more = True
                    break
                rows.append(list(r))
        finally:
            c.close()
        return {"from": lo, "through": hi, "queryPolicy": {"maxResultBytes": MAX_RESULT_BYTES},
                "text": json.dumps({"columns": cols, "rows": rows}, default=str), "truncated": more, "moreRows": more,
                "policy": POLICY}


# ---------------------------------------------------------------- CL-Bench: lib/sessions.ts (multiSessionLog)
S_POLICY = {"maxListResults": 50, "maxSearchResults": 25, "maxReadTurns": 60, "maxSqlRows": 100,
            "maxRecordChars": 32768, "maxQueryChars": 8192, "maxSnippetTokens": 32}
S_LIST = ("List past conversation sessions in chronological order with sessionIndex, sessionId, date, turnCount, and a "
          "short first-turn preview. Optionally filter by fromDate/toDate (YYYY/MM/DD prefix comparison) or paginate "
          "with cursor and limit.")
S_SEARCH = ("Full-text search across all past session logs using SQLite FTS5 MATCH syntax (porter unicode61 tokenizer; "
            "supports quoted phrases, AND, OR, NOT, prefix*). Lower scores rank better. Optionally filter by sessionIds, "
            "fromDate, toDate, or role. Use sessions_read with sessionId and seq to read surrounding context.")
S_READ = ("Read verbatim turns directly from a single session's SQLite database. Optionally specify fromSeq and toSeq "
          "(0-based turn indices) to read a window around a search hit.")
S_QUERY = ("Execute one read-only SQLite SELECT over the global synced session index. Available tables: "
           "sessions(session_id, session_index, date, turn_count, preview) and turns(session_id, session_index, date, "
           "seq, role, content). Useful for chronological sorting, counting, date-range scans, or LIKE queries.")
_NN, _POS, _STR = ({"type": ["integer", "null"], "minimum": 0}, {"type": ["integer", "null"], "minimum": 1},
                   {"type": ["string", "null"]})
S_TOOLS = {
    "sessions_list": (S_LIST, {"fromDate": _STR, "toDate": _STR, "cursor": _NN, "limit": _POS}, []),
    "sessions_search": (S_SEARCH, {"query": {"type": "string", "minLength": 1},
                                   "sessionIds": {"type": ["array", "null"], "items": {"type": "string"}},
                                   "fromDate": _STR, "toDate": _STR,
                                   "role": {"type": ["string", "null"], "enum": ["user", "assistant", None]},
                                   "limit": _POS}, ["query"]),
    "sessions_read": (S_READ, {"sessionId": {"type": "string", "minLength": 1}, "fromSeq": _NN, "toSeq": _NN,
                               "limit": _POS}, ["sessionId"]),
    "sessions_query": (S_QUERY, {"sql": {"type": "string", "minLength": 1}}, ["sql"]),
}


def add_episode(db: str, episode: int, turns: list[dict]) -> None:
    """One completed episode into the index (writeSessionDb + syncSessionsToGlobalIndex)."""
    con = sqlite3.connect(db)
    con.executescript(
        "CREATE TABLE IF NOT EXISTS sessions(session_id TEXT PRIMARY KEY, session_index INTEGER NOT NULL, "
        "date TEXT NOT NULL, turn_count INTEGER NOT NULL, preview TEXT NOT NULL);"
        "CREATE TABLE IF NOT EXISTS turns(id INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL, "
        "session_index INTEGER NOT NULL, date TEXT NOT NULL, seq INTEGER NOT NULL, role TEXT NOT NULL, "
        "content TEXT NOT NULL, UNIQUE(session_id, seq));"
        "CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(content, content='turns', content_rowid='id', "
        "tokenize='porter unicode61');")
    if not turns:  # no episode: just the empty tables, so the server can open the log before the first one
        con.close()
        return
    sid = f"episode_{episode}"
    preview = f"{turns[0]['role']}: {turns[0]['content']}"[:160] if turns else ""
    with con:
        con.execute("INSERT OR REPLACE INTO sessions VALUES (?,?,?,?,?)", (sid, episode, sid, len(turns), preview))
        for i, t in enumerate(turns):
            cur = con.execute("INSERT OR IGNORE INTO turns(session_id, session_index, date, seq, role, content) "
                              "VALUES (?,?,?,?,?,?)", (sid, episode, sid, i, t["role"], t["content"]))
            if cur.rowcount:
                con.execute("INSERT INTO turns_fts(rowid, content) VALUES (?,?)", (cur.lastrowid, t["content"]))
    con.close()


class Sessions:
    def __init__(self, db: str) -> None:
        self.db = db

    def _con(self) -> sqlite3.Connection:  # per call: the runner adds episodes between questions
        return _ro(self.db)

    def sessions_list(self, a: dict) -> dict:
        where, params = [], []
        if a.get("fromDate"):
            where.append("date >= ?"), params.append(a["fromDate"])
        if a.get("toDate"):
            where.append("date <= ?"), params.append(a["toDate"] + "\uffff")
        clause = f"WHERE {' AND '.join(where)}" if where else ""
        cursor, limit = a.get("cursor") or 0, min(a.get("limit") or S_POLICY["maxListResults"], S_POLICY["maxListResults"])
        with closing(self._con()) as c:
            total = c.execute(f"SELECT COUNT(*) FROM sessions {clause}", params).fetchone()[0]
            rows = c.execute(f"SELECT session_index, session_id, date, turn_count, preview FROM sessions {clause} "
                             "ORDER BY session_index LIMIT ? OFFSET ?", (*params, limit, cursor)).fetchall()
        return {"totalSessions": total, "sessions": [{"sessionIndex": i, "sessionId": s, "date": d, "turnCount": n,
                                                      "preview": p} for i, s, d, n, p in rows],
                "nextCursor": cursor + len(rows) if cursor + len(rows) < total else None, "policy": S_POLICY}

    def sessions_search(self, a: dict) -> dict:
        if len(a["query"]) > S_POLICY["maxQueryChars"]:
            raise ValueError(f"Query exceeds maxQueryChars {S_POLICY['maxQueryChars']}")
        where, params = ["turns_fts MATCH ?"], [a["query"]]
        if a.get("sessionIds"):
            where.append(f"t.session_id IN ({', '.join('?' * len(a['sessionIds']))})"), params.extend(a["sessionIds"])
        if a.get("fromDate"):
            where.append("t.date >= ?"), params.append(a["fromDate"])
        if a.get("toDate"):
            where.append("t.date <= ?"), params.append(a["toDate"] + "\uffff")
        if a.get("role"):
            where.append("t.role = ?"), params.append(a["role"])
        limit = min(a.get("limit") or S_POLICY["maxSearchResults"], S_POLICY["maxSearchResults"])
        with closing(self._con()) as c:
            rows = c.execute(
                "SELECT t.session_id, t.session_index, t.date, t.seq, t.role, bm25(turns_fts) AS score, "
                f"snippet(turns_fts, 0, '[', ']', '...', {S_POLICY['maxSnippetTokens']}) FROM turns_fts "
                f"JOIN turns t ON t.id = turns_fts.rowid WHERE {' AND '.join(where)} ORDER BY score LIMIT ?",
                (*params, limit + 1)).fetchall()
        return {"hits": [{"sessionId": s, "sessionIndex": i, "date": d, "seq": q, "role": r, "score": sc,
                          "snippet": _clip(sn, S_POLICY["maxRecordChars"])["text"],
                          "truncated": len(sn) > S_POLICY["maxRecordChars"]}
                         for s, i, d, q, r, sc, sn in rows[:limit]], "more": len(rows) > limit, "policy": S_POLICY}

    def sessions_read(self, a: dict) -> dict:
        with closing(self._con()) as c:
            meta = c.execute("SELECT session_id, session_index, date, turn_count FROM sessions WHERE session_id = ?",
                             (a["sessionId"],)).fetchone()
            if not meta:
                raise ValueError(f"Unknown sessionId: {a['sessionId']}")
            lo = a.get("fromSeq") or 0
            hi = meta[3] if a.get("toSeq") is None else a["toSeq"]
            limit = min(a.get("limit") or S_POLICY["maxReadTurns"], S_POLICY["maxReadTurns"])
            rows = c.execute("SELECT seq, role, content FROM turns WHERE session_id = ? AND seq >= ? AND seq <= ? "
                             "ORDER BY seq LIMIT ?", (a["sessionId"], lo, hi, limit + 1)).fetchall()
        turns, left = [], S_POLICY["maxRecordChars"]
        for seq, role, content in rows[:limit]:
            cl = _clip(content, max(256, left))
            left = max(0, left - len(cl["text"]))
            turns.append({"seq": seq, "role": role, "content": cl["text"], "truncated": cl["truncated"]})
        return {"sessionId": meta[0], "sessionIndex": meta[1], "date": meta[2], "turnCount": meta[3],
                "turns": turns, "more": len(rows) > limit, "policy": S_POLICY}

    def sessions_query(self, a: dict) -> dict:
        s = a["sql"].strip()
        if len(s) > S_POLICY["maxQueryChars"]:
            raise ValueError(f"SQL exceeds maxQueryChars {S_POLICY['maxQueryChars']}")
        if not s.lower().startswith(("select", "with")):
            raise ValueError("Only read-only SELECT or WITH queries are allowed")
        with closing(self._con()) as c:  # mode=ro: writes fail in SQLite itself
            cur = c.execute(s)
            cols = [d[0] for d in cur.description or []]
            rows = cur.fetchmany(S_POLICY["maxSqlRows"] + 1)
        text = json.dumps({"columns": cols, "rows": [dict(zip(cols, r)) for r in rows[:S_POLICY["maxSqlRows"]]]},
                          default=str)
        cl = _clip(text, S_POLICY["maxRecordChars"])
        return {"text": cl["text"], "truncated": cl["truncated"], "moreRows": len(rows) > S_POLICY["maxSqlRows"],
                "policy": S_POLICY}


def serve(db: str, kind: str = "log") -> None:
    import anyio
    from mcp import types
    from mcp.server.lowlevel import Server
    from mcp.server.stdio import stdio_server
    log, server = (Log(db) if kind == "log" else Sessions(db)), Server("log")
    tools = ({n: (d, {**({"type": t} if t else {}), **p}, r) for n, (d, t, p, r) in TOOLS.items()} if kind == "log"
             else S_TOOLS)

    @server.list_tools()
    async def list_tools() -> list[types.Tool]:
        return [types.Tool(name=name, description=desc, inputSchema={"type": "object", "properties": p, "required": req})
                for name, (desc, p, req) in tools.items()]

    @server.call_tool()
    async def call_tool(name: str, args: dict) -> list[types.TextContent]:
        try:
            res = json.dumps(getattr(log, name)(args or {}), default=str)
        except Exception as e:  # the agent sees the error, as the library's typed error
            res = json.dumps({"error": f"{type(e).__name__}: {e}"})
        return [types.TextContent(type="text", text=res)]

    async def main() -> None:
        async with stdio_server() as (r, w):
            await server.run(r, w, server.create_initialization_options())
    anyio.run(main)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--life-sim", required=True)
    b.add_argument("--db", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--db", required=True)
    s.add_argument("--kind", choices=("log", "sessions"), default="log")
    a = ap.parse_args()
    build(a.life_sim, a.db) if a.cmd == "build" else serve(a.db, a.kind)
    sys.exit(0)
