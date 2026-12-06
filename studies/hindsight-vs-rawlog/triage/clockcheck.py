import sqlite3, sys, json
from datetime import datetime
from zoneinfo import ZoneInfo
from memory_bench.dataset import triagebench as tb
for trace in sys.argv[2:]:
    ev = {e["id"]: e for e in tb.stream(sys.argv[1]) if e["type"] == "ticket"}
    db = sqlite3.connect(f"{trace}/state.db")
    bad = n = 0; first_bad = None
    for c, ts in db.execute("select content, timestamp from messages where role='user' and content like 'Ticket T-%' order by id"):
        tid = c.split(",")[0][7:]
        if tid not in ev: continue
        n += 1
        d = datetime.fromtimestamp(ts, ZoneInfo("Europe/Berlin")).date().isoformat()
        if d != ev[tid]["date"]:
            bad += 1; first_bad = first_bad or (tid, ev[tid]["date"], d)
    print(trace.split("/")[-1], f"{n} tickets, wrong clock on {bad}", "first:", first_bad)
