import json, sqlite3, statistics as st, sys
from memory_bench.dataset import triagebench as tb
trace=sys.argv[1]
events=tb.stream(sys.argv[3] if len(sys.argv)>3 else "stream"); byid={e["id"]:e for e in events if e["type"]=="ticket"}
db=sqlite3.connect(f"{trace}/state.db")
sess={}
for sid,role,c,ts,tc in db.execute("select session_id, role, content, timestamp, tool_calls from messages order by id"):
    sess.setdefault(sid,[]).append((role,c or "",ts,tc))
out={}
for sid,ms in sess.items():
    if not ms[0][1].startswith("Ticket T-"): continue
    tid=ms[0][1].split(",")[0][7:]; ans=None; t0=ms[0][2]; t1=t0; calls=0
    for role,c,ts,tc in ms:
        if role=="user" and c.startswith("Resolution"): break
        if role=="assistant":
            ans=tb.parse_answer(c) or ans; t1=ts
            calls+=len(json.loads(tc)) if tc else 0
    f=tb.grade(byid[tid],ans,events)
    out[tid]={"answer":ans,"correct":all(f.values()),"seconds":t1-t0,"tool_calls":calls,"sid":sid}
json.dump(out,open(sys.argv[2],"w"))
print(len(out),"graded; correct", f"{sum(v['correct'] for v in out.values())/len(out):.1%}", "p50 s", round(st.median(v["seconds"] for v in out.values()),1))
