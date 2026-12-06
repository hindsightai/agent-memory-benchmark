"""Time from the question arriving to the reply being ready, per DolphinBench test, from Hermes' agent.log in each result:
'agent.turn_context: conversation turn' (message picked up, after process start-up, before auto-recall) ->
'conversation_loop: Turn ended'. Start-up (process, plugin and MCP init) is excluded: a long-running agent pays it once.
    python3 turn_latency.py runs/hfinal-hs runs/hfinal-rawlog"""
import datetime as D, glob, json, re, statistics as S, sys
TS = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}) .*?(conversation turn:|Turn ended:|API call #\d+)")
def turn(path):
    r = json.load(open(path)); start = end = first_call = None
    for line in r["transcript"][r["transcript"].find("===LOGS"):].splitlines():
        m = TS.match(line)
        if not m: continue
        t = D.datetime.strptime(m[1], "%Y-%m-%d %H:%M:%S,%f").timestamp()
        if m[2] == "conversation turn:" and start is None: start = t
        elif m[2] == "Turn ended:": end = t
        elif first_call is None: first_call = t
    return (end - start, first_call - start) if start and end and first_call else None
def pct(xs, p): xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]
assert pct([1, 2, 3, 4], .5) == 3
for d in sys.argv[1:]:
    rows = [x for x in map(turn, sorted(glob.glob(d + "/*.json"))) if x]
    tot, first = [a for a, _ in rows], [b for _, b in rows]
    print(f"{d}: n={len(rows)}  turn s mean {S.mean(tot):.1f} p50 {pct(tot,.5):.1f} p90 {pct(tot,.9):.1f}  |  "
          f"until first model reply mean {S.mean(first):.1f} p50 {pct(first,.5):.1f}")
