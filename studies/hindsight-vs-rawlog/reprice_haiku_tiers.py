"""Re-price Hermes' logged Haiku 5.5 calls with the >100K-prompt tier. Usage: reprice.py LOGFILE..."""
import re,sys
L=re.compile(r"API call #\d+: model=(\S+) .*?in=(\d+) out=(\d+).*?(?:cache=(\d+)/\d+[^w]*)?(?:write=(\d+))?(?: id=|$)")
B={"in":.10,"cr":.01,"cw":.125,"out":.50}; LONG={"in":.50,"cr":.05,"cw":.625,"out":2.50}
def price(i,o,cr,cw,p): return ((i-cr-cw)*p["in"]+cr*p["cr"]+cw*p["cw"]+o*p["out"])/1e6
def run(files):
    n=big=0; flat=tier=0.0; seen=set()
    for f in files:
        for line in open(f,errors="replace"):
            m=L.search(line)
            if not m or "haiku" not in m[1]: continue
            mid=line.rsplit("id=",1)[-1].strip()
            if mid in seen: continue
            seen.add(mid)
            i,o,cr,cw=int(m[2]),int(m[3]),int(m[4] or 0),int(m[5] or 0)
            n+=1; f0=price(i,o,cr,cw,B); flat+=f0
            if i>100_000: big+=1; tier+=price(i,o,cr,cw,LONG)
            else: tier+=f0
    return n,big,flat,tier
assert abs(price(200_000,0,0,0,LONG)-0.10)<1e-12
if __name__=="__main__":
    n,big,flat,tier=run(sys.argv[1:]); print(f"calls {n} over100k {big} ({big/max(n,1):.0%}) flat ${flat:.2f} tiered ${tier:.2f} x{tier/max(flat,1e-9):.2f}")
