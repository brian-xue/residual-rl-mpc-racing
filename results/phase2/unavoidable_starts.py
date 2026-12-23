"""P2 starts that hit a wall whatever is done, without any controller (docs/phase2_benchmark.md).

Six constant commands per start: steering straight, full left or full right, each with and without 5 m/s^2 of braking. A start
counts if all six hit a wall within 0.6 s. A controller can vary its command, so a few of these can still be saved.

    PYTHONPATH=. uv run python results/phase2/unavoidable_starts.py
"""
from concurrent.futures import ProcessPoolExecutor
from pilot import bench
from pilot.control import Command
from pilot.runner import run
class Const:
    name="const"
    def __init__(s,d,a): s.d,s.a=d,a
    def reset(s,*_): pass
    def act(s,o): return Command(s.d,s.a)
P=["v8.4_a4_b4","v10_a4_b4","v10_a4.94_b4.94","v12_a4.94_b4.94","v14_a4.94_b4.94"]
def one(t):
    tk=bench.bench_track(t); dr=bench.scenarios_of(t)["p2_draws"]; out={}
    for p in P:
        k=bench.with_plan(tk,bench.plans()[p]); bad=[]
        for d in dr.itertuples():
            if not any(run(k,Const(st,a),8.0,d.mu_scale,d.s,ey0=d.ey0,epsi0=d.epsi0,dv0=d.dv0,duration=.6).metrics["outcome"]!="wall_collision" for st in (0,.4189,-.4189) for a in (0,-5.)): bad.append(d.draw)
        out[p]=bad
    return t,out
if __name__=="__main__":
    with ProcessPoolExecutor(8) as ex: r=dict(ex.map(one,bench.spec()["tracks"]["dev"]+bench.spec()["tracks"]["val"]))
    for p in P: print(p,"dev",sum(len(r[t][p]) for t in bench.spec()["tracks"]["dev"]),"of 400  val",sum(len(r[t][p]) for t in bench.spec()["tracks"]["val"]),"of 600", {t:r[t][p] for t in ("Austin","Silverstone","Spielberg")})
