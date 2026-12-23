"""Exploratory probe: 4 known tracks, start 0, planner limits changed, both controllers frozen."""
import sys,os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="1"
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3]))
import numpy as np,pandas as pd
from concurrent.futures import ProcessPoolExecutor
from pilot.runner import load_config,run,standard_starts
from pilot.closedloop import Track
from pilot.control import make_controller
from pilot.checkpoints import find
C=4.93906
V=dict(base={},vc9=dict(v_cap=9.),vc10=dict(v_cap=10.),ax494=dict(a_acc=C,a_dec=C),ax494_vc10=dict(a_acc=C,a_dec=C,v_cap=10.),cap556=dict(a_lat_cap=C*9/8))
def one(a):
    t,vn=a; out=[]; base=Track(load_config(track=t)); st=standard_starts(base)[0]
    cfg=load_config(track=t); cfg["speed_plan"].update(V[vn]); tk=Track(cfg)
    for c in ("slip-mpc","slip-rl"):
        ctl=make_controller(c,cfg,find(2) if c=="slip-rl" else None)
        for mu in (1.0,.8,.6):
            m=run(tk,ctl,8.0,mu,st).metrics; out.append(dict(track=t,plan=vn,ctl=c,mu=mu,**{k:m[k] for k in("outcome","safe","lap_time","max_ey","rms_ey","vmax","fail_s","solver_failures")}))
    return out
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex: d=pd.DataFrame(sum(ex.map(one,[(t,v) for t in("Austin","Catalunya","Silverstone","Spielberg") for v in V]),[]))
    d.to_csv(sys.argv[1],index=False)
    b=d[(d.plan=="base")].set_index(["track","ctl","mu"]).lap_time; d["rel"]=[100*(r.lap_time/b.get((r.track,r.ctl,r.mu),np.nan)-1) if r.safe else np.nan for r in d.itertuples()]
    print(d.groupby(["plan","ctl","mu"],sort=False).agg(safe=("safe","sum"),rel=("rel","mean"),max_ey=("max_ey","max"),rms=("rms_ey","mean"),vmax=("vmax","max")).round(3).to_string())
    print(d[~d.safe].to_string())
