"""Plan-only opportunity: lap time of the speed plan when one limit changes, on the Phase I line and on optimized lines."""
import sys,copy,numpy as np,scipy.sparse as sp,osqp
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[3]))
from concurrent.futures import ProcessPoolExecutor
from pilot.runner import load_config
from pilot.closedloop import Track
from pilot.reference import Reference,speed_plan
CAP=4.93906
def T(ref,cap=CAP,vc=8.4,a=4.0,d=None): 
    v=speed_plan(ref,cap,vc,a,d or a,friction_ellipse=True); return float(np.sum(ref.ds/v)),v
def opt(tk,lim,lam,iters=6,margin=.1):
    """Offset n from the centerline, |n| <= lim, minimizing curvature^2 + lam*slope^2, body at least ``margin`` from the walls."""
    xy=tk.geo.center_xy; c=Reference(xy[:,0],xy[:,1],ds=.25,smooth_sigma_m=.6,kappa_sigma_m=.6); N=c.n; h=c.ds
    nx,ny=-np.sin(c.psi),np.cos(c.psi); P=np.c_[c.x,c.y]
    hw=.31/2
    wd=np.array([tk.geo.ray_wall_distance(P,s*np.c_[nx,ny],cap=1.5) for s in (1,-1)])
    from scipy.ndimage import minimum_filter1d
    up,lo=[minimum_filter1d(np.minimum(lim,w-hw-margin),9,mode='wrap') for w in wd]; lo=-lo; 
    bad=lo>up; m=(lo+up)/2; lo[bad]=up[bad]=m[bad]
    I=sp.eye(N,format='csc'); R=sp.csc_matrix((np.ones(N),(np.arange(N),(np.arange(N)+1)%N)),(N,N))
    D1=(R-R.T)/(2*h); D2=(R-2*I+R.T)/h**2
    n=np.zeros(N)
    for _ in range(iters):
        X,Y=c.x+nx*n,c.y+ny*n; dx,dy=D1@X,D1@Y; q=(dx**2+dy**2)**1.5
        # curvature numerator linear in n with the tangent frozen
        A=sp.diags(dx/q)@D2@sp.diags(ny)-sp.diags(dy/q)@D2@sp.diags(nx); b=(dx*(D2@c.y)-dy*(D2@c.x))/q
        B=sp.vstack([D1@sp.diags(nx),D1@sp.diags(ny)]); e=np.r_[D1@c.x,D1@c.y]
        H=2*(A.T@A+lam*B.T@B)+1e-8*I; g=2*(A.T@b+lam*B.T@e)
        s=osqp.OSQP(); s.setup(sp.triu(H).tocsc(),g,I,lo,up,verbose=False,eps_abs=1e-5,eps_rel=1e-5,max_iter=20000); n=.3*n+.7*s.solve().x if _ else s.solve().x
    return Reference(c.x+nx*n,c.y+ny*n,ds=.1,smooth_sigma_m=.2,kappa_sigma_m=.6)
def one(t):
    tk=Track(load_config(track=t)); r=tk.ref; b,v=T(r); g=1.0489*9.81; out=[t,f"base {b:.2f}s  at-top {np.mean(v>8.39):.2f}"]
    for name,k in dict(vc9=dict(vc=9),vc10=dict(vc=10),vc12=dict(vc=12),ax494=dict(a=CAP),brake494=dict(d=CAP),ax494_vc10=dict(a=CAP,vc=10),ax494_vc12=dict(a=CAP,vc=12),
        cap90=dict(cap=CAP*9/8),cap90_ax_vc10=dict(cap=CAP*9/8,a=CAP*9/8,vc=10),known_mu1_all=dict(cap=.8*g,a=.8*g,vc=10),known_mu08_all=dict(cap=.8*.8*g,a=.8*.8*g,vc=10)).items(): out.append(f"{name:15s} {100*(T(r,**k)[0]/b-1):+6.1f}%")
    off=[]; xy=tk.geo.center_xy; c=Reference(xy[:,0],xy[:,1],ds=.1,smooth_sigma_m=.15,kappa_sigma_m=.3)
    i=None
    for x,yy in zip(r.x,r.y): s,e,i=c.project(x,yy,i,window=200) if i is not None else c.project(x,yy); off.append(e)
    out.append(f"phase1 line max offset {np.abs(off).max():.2f} m, half width {tk.half_width:.2f}")
    for lim,what in ((np.abs(off).max(),"same max offset as phase1"),(.845,"body 0.1 m inside the strip"),(1.1,"center of the car up to the edge")):
        rs=[]
        for l in (0,.003,.01,.03,.1):
            o=opt(tk,lim,l); g=[tk.geo.check(o.x[i],o.y[i],o.psi[i],np.arctan(.3302*o.kappa[i])) for i in range(0,o.n,2)]
            rs.append((T(o)[0],T(o,a=CAP,vc=10)[0],l,sum(q[1] for q in g),sum(q[0] for q in g)))
        ok=[q for q in rs if q[3]==0 and q[4]==0]; x=min(ok); y=min(ok,key=lambda q:q[1]); b10=T(r,a=CAP,vc=10)[0]
        out.append(f"line, {what} ({lim:.2f} m): base limits {100*(x[0]/b-1):+5.1f}% (lam {x[2]}); on ax494_vc10, against phase1 line {100*(y[1]/b10-1):+5.1f}%; {len(ok)} of 5 valid")
    return "\n  ".join(out)
if __name__=="__main__":
    with ProcessPoolExecutor(4) as ex:
        for o in ex.map(one,("Austin","Catalunya","Silverstone","Spielberg")): print(o,flush=True)
