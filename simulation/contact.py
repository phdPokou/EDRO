"""Variable-radius response check for scalar signed loadings, including unit tests."""
from core import *
import pandas as pd
def varying(m,a,p,e):
    # row-specific budgets; do not use plateau classifications in this solve
    l=(grad(m,a,p)-e).clamp_min(-1);u=(grad(m,a,p)+e).clamp_max(1)
    for _ in range(48):
        z=(l+u)/2
        q=support(p,-m-a*slope(m,a,z)[:,None],e[:,None])
        right=grad(m,a,q)>z
        l=T.where(right,z,l);u=T.where(right,u,z)
    q,h,L=tangent(m,a,p,e[:,None],l);r,k,U=tangent(m,a,p,e[:,None],u)
    left=(u-k).clamp_min(0);right=(h-l).clamp_min(0)
    w=(left/(left+right).clamp_min(1e-300))[:,None]
    mix=w*q+(1-w)*r;val=risk(m,a,mix)
    check(float((mean((mix-p).abs())-e).max())<=1e-10,'budget')
    check(float((T.minimum(L,U)-val).abs().max())<1e-9,'variable dual')
    return val
def contact(m,a,p,tol=1e-9):
    check(m.ndim==2 and bool((a.abs()==1).all()),'expected unit scalar rows')
    v,_,q=exact(m,a,p,1.,steps=48)
    z=grad(m,a,q);price=-m-a*slope(m,a,z)[:,None]
    ties=price.abs()<=tol
    q0=T.where(ties,p,(price>0).double())
    d0=mean((q0-p).abs());delta=grad(m,a,q0)-z
    rad=d0+delta.abs()
    margin=T.where(ties,T.inf,price.abs()).amin(-1)
    linear=T.where(q0!=p,price.abs(),T.inf).amin(-1)
    check(bool((rad>1e-10).all()),'zero radius outside this diagnostic')
    quad=delta.abs()>1e-8
    # h is below the sufficient local radius in the quadratic regime
    h=T.minimum(T.full_like(rad,.001),T.minimum(rad/2,T.where(quad,
                T.minimum(delta.abs()/2,margin/(8*ETA)),rad/2)))
    check(bool((h>0).all()),'step')
    short=v-varying(m,a,p,rad-h)
    z1=z+h*delta.sign()
    def psi(z):
        return static(m-ETA*a*z[:,None],p)-static(m,p)+ETA*z*(grad(m,a,p)-z)
    pred=psi(z)-psi(z1)+slope(m,a,z)*(z1-z)
    # linear residual must lie between 0 and eta h^2
    residual=T.where(quad,(short-pred).abs(),T.maximum(linear*h-short,short-linear*h-ETA*h*h).clamp_min(0))
    check(float(residual.max())<=1e-9,'contact failed')
    return dict(radius=rad,face=d0,quadratic=quad,h=h,loss=short,predicted_lower=T.where(quad,pred,linear*h),
        predicted_upper=T.where(quad,pred,linear*h+ETA*h*h),violation=residual)
def run(root,mode):
    dev=device(mode);meta=json.loads((root/'manifest.json').read_text());frames=[]
    for f in sorted(root.glob('inputs*.npz')):
        check(meta['data'][f.name]==sha(f),'inputs')
        raw=np.load(f);seed=int(f.stem[6:])
        m,a,y,u=[tensor(raw[k],dev).reshape(-1,12) for k in ('m','a','truth','u')]
        p=T.where(u<.2,1-y,y)
        d=contact(m,a,p);other=contact(m,a,p,1e-7)
        check(bool((d['quadratic']==other['quadratic']).all()),'unstable class')
        tab=pd.DataFrame({k:v.tolist() for k,v in d.items()})
        tab['seed']=seed;tab['menu']=tab.index//8;tab['action']=tab.index%8;frames.append(tab)
    df=pd.concat(frames);out=root/'contact.csv';df.to_csv(out,index=False)
    report=dict(device=dev,n=len(df),quadratic=int(df.quadratic.sum()),linear=int((~df.quadratic).sum()),
        max_violation=float(df.violation.max()),min_h=float(df.h.min()),source=sha(out),code=sha(__file__))
    save(root/'contact.json',report);print(report)
if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else 'auto')
