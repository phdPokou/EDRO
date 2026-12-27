"""Diagnostic at |x_i|=1. Tie tolerance is numerical, not a proof of equality."""
from core import *
import pandas as pd
def radius(m,a,p,eta=ETA,tol=1e-8):
    check(eta<8 and bool((a.abs()==1).all()),'requires unit scalar loadings')
    lower,upper,q=exact(m,a,p,1.,eta,steps=46)
    z=grad(m,a,q)
    w=-m-a*slope(m,a,z,eta)[...,None]
    tied=w.abs()<=tol
    q0=T.where(tied,p,(w>0).double())
    target=grad(m,a,q0)-z
    direction=target.sign()[...,None]*a
    cap=tied*T.where(direction>0,1-p,p)
    left=(p.shape[-1]*target.abs()[...,None]-cap.cumsum(-1)+cap).clamp_min(0)
    closest=q0+direction*T.minimum(left,cap)
    check(float((grad(m,a,closest)-z).abs().max())<1e-9,'moment')
    check(float((upper-risk(m,a,closest,eta)).abs().max())<1e-9,'value')
    return mean((closest-p).abs()),lower
if __name__=='__main__':
    root=Path(sys.argv[1]);meta=json.loads((root/'manifest.json').read_text())
    dev=device(meta['device']);rows=[]
    for f in sorted(root.glob('inputs*.npz')):
        check(meta['data'][f.name]==sha(f),'inputs')
        raw=np.load(f);seed=int(f.stem[6:])
        m,a,y,u=[tensor(raw[k],dev) for k in ('m','a','truth','u')]
        p=T.where(u<.2,1-y,y)
        d,v=radius(m,a,p)
        d2,_=radius(m,a,p,tol=1e-10)
        check(float((d-d2).abs().max())<1e-9,'ambiguous tie')
        for e in [.08,.32,.5]:
            low,high,q=exact(m,a,p,e)
            for i,(r,delta,mass) in enumerate(zip(d.flatten().tolist(),(v-low).flatten().tolist(),mean((q-p).abs()).flatten().tolist())):
                rows.append(dict(seed=seed,menu=i//8,action=i%8,radius=r,e=e,discrepancy=delta,used=mass))
    t=pd.DataFrame(rows)
    check(t.loc[t.radius<=t.e,'discrepancy'].abs().max()<1e-8 if (t.radius<=t.e).any() else True,'plateau')
    sub=t[t.radius>t.e+1e-7]
    check(sub.empty or (sub.e-sub.used).abs().max()<1e-7,'slack')
    t.to_csv(root/'plateau.csv',index=False)
    save(root/'plateau.json',dict(sha256=sha(root/'plateau.csv'),status='PASS',med=float(t.radius.median())))
    print(t.groupby('e').discrepancy.count(),t[t.radius<=t.e].groupby('e').size(),t.radius.median())
