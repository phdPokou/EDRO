"""One shared logistic head per action. Last axis indexes comparison strata."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[k]='1'
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import torch as T
import numpy as np
from pathlib import Path
import sys,time,json,hashlib,platform
from datetime import datetime,timezone
from scipy.optimize import minimize
from scipy.special import expit
from torch.nn.functional import softplus
ETA=3.; EPS=.08; NOISE=(0.,.1,.2,.3,.4); GRID=(0.,.02,.04,.08,.16,.32,.5)
def check(test,msg):
    if not test:raise ValueError(msg)
def sha(f):
    with open(f,'rb') as fp:return hashlib.file_digest(fp,'sha256').hexdigest()
def save(f,x):
    f=Path(f);tmp=f.with_suffix(f.suffix+'.tmp')
    tmp.write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,indent=2),encoding='utf8')
    tmp.replace(f)
def logbook(d):
    t=time.monotonic()
    def event(phase,seed=0,iteration=0,metric=None,status='OK'):
        s=json.dumps(dict(phase=phase,seed=seed,iteration=iteration,metric=metric,seconds=round(time.monotonic()-t,5),status=status),allow_nan=False)
        with (d/'events.jsonl').open('a',encoding='utf8') as fp:fp.write(s+'\n')
        print(s,flush=True)
    def err(k,v,tb):
        event('abort',metric=str(v),status='FAILED');sys.__excepthook__(k,v,tb)
    sys.excepthook=err
    return event
def device(mode):
    T.set_num_threads(1);T.use_deterministic_algorithms(True)
    use=mode!='cpu' and T.cuda.is_available()
    if mode=='cuda':check(use,'CUDA unavailable')
    if use:T.cuda.reset_peak_memory_stats()
    return 'cuda' if use else 'cpu'
def tensor(x,dev='cpu'):return T.as_tensor(x,device=dev,dtype=T.float64)
def mean(x):return x.mean(-1)
def grad(m,a,q):return mean(a*(m.sigmoid()-q))
def static(m,q):return mean(softplus(m)-q*m)
def update(m,a,q,eta=ETA):return m-eta*grad(m,a,q)[...,None]*a
def risk(m,a,q,eta=ETA):return static(update(m,a,q,eta),q)
def slope(m,a,g,eta=ETA):
    return -2*eta*g+eta*mean(a*(m.sigmoid()-(m-eta*g[...,None]*a).sigmoid()))
def support(p,w,e):
    # maximize mean(w*q) over mean absolute shift <= e
    order=T.argsort(w.abs(),dim=-1,descending=True,stable=True)
    cap=T.where(w>0,1-p,T.where(w<0,p,0.)).gather(-1,order)
    left=(e*p.shape[-1]-(cap.cumsum(-1)-cap)).clamp_min(0)
    return p+w.sign()*T.zeros_like(p).scatter(-1,order,T.minimum(left,cap))
def tangent(m,a,p,e,g,eta=ETA):
    s=slope(m,a,g,eta)
    q=support(p,-m-s[...,None]*a,e)
    h=grad(m,a,q)
    z=m-eta*g[...,None]*a
    val=static(z,q)+eta*g*(h-g)+s*(h-g)
    return q,h,val
def validate(m,a,p,e,eta):
    check(m.shape==a.shape==p.shape and m.shape[-1]>0 and 0<=e<=1 and 0<eta<=8,'dimensions or step')
    check(bool((T.isfinite(m)&(a.abs()<=1)&(p>=0)&(p<=1)).all()),'inputs')
def exact(m,a,p,e=EPS,eta=ETA,steps=39,verify=True):
    if verify:validate(m,a,p,e,eta)
    g=grad(m,a,p);l=(g-e).clamp_min(-1);u=(g+e).clamp_max(1)
    for _ in range(steps):
        mid=(l+u)*.5
        s=slope(m,a,mid,eta)
        q=support(p,-m-s[...,None]*a,e)
        right=grad(m,a,q)>mid
        l=T.where(right,mid,l);u=T.where(right,u,mid)
    ql,h,lval=tangent(m,a,p,e,l,eta)
    qr,k,uval=tangent(m,a,p,e,u,eta)
    # endpoint residuals h-l >= 0 and k-u <= 0, mix to zero residual
    left=(u-k).clamp_min(0);right=(h-l).clamp_min(0)
    w=left/(left+right).clamp_min(1e-300)
    q=w[...,None]*ql+(1-w[...,None])*qr
    lower=risk(m,a,q,eta);upper=T.minimum(lval,uval)
    if verify:
        check(bool(((q>=-1e-10)&(q<=1+1e-10)).all()) and float(mean((q-p).abs()).max())<=e+1e-10,'budget')
        check(float((upper-lower).min())>=-1e-10 and float((upper-lower).max())<=4*eta*2*e*2**(-steps)+1e-10,'gap')
    return lower,upper,q
def screen(m,a,p,e=EPS,eta=ETA):
    q,h,upper=tangent(m,a,p,e,grad(m,a,p),eta)
    lower=risk(m,a,q,eta)
    return lower,upper,q
def adaptive(m,a,p,e=EPS,eta=ETA,tol=1e-9):
    validate(m,a,p,e,eta)
    lo,up,_=screen(m,a,p,e,eta)
    k=up.argmin(-1)
    mask=lo<=up.amin(-1,keepdim=True)+tol
    amb=mask.sum(-1)>1
    refine=amb[...,None]&mask
    low=lo.clone();high=up.clone()
    if bool(refine.any()):
        low[refine],high[refine],_=exact(m[refine],a[refine],p[refine],e,eta)
    best=high.argmin(-1)
    cert=high.amin(-1)-low.amin(-1)
    # a single contender certifies choice even when its value is not known
    cert=T.where(amb,cert,T.zeros_like(cert))
    return best,refine,cert
def fast(m,a,p,e=EPS,eta=ETA):
    # Tangent to first order lookahead F0 - eta G^2 at the observed gradient.
    g=grad(m,a,p);q=support(p,-m+2*eta*g[...,None]*a,e)
    return static(m,q)+eta*g*g-2*eta*g*grad(m,a,q),q
def slsqp(m,a,p,e=EPS,eta=ETA,kind='coupled',G=100,K=9):
    m,a,p=map(lambda x:np.asarray(x,float),(m,a,p))
    check(m.ndim==1 and len(m)>0 and kind in ('coupled','ssapo') and G>=1,'SLSQP')
    if kind=='coupled':G=len(m)
    total=0.;its=0
    for start in range(0,len(m),G):
        x,b,y=(v[start:start+G] for v in (m,a,p));n=len(x)
        if kind=='ssapo':
            knots=np.linspace(-3,3,K)
            def approx(t):
                return np.max(np.logaddexp(0,-knots)-expit(-knots)*(t[:,None]-knots),axis=-1)
            plus,minus=approx(x),approx(-x)
        def fun(v):
            q=y+v[:n]-v[n:]
            if kind=='ssapo':loss=minus+q*(plus-minus);d=plus-minus
            else:
                g=np.mean(b*(expit(x)-q));z=x-eta*b*g
                loss=np.logaddexp(0,z)-q*z
                d=-z+eta*b*np.mean(b*(expit(z)-q))
            return -loss.mean(),np.r_[-d,d]/n
        caps=np.r_[1-y,y]
        if e==0:total-=fun(np.zeros(2*n))[0]*n;continue
        res=minimize(fun,np.zeros(2*n),jac=True,method='SLSQP',bounds=list(zip(np.zeros(2*n),caps)),
            constraints={'type':'ineq','fun':lambda v:n*e-v.sum(),'jac':lambda v:-np.ones(2*n)},
            options={'maxiter':600,'ftol':1e-11})
        check(res.success and res.x.sum()<=n*e+1e-7 and max(res.x-caps)<=1e-8 and min(res.x)>=-1e-8,'SLSQP '+res.message)
        total-=res.fun*n;its+=res.nit
    return total/len(m),its
def scores(m,a,p,e=EPS):
    v,up,q=exact(m,a,p,e)
    g=grad(m,a,p);fpo=static(m,p)-ETA*g*g
    w=static(m,p)+e*T.sqrt(mean((m.sigmoid()-p)**2))
    qs=support(p,-m,e)
    look,ql=fast(m,a,p,e)
    vals={'Myopic':static(m,p),'FPO':fpo,'WDPO':w,'Static':static(m,qs),'Lookahead':look,'E-DRO':v}
    vals['Frozen']=static(m,qs)+risk(m,a,p)-static(m,p)
    return vals,q,ql,qs
def select(m,a,p,e=EPS):
    vals,q,ql,qs=scores(m,a,p,e)
    ss=[slsqp(x.cpu(),b.cpu(),y.cpu(),e,kind='ssapo')[0] for x,b,y in zip(m,a,p)]
    vals['SSAPO']=tensor(ss,m.device)
    return {k:int(v.argmin()) for k,v in vals.items()},{k:v.tolist() for k,v in vals.items()}
