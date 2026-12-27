"""Scalar logistic step eta=3, four equal strata. All tolerances in float64."""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

def solve(m,b,p,e=.08,*,optimizer=minimize):
    m,b,p=map(lambda x:np.asarray(x,dtype=float),(m,b,p))
    if not (all(x.shape==(4,) and np.isfinite(x).all() for x in (m,b,p)) and
            np.max(abs(b))<=1 and p.min()>=0 and p.max()<=1 and 0<=e<=1):
        raise ValueError("outside four-row domain")
    cap=np.r_[1-p,p]
    def grad(q):return b@(expit(m)-q)/4
    def loss(q):
        z=m-3*b*grad(q)
        return np.mean(np.logaddexp(0.,z)-q*z)
    def prices(g):
        z=m-3*b*g
        return (-z+3*b*(g+b@(expit(z)-expit(m))/4))/4
    def jac(q):
        z=m-3*b*grad(q)
        return (-z+3*b*(b@(expit(z)-q)/4))/4
    def fun(t):
        q=p+t[:4]-t[4:]
        d=jac(q)
        return -loss(q),np.r_[-d,d]
    def support(w):
        s=np.argsort(-abs(w),kind='stable')
        c=np.where(w[s]>0,1-p[s],p[s])
        q=p.copy()
        q[s]+=np.sign(w[s])*np.clip(4*e-(np.cumsum(c)-c),0,c)
        return q
    def certificate(q):
        if not np.isfinite(q).all():return np.inf,np.inf
        violation=max(0.,-q.min(),q.max()-1,np.mean(abs(q-p))-e)
        w=jac(q)
        # Separate upper bound without sorting or using the archived score.
        lam=np.r_[0.,abs(w)][:,None]
        upper=4*e*lam[:,0]+(np.maximum(abs(w)-lam,0)*np.where(w>0,1-p,p)).sum(axis=1)
        return violation,float(upper.min()+w@(p-q))
    status=-1;note='';v0=gap0=None;cost=None
    try:
        sol=optimizer(fun,np.zeros(8),method='SLSQP',jac=True,bounds=list(zip(np.zeros(8),cap)),
          constraints={'type':'ineq','fun':lambda t:4*e-t.sum(),'jac':lambda t:-np.ones(8)},options={'ftol':1e-12,'maxiter':500})
        t=sol.x;status=int(sol.status);note=str(sol.message)
        cost=float(t.sum());q=p+t[:4]-t[4:]
        v0,gap0=certificate(q)
        if (sol.success and np.isfinite(t).all() and min(t)>=-1e-10 and max(t-cap)<=1e-10
            and cost<=4*e+1e-10 and v0<=1e-11 and abs(gap0)<=1e-10):
            return loss(q),['SLSQP',status,note,cost,v0,gap0,v0,gap0,*q]
    except (ValueError,RuntimeError,ArithmeticError,np.linalg.LinAlgError) as err:
        note=repr(err)
    # Maximize the tangent at g. Keep both support witnesses at any jump.
    lo=max(-1.,grad(p)-e);hi=min(1.,grad(p)+e)
    a=support(prices(lo));c=support(prices(hi))
    for _ in range(56):
        mid=(lo+hi)/2
        if mid==lo or mid==hi:break
        q=support(prices(mid))
        if grad(q)>mid:lo,a=mid,q
        else:hi,c=mid,q
    u=grad(a)-lo;v=hi-grad(c)
    if min(u,v)<-1e-12:raise ArithmeticError('lost residual bracket')
    u=max(u,0.);v=max(v,0.)
    q=(v*a+u*c)/(u+v) if u+v else a
    violation,gap=certificate(q)
    if not (violation<=1e-11 and abs(gap)<=1e-10 and np.isfinite(loss(q))):
        raise ArithmeticError(f'uncertified response {violation=} {gap=} {status=} {note=}')
    return loss(q),['dual',status,note,cost,v0,gap0,violation,gap,*q]
