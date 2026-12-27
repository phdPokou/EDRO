"""Vector extension. Return certified bounds even at the iteration limit."""
from core import *
def vector_bounds(m,X,p,e=EPS,eta=ETA,tol=1e-6,limit=500):
    check(m.ndim==1 and p.shape==m.shape and X.ndim==2 and len(m)==len(X)>0 and X.shape[1]>0,'shape')
    check(bool((X.norm(dim=1)<=1+1e-14).all()) and tol>=0 and limit>=1,'row norm or settings')
    validate(m,T.zeros_like(m),p,e,eta)
    q=p.clone();upper=float('inf');lower=-float('inf')
    for k in range(limit):
        g=X.T@(m.sigmoid()-q)/len(m)
        z=m-eta*(X@g)
        s=-2*eta*g+eta*(X.T@(m.sigmoid()-z.sigmoid()))/len(m)
        w=-m-X@s;r=support(p,w,e)
        f=float(static(z,q))
        if f>lower:lower=f;best=q.clone()
        upper=min(upper,f+float(mean(w*(r-q))))
        if upper-lower<=tol:break
        q=q+(2/(k+2))*(r-q)
    check(upper>=lower-1e-10,'bounds')
    return dict(lower=lower,upper=upper,q=best,iterations=k+1,converged=upper-lower<=tol)
