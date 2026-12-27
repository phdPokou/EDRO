"""Independent, nonuniform example for the scalar terminal branch. No Torch solver."""
import numpy as np
from scipy.special import expit
from scipy.optimize import brentq,minimize
def check_branch():
    pi=np.array([.08,.67,.25]);x=np.array([1.,-.5,0.])
    m=np.array([.6,-.3,1.]);p=expit(m);eta=3.
    def g(q):return np.dot(pi*x,p-q)
    def risk(q):
        z=m-eta*x*g(q)
        return np.dot(pi,np.logaddexp(0.,z)-q*z)
    def slope(z):
        return -2*eta*z+eta*np.dot(pi*x,p-expit(m-eta*x*z))
    # First two weights vanish at slope -0.6. Third weight equals -1.
    zstar=brentq(lambda z:slope(z)+.6,0.,1.)
    first=pi[0]*p[0];second=(zstar-first)/.5
    if not 0<second<pi[1]*(1-p[1]):raise ValueError('target')
    star=pi[2]*p[2]+first+second
    qstar=np.array([0.,p[1]+second/pi[1],0.])
    if abs(g(qstar)-zstar)>1e-10:raise ValueError('moment')
    def law(y):return p+y[:3]-y[3:]
    rows=[]
    for h in (.04,.02,.01,.005,.0025):
        proposed=qstar.copy();proposed[1]-=h/pi[1]
        e=star-h
        res=minimize(lambda y:-risk(law(y)),np.zeros(6),method='SLSQP',
            constraints={'type':'ineq','fun':lambda y:e-pi@(y[:3]+y[3:])},
            bounds=list(zip(np.zeros(6),np.r_[1-p,p])),options={'ftol':1e-13,'maxiter':800})
        if not res.success or abs(res.fun+risk(proposed))>1e-8 or np.dot(pi,abs(law(res.x)-p))>e+1e-9:
            raise ValueError('weighted SLSQP')
        rows.append((h,(risk(qstar)-risk(proposed))/h**2,abs(res.fun+risk(proposed))))
    s=expit(m-eta*x*zstar)
    coeff=.5*.5**2*(2*eta-eta**2*np.dot(pi*x*x,s*(1-s)))
    return dict(radius=star,coefficient=coeff,columns=['h','gap_over_h2','abs_error'],rows=rows)
if __name__=='__main__':
    import json
    print(json.dumps(check_branch(),indent=2))
