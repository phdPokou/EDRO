"""Deterministic vector stress test: free optimization in all three label coordinates."""
import sys
from pathlib import Path
import numpy as np,pandas as pd
from scipy.special import expit
from scipy.optimize import brentq,minimize
def experiment(out):
    rows=[]
    pi=np.array([.4,.4,.2]);p=np.array([0.,0.,.5]);m=np.array([0.,0.,1.])
    for k in np.linspace(.65,.98,34):
        X=np.array([[k**.5,(1-k)**.5],[k**.5,-(1-k)**.5],[0.,0.]])
        def objective(q):
            g=X.T@(pi*(expit(m)-q))
            z=m-3*X@g
            return -pi@(np.logaddexp(0.,z)-q*z),pi*(z-3*X@(X.T@(pi*(expit(z)-q))))
        # This reduced box discards only movements of q3 above its center,
        # which strictly increase the objective and consume budget.
        w=1/(6*np.sqrt(k))
        h0=brentq(lambda h:6*k*h-2.4*k*(expit(3*k*h)-.5)-1,0,.4)
        coefficient=3*k-.9*k*k
        for label,h in [('inside',.99*w),('before',.99*h0),('after',1.01*h0),('limit',.001)]:
            if h>=.4: raise ArithmeticError('outside range')
            eps=.5-h
            cost=np.array([.4,.4,-.2])
            res=minimize(objective,p.copy(),method='SLSQP',jac=True,bounds=[(0,1),(0,1),(0,.5)],
                         constraints={'type':'ineq','fun':lambda q:eps-.1-cost@q,'jac':lambda q:-cost},
                         options={'ftol':1e-13,'maxiter':500})
            q=res.x
            if (not res.success or pi@abs(q-p)>eps+1e-9 or (q[2]>1e-7)!=(label=='after')):
                raise ArithmeticError((label,k,q,res.message))
            gap=res.fun-objective(np.array([.5,.5,0.]))[0]
            rows.append([k,label,h,w,h0,*q,gap,coefficient,gap/h**2])
    d=pd.DataFrame(rows,columns='k test deficit guaranteed crossing q1 q2 q3 gap prediction ratio'.split())
    d.to_csv(out/'vector_window.csv',index=False)
    t=d[d.test=='limit']
    print('vector',len(d),'crossing/window',min(d.crossing/d.guaranteed),max(d.crossing/d.guaranteed),'max error',max(abs(t.ratio-t.prediction)))
if __name__=='__main__':experiment(Path(sys.argv[1]))
