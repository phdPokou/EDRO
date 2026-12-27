from core import *
import argparse,scipy,pandas as pd
def simulate(root,dev,batch,quick):
    log=logbook(root);rows=[];bench=[];groups=[]
    B=4 if quick else 64
    for seed in range(1,2 if quick else 6):
        rng=np.random.default_rng(seed);size=(B,8,12)
        m=rng.normal(size=size).clip(-3,3);a=rng.choice([-1.,1.],size)
        truth=expit(m+a*rng.normal(size=(B,8,1)))
        u=rng.random(size)
        np.savez(root/f'inputs{seed}.npz',m=m,a=a,truth=truth,u=u)
        for rho in NOISE:
            obs=np.where(u<rho,1-truth,truth)
            for i in range(0,B,batch):
                x,b,p=[tensor(t[i:i+batch],dev) for t in (m,a,obs)]
                for e in GRID if rho==.2 else [EPS]:
                    vals,q,qf,qs=scores(x,b,p,e)
                    choice,mask,gap=adaptive(x,b,p,e)
                    v=vals['E-DRO']
                    check(float((v.gather(1,choice[:,None]).flatten()-v.amin(-1)).max())<1e-8,'screen error')
                    if e==EPS:
                        vals['SSAPO']=tensor([[slsqp(xx,bb,pp,e,kind='ssapo')[0] for xx,bb,pp in zip(*z)]
                            for z in zip(m[i:i+batch],a[i:i+batch],obs[i:i+batch])],dev)
                    # freeze actions before clean scoring
                    picks={k:t.argmin(-1) for k,t in vals.items()}
                    clean=tensor(truth[i:i+batch],dev);r=risk(x,b,clean)
                    g=grad(x,b,p)
                    h=(g.abs()+e).clamp_max(1)
                    approx=T.maximum(ETA**2*h*h/8,T.full_like(g,ETA*e*e))
                    check(bool(((v-vals['Lookahead']).abs()<=approx+1e-9).all()),'lookahead')
                    idx=T.arange(len(x),device=dev)
                    def get(k):return r[idx,picks[k]]
                    ref=get('Myopic');best=r.amin(-1)
                    # telescoping decomposition via exact decision and fast decision
                    common=dict(dual=get('E-DRO')-best,fast_delta=get('Lookahead')-get('E-DRO'),
                                omit=get('Static')-get('Lookahead'),refined=mask.sum(-1),gap=gap,
                                shift=mean((p-clean).abs()).amax(-1),bias=ETA*h.square().amax(-1),err=approx.amax(-1),
                                agreement=(grad(x,b,qf).sign()==grad(x,b,clean).sign()).double().mean(-1),
                                dual_sign=(grad(x,b,q).sign()==grad(x,b,clean).sign()).double().mean(-1))
                    data={k:t.tolist() for k,t in common.items()}
                    for k,j in picks.items():
                        for z,(act,cost,reg,diff) in enumerate(zip(j.tolist(),get(k).tolist(),(get(k)-best).tolist(),(ref-get(k)).tolist())):
                            rows.append(dict(seed=seed,menu=i+z,rho=rho,e=e,method=k,action=act,robust_gap=float(v[z,act]-v[z].min()),cost=cost,regret=reg,
                                win=1 if diff>1e-12 else 0 if diff< -1e-12 else .5,**{k:t[z] for k,t in data.items()}))
            log('menu',seed,len(rows),rho)
        rng=np.random.default_rng([seed,71])
        m=rng.uniform(-3,3,200);a=rng.choice([-1.,1.],200);p=rng.random(200)
        np.savez(root/f'bench{seed}.npz',m=m,a=a,p=p)
        for n in [8,16,32,64]:
            X=[t[:n] for t in (m,a,p)]
            for backend in (['cpu','cuda'] if dev=='cuda' else ['cpu']):
                Y=[tensor(t,backend) for t in X]
                def sync():
                    if backend=='cuda':T.cuda.synchronize()
                methods={'Dual':lambda:exact(*Y)[0],'Screen':lambda:screen(*Y)[1]}
                if backend=='cpu':methods['SLSQP']=lambda:slsqp(*X)[0]
                for method,fn in methods.items():
                    value=float(fn())
                    if method=='Dual':ref=value
                    if method=='SLSQP':check(abs(value-ref)<2e-6,'objective mismatch')
                    for repeat in range(3):
                        sync();t=time.perf_counter();val=fn();sync();ms=(time.perf_counter()-t)*1e3
                        bench.append(dict(seed=seed,n=n,backend=backend,method=method,repeat=repeat,ms=ms,value=float(val)))
        for e in [.02,.08,.16]:
            M,A,P=[tensor(t) for t in (m,a,p)]
            full=float(static(M,support(P,-M,e)))
            for G in [10,25,50,100]:
                approx,it=slsqp(m,a,p,e,kind='ssapo',G=G)
                block=np.mean([float(static(xx,support(pp,-xx,e))) for xx,pp in zip(M.split(G),P.split(G))])
                groups.append(dict(seed=seed,e=e,G=G,full=full,block=block,approx=approx,iterations=it,
                    grouping=full-block,tangent=block-approx))
        log('benchmark',seed,len(bench),len(groups))
    for f,data in [('menus',rows),('timing',bench),('groups',groups)]:pd.DataFrame(data).to_csv(root/(f+'.csv'),index=False)
    save(root/'manifest.json',dict(device=dev,gpu=T.cuda.get_device_name() if dev=='cuda' else 'UNMEASURED',
        peak_bytes=T.cuda.max_memory_allocated() if dev=='cuda' else 'UNMEASURED',torch=str(T.__version__),cuda=T.version.cuda,
        python=sys.version,os=platform.platform(),cpu=platform.processor() or platform.machine(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__,
        batch=batch,quick=quick,eta=ETA,epsilon=EPS,code={f.name:sha(f) for f in Path(__file__).parent.glob('*.py')},
        data={f.name:sha(f) for f in root.iterdir() if f.suffix in ('.csv','.npz')}))
    log('simulation',status='COMPLETE')
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--out',required=True,type=Path);ap.add_argument('--quick',action='store_true')
    ap.add_argument('--batch',type=int,default=64);ap.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    o=ap.parse_args();check(o.batch>0,'batch');o.out.mkdir(parents=True,exist_ok=True)
    simulate(o.out,device(o.device),o.batch,o.quick)
