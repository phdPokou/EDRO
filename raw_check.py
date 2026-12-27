"""Optional, no inference. Bind raw files to the two exact published run locks."""
import argparse,zipfile,json,hashlib,io
from pathlib import Path
import control as c
import numpy as np,pandas as pd
import audit
from llama import sha,read,require
def verify(mode,path,out=None):
    source=Path(__file__).parent/'recorded'/('RUN_'+mode+'_main.zip')
    require(sha(source)==audit.SOURCE[mode],'archive')
    with zipfile.ZipFile(source) as z:
        lock=json.loads(z.read('lock.json'));dec=json.loads(z.read('decisions.json'))
        votes=pd.read_csv(io.BytesIO(z.read('mirror.csv')))
    if mode=='mirror':
        actual=c.load_v5(path)
        for key in ['generated','prompts','scored']:
            b=json.dumps(actual[key],ensure_ascii=False,indent=2).replace('\n','\r\n').encode()
            require(hashlib.sha256(b).hexdigest()==lock[key+'.json'],'original '+key)
    else:
        for name,h in lock.items():require(sha(path/name)==h,'raw file '+name)
        actual={k:read(path/(k+'.json')) for k in ('generated','prompts','scored')}
    gen=actual['generated'];scored=actual['scored']
    require(len(gen)==len(scored)==80 and len(actual['prompts'])==40,'raw lengths')
    require({k for k,s in enumerate(scored) if s is not None}==set(votes.menu),'scores')
    for i,r in enumerate(gen):
        require(r['leader']==c.MODEL_ORDER[i//40] and r['id']==actual['prompts'][i%40]['id'],'menu')
    for r in votes.itertuples():
        a=gen[r.menu]['answers']
        require((a[r.ed].strip()==a[r.other].strip())==(r.tag=='IDENTICAL'),'text mismatch')
    worst=0.;switch=0;rows=[]
    for row in dec:
        i=row['index'];t=scored[i]
        m=(np.asarray(t['initial'])-4.5)/2.25
        y=np.asarray(t['review'])/9
        u=np.random.default_rng([1,i]).random(y.shape)
        acts,values,_=c.selectors(m,np.where(u<row['rho'],1-y,y))
        for method,s in values.items():
            error=max(abs(np.asarray(s)-row['scores'][method]))
            require(error<1e-8,'value discrepancy '+method)
            worst=max(worst,error)
            old=row['actions'][method];new=acts[method]
            delta=row['scores'][method][new]-row['scores'][method][old]
            require(delta<=2e-8,'unexplained switch')
            switch+=int(new!=old)
            rows.append([i,row['rho'],method,old,new,error,delta])
    if out is not None:
        pd.DataFrame(rows,columns='menu rho method original recomputed error archived_regret'.split()).to_csv(out,index=False,mode='x')
    print('RAW_SCORE_PASS',mode,'menus',len(set(votes.menu)),'verified comparisons',len(votes),
          'max abs error',worst,'different floating-point choices',switch,'of',len(dec)*5)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['mirror','fresh']);p.add_argument('source',type=Path)
    p.add_argument('--csv',type=Path);opt=p.parse_args();verify(opt.mode,opt.source,opt.csv)
