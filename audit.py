"""Read-only reconstruction of unordered pairs, orientation credit and decision gaps."""
from pathlib import Path
import math,io,json,hashlib,zipfile,sys,random
import pandas as pd,numpy as np
def check(ok,label):
    if not ok:raise ValueError(label)
def digest(b):return hashlib.sha256(b).hexdigest()
SOURCE={'fresh':'4712b8bc772a0e87ff0766f87a6baf205404e2ffac760abfd29e75f8f3582202','mirror':'8ef49a746d08abc9baa278fadb23ced67fdb07f081df2484cc3fefc76e899476'}
def verify(z,mode):
    j=lambda key:json.loads(z.read(key+'.json'))
    rec=j('receipt');lock=j('lock');meta=rec['metadata']
    check(z.testzip() is None and len(z.namelist())==len(set(z.namelist())),'zip')
    for f,h in rec['sha256'].items():check(digest(z.read(f))==h,f)
    for f,h in lock.items():
        if f in z.namelist():check(digest(z.read(f))==h,'lock '+f)
    check(meta['lock']==digest(z.read('lock.json')) and meta['mode']==mode,'lock')
    s=j('decisions');d=pd.read_csv(io.BytesIO(z.read('mirror.csv')))
    table=pd.read_csv(io.BytesIO(z.read('summary.csv')))
    check(len(s)==390 and len(d)==1560 and len(table)==20,'row count')
    check(not d.duplicated(['menu','rho','control']).any(),'duplicate')
    lookup={(r['index'],r['rho']):r for r in s}
    check(len(lookup)==390 and set(d.menu)==set(range(80))-{31,75},'coverage')
    for r in s:
        for k,idx in r['actions'].items():
            v=np.asarray(r['scores'][k])
            check(len(v)==8 and np.isfinite(v).all() and int(np.argmin(v))==idx,'argmin '+k)
    pairs={};rng=random.Random(3);gaps=[];swings=[];ids=[]
    for r in d.itertuples():
        t=lookup[r.menu,r.rho];a=t['actions']['E-DRO'];b=t['actions'][r.control]
        check((a,b)==(r.ed,r.other),'selection')
        v=t['scores']['E-DRO'];gaps.append(v[b]-v[a])
        pair=(r.menu,min(a,b),max(a,b))
        check(str(pair)==r.pair,'key')
        if r.tag=='IDENTICAL':
            check(pd.isna(r.first_A) and pd.isna(r.first) and pd.isna(r.reverse) and r.credit==.5,'same')
            swings.append(0);continue
        check(a!=b,'indices')
        if pair not in pairs:
            order=list(pair[1:]);rng.shuffle(order)
            pairs[pair]=(order,r.first,r.reverse)
        order,x,y=pairs[pair]
        check((r.first_A,r.first,r.reverse)==(order[0],x,y),'pair reuse')
        check(x in 'ABT' and y in 'ABT','votes')
        cr=lambda v,left:.5 if v=='T' else float((v=='A')==(left==a))
        f,g=cr(x,order[0]),cr(y,order[1])
        label='BOTH_TIE' if x==y=='T' else 'MIXED' if 'T' in (x,y) else 'POSITION' if x==y else 'STABLE'
        check(label==r.tag and (f+g)/2==r.credit,'score')
        swings.append(abs(f-g)/2)
    d['gap']=gaps;d['swing']=swings
    check(len(pairs)==meta['pairs']==58 and meta['missing']==0,'pair count')
    rows=[]
    for (rho,base),g in d.groupby(['rho','control']):
        t=table[(table.rho==rho)&(table.control==base)].iloc[0]
        check(len(g)==t.observed==t.eligible==78 and t.planned==80 and t.unknown==2,'n')
        cnt=[int((g.tag==c).sum()) for c in ['IDENTICAL','STABLE','POSITION','MIXED','BOTH_TIE']]
        check(cnt==[t.identical,t.stable,t.position,t.mixed,t.ties],'breakdown')
        c=g.credit.sum();w=g.swing.sum()
        check(np.allclose([c/78,c/80,(c+2)/80],[t['mean'],t.lower,t.upper],rtol=0,atol=1e-14),'bounds')
        h=g[g.tag!='IDENTICAL'];m=h[h.gap>1e-9]
        rows.append([mode,rho,base,*cnt,c,c/78,c/80,(c+2)/80,(c-w)/78,(c+w)/78,len(m),float((m.credit-.5).sum())])
    frame=pd.DataFrame(rows,columns='run rho control same stable position mixed TT credit mean lower upper order_lo order_hi strict strict_net'.split())
    u=d[d.tag!='IDENTICAL'].drop_duplicates('pair').copy()
    print(mode,len(d),len(u),u.tag.value_counts().to_dict(),u.question.nunique(),len(d[d.tag!='IDENTICAL']))
    print(frame[frame.control=='Myopic'].to_string(index=False))
    return frame,u,d
def run(src,out):
    out.mkdir(parents=True,exist_ok=True)
    by=[]
    for mode in SOURCE:
        f=src/('RUN_'+mode+'_main.zip');check(digest(f.read_bytes())==SOURCE[mode],'original '+mode)
        with zipfile.ZipFile(f) as z:
            a,b,c=verify(z,mode)
            by.append(a)
            for name,d in [('pairs',b),('rows',c)]:d.to_csv(out/(name+'_'+mode+'.csv'),index=False)
    pd.concat(by).to_csv(out/'scores.csv',index=False)
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
