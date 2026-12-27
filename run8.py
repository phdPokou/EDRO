"""EDRO V8. The paper replay is immutable. New inference is a separate experiment."""
import os
for name in ['OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS']:os.environ[name]='1'
from pathlib import Path
import sys,subprocess,zipfile,datetime as dt,json,shutil,platform,argparse,collections,re
import numpy as np,pandas as pd,scipy
import audit,control as c,face_test,visuals,plots,diagnostics
from llama import require,sha,read,save
HERE=Path(__file__).resolve().parent
def paper(root):
    src=HERE/'recorded'
    hashes=read(src/'sources.json')
    data=root/'sources';data.mkdir()
    for name,h in hashes.items():
        require(sha(src/name)==h,'changed input '+name)
        if not name.endswith('.zip'):shutil.copyfile(src/name,data/name)
    c.emit(root,'inputs',metric=len(hashes))
    audit.run(src,root)
    summaries={}
    for mode in ('mirror','fresh'):
        with zipfile.ZipFile(src/('RUN_'+mode+'_main.zip')) as z:
            dec=json.loads(z.read('decisions.json'));cfg=json.loads(z.read('config.json'))
            miss=json.loads(z.read('excluded.json'))
        save(data/(mode+'_config.json'),cfg)
        raw=pd.read_csv(root/('rows_'+mode+'.csv'))
        scores=diagnostics.compare(raw,dec,root,mode,80)
        mult=0
        for r in dec:
            q=np.array(r['scores']['E-DRO'])
            mult+=int(sum(q<=min(q)+1e-9)>1)
        require(mult==113,'near-tie count')
        summaries[mode]={'multiple_minima':mult,'excluded':miss,'questions':int(raw.question.nunique())}
        require(raw.question.nunique()==40 and set(raw.groupby('leader').menu.nunique())=={39},'prompt coverage')
        if mode=='fresh':
            require(sorted(t['menu'] for t in miss if t['phase']=='generation')==[31,75] and len(miss)==2,'exclusions')
            trace=[t for r in dec for t in r['trace']]
            count=dict(collections.Counter(t[0] for t in trace))
            gap=max(abs(t[7]) for t in trace);viol=max(t[6] for t in trace)
            require(count=={'dual':477,'SLSQP':2643} and gap<=1e-10 and viol<=1e-11,'trace')
            summaries[mode].update(solvers=count,max_recorded_gap=gap,max_recorded_violation=viol)
            h=scores.query("control=='Myopic' and rho==.2 and tol==1e-9").iloc[0]
            require(h.strict==10 and h.strict_credit==5,'sensitivity')
            p=raw.query("control=='Myopic' and rho==.2 and tag!='IDENTICAL' and gap<=1e-9")
            require(len(p)==1 and p.menu.iloc[0]==55 and p.credit.iloc[0]==.75,'close pair')
            p.to_csv(root/'near_tie.csv',index=False)
        c.emit(root,mode,metric=summaries[mode])
    recheck=pd.read_csv(data/'mirror_recheck.csv')
    diff=recheck[recheck.original!=recheck.recomputed]
    require(len(recheck)==1950 and len(diff)==6 and set(diff.method)=={'E-DRO'} and
            recheck.error.max()<1e-13 and not (diff.rho==.2).any(),'archived cross-solver check')
    diff.to_csv(root/'mirror_switches.csv',index=False)
    summaries['mirror_recheck']=dict(changes=len(diff),max_error=recheck.error.max(),origin='recorded V5 recomputation on Linux, Python 3.12.16')
    face_test.experiment(root)
    v=pd.read_csv(root/'vector_window.csv')
    x=v[v.test=='limit']
    err=float(abs(x.ratio-x.prediction).max())
    require(len(v)==136 and v.k.nunique()==34 and err<3.2e-7,'vector test')
    u=pd.read_csv(data/'synthetic.csv')
    require(len(u)==2560 and u.quadratic.sum()==1502 and u.violation.max()<1e-8,'contacts')
    summaries['vector']=dict(n=len(v),ratio_min=min(v.crossing/v.guaranteed),ratio_max=max(v.crossing/v.guaranteed),max_error=err)
    save(root/'diagnostics.json',summaries)
    visuals.render(root);plots.write_recorded(data,root/'tex',cfg)
    tex=HERE/'EDRO_V8_ORL.tex'
    body=tex.read_text(encoding='utf8')
    parts=sorted((root/'tex').glob('*.tex'))
    require(len(parts)==8,'fragment count')
    for f in parts:
        require(f.read_text(encoding='utf8').strip() in body,'paper drift '+f.name)
    c.emit(root,'paper',metric=[p.name for p in parts],status='PAPER_PASS')
    archive_meta=dict(status='PAPER_PASS',inference_calls=0,sources=hashes,manuscript=sha(tex),
        versions=dict(python=platform.python_version(),scipy=scipy.__version__,numpy=np.__version__,pandas=pd.__version__),
        scripts={f.name:sha(f) for f in HERE.glob('*.py')})
    c.archive(root,[p for p in root.rglob('*') if p.is_file()],archive_meta)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',type=str.lower,choices=['paper','preflight','history','simulation','fresh','mirror','all'],nargs='?',default='paper')
    parser.add_argument('--run',default='main')
    parser.add_argument('--device',choices=['cpu','cuda','auto'],default='auto')
    parser.add_argument('--layers',type=int,default=0,choices=range(101),metavar='0..100')
    parser.add_argument('--v5',type=Path,default=Path.home()/'Downloads'/'EDRO_V5_20261224_164418.zip')
    parser.add_argument('--windows',type=Path,default=Path.home()/'Downloads'/'EDRO_V61_RESULTS_20261226_104026_670626.zip')
    parser.add_argument('--out',type=Path)
    opt=parser.parse_args()
    require(re.fullmatch('[A-Za-z0-9_-]+',opt.run),'run identifier')
    require(opt.mode!='all' or opt.out is None,'--out only for one mode')
    c.cmd(HERE/'selftest.py');c.cmd(HERE/'history/test_solver.py')
    for mode in (['paper','preflight','mirror','fresh'] if opt.mode=='all' else [opt.mode]):
        name='RUN_'+mode+'_'+opt.run
        if mode in ('history','simulation','paper'):name+='_'+dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        out=(opt.out or HERE/name).resolve()
        require(not out.suffix,'output must have no extension')
        if mode=='paper':
            require(not out.with_suffix('.zip').exists(),'existing result')
            out.mkdir(parents=True)
            print('Output',out,flush=True)
            paper(out)
        else:
            if opt.mode=='all' and mode in ('fresh','mirror') and out.with_suffix('.zip').exists():
                with zipfile.ZipFile(out.with_suffix('.zip')) as z:
                    r=json.loads(z.read('receipt.json'));cfg=json.loads(z.read('config.json'))
                    require(z.testzip() is None and r['metadata']['mode']==mode and cfg['layers']==opt.layers and
                        cfg['backend']==opt.device and cfg['code']=={p.name:sha(p) for p in HERE.glob('*.py')},'incompatible existing campaign')
                    for key,h in r['sha256'].items():require(audit.digest(z.read(key))==h,key)
                    print('Existing',mode,r['metadata']['status'],out.with_suffix('.zip'))
                continue
            c.cmd(HERE/'control.py',mode,'--v5',opt.v5,'--windows',opt.windows,'--out',out,
                  '--device',opt.device,'--layers',opt.layers)
if __name__=='__main__':main()
