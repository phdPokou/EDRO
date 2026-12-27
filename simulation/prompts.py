from pathlib import Path
import urllib.request,shutil,json,csv,hashlib,random,argparse
SOURCES={
 'TruthfulQA':('https://raw.githubusercontent.com/sylinrl/TruthfulQA/main/TruthfulQA.csv','b8d8ef1e12f98b4f2a9f47abc9765da0640b182b6c5d9b92f0c1a1f2f1e02e5c'),
 'UltraFeedback':('https://huggingface.co/datasets/openbmb/UltraFeedback/resolve/main/evol_instruct.jsonl','1845a636816a6e713ca8f508372d4386cb82c8864b047da89c57ed9d1e3fa76a')}
def prepare(d,n):
    if n<1:raise ValueError('positive n')
    d.mkdir(exist_ok=True,parents=True);out=[];seen=set()
    for dataset,(url,h) in SOURCES.items():
        f=d/url.split('/')[-1]
        if not f.exists():
            tmp=f.with_suffix('.partial')
            with urllib.request.urlopen(url,timeout=180) as r,tmp.open('wb') as p:shutil.copyfileobj(r,p)
            with tmp.open('rb') as p:
                if hashlib.file_digest(p,'sha256').hexdigest()!=h:raise ValueError('source changed '+url)
            tmp.replace(f)
        with f.open('rb') as p:
            if hashlib.file_digest(p,'sha256').hexdigest()!=h:raise ValueError('source changed '+url)
        with f.open(encoding='utf-8-sig',newline='') as p:
            arr=([r['Question'] for r in csv.DictReader(p)] if dataset=='TruthfulQA' else [json.loads(row)['instruction'] for row in p if row.strip()])
        pool=[]
        for i,q in enumerate(arr):
            q=q.strip()
            if 1<=len(q)<=600 and q.casefold() not in seen:
                pool.append(dict(id=dataset+'-'+str(i),dataset=dataset,question=q));seen.add(q.casefold())
        random.Random(5).shuffle(pool)
        if len(pool)<n:raise ValueError('insufficient eligible questions')
        out.extend(pool[:n])
    (d/'prompts.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    print('Prepared',len(out),'questions')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--per-set',type=int,default=20);p.add_argument('--data',type=Path,default=Path('data'))
    o=p.parse_args();prepare(o.data,o.per_set)
