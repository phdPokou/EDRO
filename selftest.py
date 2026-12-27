"""Offline-only. No model output enters a research result."""
import tempfile,unittest,contextlib,io
from pathlib import Path
from unittest.mock import patch
import control as c
from llama import cached,InvalidSample
import numpy as np
import pandas as pd
class Tests(unittest.TestCase):
 def setUp(self):
    redirected=contextlib.redirect_stdout(io.StringIO())
    redirected.__enter__()
    self.addCleanup(redirected.__exit__,None,None,None)
    self.tmp=tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp.cleanup)
    self.root=Path(self.tmp.name)
    (self.root/'cache').mkdir()
 def test_cache(self):
    data=dict(model='Phi-4-mini',temperature=.8,seed=1,max_tokens=384,messages=[{'role':'user','content':'question'}])
    calls=[]
    def failed(d):
        calls.append(d)
        return {'choices':[{'finish_reason':'length','message':{'content':'invalid'}}]}
    for _ in range(2):
        with self.assertRaises(InvalidSample):cached(self.root,'gen',data,failed)
    self.assertEqual(len(calls),3)
 def test_mirror(self):
    r=self.root
    c.save(r/'generated.json',[dict(question='q',id='q1',dataset='s',leader='L',answers=['a','b','b','c','d'])])
    acts={'E-DRO':1,'Myopic':0,'Static':2,'Lookahead':3,'Frozen':4}
    c.save(r/'decisions.json',[dict(index=0,rho=x,actions=acts) for x in c.NOISE])
    c.save(r/'lock.json',{f.name:c.sha(f) for f in r.glob('*.json')})
    calls=[]
    def ask(msg,kind):
        import json
        d=json.loads(msg.split('\n',1)[1]);calls.append(d)
        s={d['A'],d['B']}
        if 'd' in s:raise InvalidSample()
        if 'c' in s:return 'A'
        return 'A' if d['A']=='b' else 'B'
    report=c.judge(r,ask)
    self.assertEqual(len(calls),6)
    self.assertEqual(report['missing'],5)
    df=pd.read_csv(r/'mirror.csv')
    self.assertTrue(df[df.control=='Myopic'].credit.eq(1).all())
    self.assertTrue(df[df.control=='Lookahead'].tag.eq('POSITION').all())
    self.assertTrue(df[df.control=='Static'].tag.eq('IDENTICAL').all())
    c.save(r/'generated.json',[])
    with self.assertRaises(ValueError):c.judge(r,ask)
 def test_sequence(self):
    order=[]
    @contextlib.contextmanager
    def session(exe,paths,name,root,layers):
        order.append(name)
        def ask(text,seed=1,kind='gen'):
            if kind=='proxy':return '1,2,3,4'
            return str(seed)
        yield ask
    with patch.object(c,'session',session),contextlib.redirect_stdout(io.StringIO()):
        rows=c.generate(self.root,[dict(id='q1',dataset='s',question='q')],None,None,0)
        frozen=c.freeze(self.root,rows,'cpu')
    self.assertEqual(order,c.MODEL_ORDER[:3])
    self.assertEqual(len(frozen),10)
    self.assertTrue(all(x['actions']['E-DRO']==0 for x in frozen if x['rho']==0))
 def test_full_resume(self):
    import json,zipfile
    r=self.root/'campaign';r.mkdir()
    questions=[dict(id=str(j),dataset='test',question='q'+str(j)) for j in range(40)]
    exe=self.root/'dummy';exe.write_bytes(b'test')
    order=[]
    @contextlib.contextmanager
    def server(exe,paths,name,root,layers):
        order.append(name)
        if name==c.MODEL_ORDER[-1]:
            c.lockcheck(root)
            if order.count(name)==1:raise ConnectionError('injected interruption')
        def ask(text,seed=1,kind='gen'):
            if kind=='proxy':return '1,2,3,4'
            if kind=='judge':return 'T'
            if not text.endswith('q0'):raise InvalidSample('fixture')
            return str(seed)
        yield ask
    with patch.object(c,'load_v5',return_value={'prompts':questions}),patch.object(c,'verify',return_value=(exe,{})),patch.object(c,'session',server),contextlib.redirect_stdout(io.StringIO()):
        with self.assertRaises(ConnectionError):c.live(r,'fresh',None,'cpu',0)
        digest=c.sha(r/'lock.json')
        c.live(r,'fresh',None,'cpu',0)
        self.assertEqual(digest,c.sha(r/'lock.json'))
        self.assertEqual(order,c.MODEL_ORDER+[c.MODEL_ORDER[-1]])
    with zipfile.ZipFile(r.with_suffix('.zip')) as z:
        self.assertIsNone(z.testzip())
        self.assertNotIn('generated.json',z.namelist())
        self.assertIn('scored.json',z.namelist())
        self.assertIn('fresh_sensitivity.csv',z.namelist())
        meta=json.loads(z.read('receipt.json'))['metadata']
        self.assertEqual((meta['status'],meta['eligible']),('COMPLETE_WITH_MISSING',2))
if __name__=='__main__':unittest.main()
