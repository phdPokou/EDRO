import pandas as pd,json
def write_recorded(root,out,cfg):
    def csv(name):return pd.read_csv(root/(name+'.csv'))
    def write(name,s):(out/(name+'.tex')).write_text(s,encoding='utf8')
    def plot(num,xl,yl,opts,series):
        s=r"""\begin{tikzpicture}
\begin{axis}[width=.95\linewidth,height=5.1cm,grid=major,grid style={black!10},tick label style={font=\scriptsize},label style={font=\footnotesize},legend style={font=\scriptsize,at={(.5,1.03)},anchor=south,draw=none,legend columns=3},xlabel={"""+xl+'},ylabel={'+yl+'},'+opts+']\n'
        for style,(lab,t,x,y) in zip(['sea,mark=*','clay,dashed,mark=square*','iris,densely dotted,mark=triangle*'],series):
            s+=r'\addplot[thick,mark size=1.6pt,'+style+'] coordinates {'+' '.join('(%.10g,%.10g)'%(a,b) for a,b in zip(t[x],t[y]))+r'};\addlegendentry{'+lab+'}\n'
        write('fig'+str(num),s+r'\end{axis}\end{tikzpicture}')
    def table(num,rows):
        write('tab'+str(num),'\n'.join('&'.join(map(str,row))+r'\\' for row in rows))
    d=csv('contact_orders')
    plot(2,'Deficit $h$',r'Gap $\Delta(h)$ (nats)','xmode=log,ymode=log',[(k.title(),d[d.regime==k],'h','gap') for k in ('linear','quadratic','quartic')])
    d=csv('regret')
    plot(3,r'Budget $\varepsilon$','Mean regret (nats)','xmin=0,xmax=.51',[(k,d[d.method==k],'e','mean') for k in ('Static','Lookahead','E-DRO')])
    t=csv('timing')
    plot(4,'Strata $N$','Median time (ms)','ymode=log,xtick={8,16,32,64}',[(lab,t[t.backend==k],'n',y) for lab,k,y in [('CPU dual','cpu','Dual'),('CPU SQP','cpu','SLSQP'),('GPU dual','cuda','Dual')]])
    table(3,[[f'{v.e:.2f}',f'{v.mean:.4f}',f'{v.max:.4f}',v.covered,v.settled,v.refinements] for v in csv('screen').merge(csv('regret').query("method=='E-DRO'")).itertuples()])
    w=json.loads((root/'windows.json').read_text())
    if (w['torch'],w['batch'],w['eta'],w['epsilon'])!=('2.14.1+cu126',64,3,.08):raise ValueError('settings')
    if (cfg['python'],cfg['scipy'],cfg['numpy'],cfg['layers'])!=('3.14.6','1.17.0','2.3.5',0):raise ValueError('native settings')
    write('tab2',r"""Simulation&Python 3.12.10, Torch 2.14.1+cu126\\
Device&AMD64, RTX 3060 Laptop, CUDA 12.6\\
Batch&64 menus, float64, eight actions\\
Answer generation&llama.cpp b12474, GGUF Q4 K M, CPU\\
Fresh scoring&Python 3.14.6, SciPy 1.17.0, NumPy 2.3.5\\""")
