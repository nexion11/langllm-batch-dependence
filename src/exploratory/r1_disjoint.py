"""Exploratory check: outside-model (N2) reference with prompt-disjoint halves (R1).
Paper: Section 4.1, recovery 47% (vs. 48% with shared prompts). Run from src/: python exploratory/r1_disjoint.py
Writes ../results/exploratory_r1_disjoint.json."""
import sys; sys.path.insert(0,'.')
import numpy as np
from main_study import load_all, arr, LANGS, Tally
from common import Linear, norm, stats
o,n1,n2,n3=load_all()
prompts=sorted(n1.prompt_id.unique()); assert set(prompts)==set(n2.prompt_id.unique())
rng=np.random.default_rng(7)
res={'matched':[], 'disjoint':[], 'none':[], 'batch':[]}
# matched: all N2 (incl. test prompts); disjoint: N2 from the other half of prompts; 50 random halvings
t=Tally(prompts); 
for s in range(50):
    p=rng.permutation(prompts); halves=[set(p[:6]),set(p[6:])]
    for a in LANGS:
        da=o[o.lang==a]; Xa=arr(da); st=stats(Xa); clf=Linear(norm(Xa,st),da.model_key.to_numpy())
        for b in LANGS:
            if b==a: continue
            dt=n1[n1.lang==b]; Xt,yt,pt=arr(dt),dt.model_key.to_numpy(),dt.prompt_id.to_numpy()
            nb=n2[n2.lang==b]
            hit=lambda S: clf.predict(norm(Xt,S))==yt
            w=1/50
            t.add('none',pt,hit(st),w); t.add('batch',pt,hit(stats(Xt)),w)
            t.add('matched',pt,hit(stats(arr(nb))),w)
            for h in halves:
                m=dt.prompt_id.isin(h).to_numpy()
                ref=nb[~nb.prompt_id.isin(h)]
                pr=clf.predict(norm(Xt[m],stats(arr(ref))))==yt[m]
                t.add('disjoint',pt[m],pr,w)
A={k:t.acc(k) for k in ['none','batch','matched','disjoint']}
rec=lambda k:(A[k]-A['none'])/(A['batch']-A['none'])
import json
out={**{k:round(v,4) for k,v in A.items()},'recovery_matched':round(rec('matched'),3),'recovery_disjoint':round(rec('disjoint'),3)}
print(out)
json.dump(out,open('../results/exploratory_r1_disjoint.json','w'),indent=2)
