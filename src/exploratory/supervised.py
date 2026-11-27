"""Exploratory: reference essays as labeled training data vs. as an unlabeled reference (R1).
Paper: Section 4.5, "Labeled target essays" (44.5/48.4/52.2% vs. 43-46%). Run from src/: python exploratory/supervised.py
Writes ../results/exploratory_labeled.json."""
import sys; sys.path.insert(0,'.')
import numpy as np
from main_study import load_all, arr, LANGS, Tally, draw_balanced
from common import Linear, norm, stats
o,n1,n2,n3=load_all()
rng=np.random.default_rng(11)
t=Tally(sorted(n1.prompt_id.unique())); D=50
for a in LANGS:
    da=o[o.lang==a]; Xa=arr(da); ya=da.model_key.to_numpy(); sa=stats(Xa); Za=norm(Xa,sa)
    clf=Linear(Za,ya)
    for b in LANGS:
        if b==a: continue
        dt=n1[n1.lang==b]; Xt,yt,pt=arr(dt),dt.model_key.to_numpy(),dt.prompt_id.to_numpy()
        ob=o[o.lang==b]
        for k in (5,10,20):
            for _ in range(D):
                r=draw_balanced(rng,ob,k); Xr,yr=arr(r),r.model_key.to_numpy(); sr=stats(Xr)
                w=1/D
                t.add(('ref',k),pt,clf.predict(norm(Xt,sr))==yt,w)                       # unlabeled normalization
                t.add(('target_only',k),pt,Linear(norm(Xr,sr),yr).predict(norm(Xt,sr))==yt,w)  # train only on k labeled target
                c2=Linear(np.vstack([Za,norm(Xr,sr)]),np.concatenate([ya,yr]))
                t.add(('src+tgt',k),pt,c2.predict(norm(Xt,sr))==yt,w)                    # source + k labeled target, ref-normalized
                c3=Linear(np.vstack([Za,norm(Xr,sa)]),np.concatenate([ya,yr]))
                t.add(('src+tgt_nonorm',k),pt,c3.predict(norm(Xt,sa))==yt,w)            # labels only, no target statistics
import json
out={f'{a}_{k}':round(100*t.acc((a,k)),1) for (a,k) in sorted(t.c,key=str)}
for k,v in out.items(): print(k,v)
json.dump(out,open('../results/exploratory_labeled.json','w'),indent=2)
