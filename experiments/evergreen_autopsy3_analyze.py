
import json, pandas as pd, numpy as np
df=pd.DataFrame(json.load(open('results/evergreen_autopsy3.json'))); df['pre_thr']=df.pre/df.thr
pd.set_option('display.width',220)
# sanity: pre = c_pos+c_neg+c_res+b + e.(x - b_dec projected?) -- print mean components
for m in ['BatchTopK','CoDI']:
    d=df[df.m==m]
    print('=====',m)
    print(d.groupby('kind')[['pre','thr','c_abs','c_topcomp','c_neg','c_pos','c_res','b','c_negmin','n_act','g_abs','ab_f']].mean().round(3).to_string())
    # same, silent vs firing (any kind), absorber-excluded
    print(d.groupby('silent')[['pre','c_abs','c_topcomp','c_neg','c_pos','c_res','b']].mean().round(3).to_string())
    f=d[d.kind=='full']; n=d[d.kind=='none']
    print('full: share of (neg) suppression from absorber: ', (f.c_abs.clip(upper=0).sum()/f.c_neg.sum()).round(3), ' frac prompts with c_abs<0:', (f.c_abs<0).mean().round(3))
    print('full gap to threshold:', (f.thr-f.pre).mean().round(3), ' c_abs mean', f.c_abs.mean().round(3), ' c_res mean', f.c_res.mean().round(3), ' c_neg mean', f.c_neg.mean().round(3))
