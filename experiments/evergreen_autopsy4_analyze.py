
import json, pandas as pd, numpy as np
df=pd.DataFrame(json.load(open('results/evergreen_autopsy4.json')))
df['f_act']=df.pre>df.thr; df['f_tied']=df.tied>df.thr; df['f_probe']=df.probe>df.thr
for m in ['BatchTopK','CoDI']:
    d=df[df.m==m]; print('=====',m,' cos(e_main,w_main) mean %.3f'%d.ecos.mean(), ' a_t %.3f a_p %.3f'%(d.a_t.mean(),d.a_p.mean()))
    print(d.groupby('kind')[['f_act','f_tied','f_probe']].mean().round(3).to_string(), "\n n:", d.kind.value_counts().to_dict())
    # tied encoder fires on full prompts but actual doesn't: fraction
    f=d[d.kind=='full']; print(' FULL: tied fires', f.f_tied.mean().round(3), ' probe-only fires', f.f_probe.mean().round(3), ' actual', f.f_act.mean().round(3))
    # correlation tied pre vs actual pre over all prompts
    print(' corr(pre_tied,pre_actual)=%.3f  corr(pre_probe,pre_actual)=%.3f'%(np.corrcoef(d.tied,d.pre)[0,1],np.corrcoef(d.probe,d.pre)[0,1]))
    # AUC separating full vs none
    from sklearn.metrics import roc_auc_score
    s=d[d.kind.isin(['full','none'])]; y=(s.kind=='full')
    print(' AUC full-vs-none (lower is more full): actual pre %.3f tied %.3f probe-only %.3f'%(roc_auc_score(y,-s.pre),roc_auc_score(y,-s.tied),roc_auc_score(y,-s.probe)))
    # per-seed full counts
    print(' per-seed full-rate actual:', d.groupby('sd').apply(lambda g:(g.kind=='full').mean()).round(4).tolist())
