
import json, numpy as np
from collections import Counter
R=json.load(open('results/evergreen_autopsy2.json'))
import pandas as pd
df=pd.DataFrame(R); df['pre_thr']=df.pre/df.thr; df['full']=df.kind=='full'
pd.set_option('display.width',200)
for m in ['BatchTopK','CoDI']:
    d=df[df.m==m]
    print("=====",m, "prompts",len(d), "silent",d.silent.sum(), "full",d.full.sum())
    # multi-main
    print("n_main>1 prompts:", (d.nmain>1).mean().round(4), " full rate | nmain>1:", d[d.nmain>1].full.mean().round(4), " | nmain==1:", d[d.nmain==1].full.mean().round(4))
    # silence vs appc deciles
    d=d.copy(); d['bin']=pd.qcut(d.appc,10,labels=False,duplicates='drop')
    g=d.groupby('bin').agg(appc=('appc','mean'),n=('silent','size'),silent=('silent','mean'),full=('full','mean'),pre_thr=('pre_thr','median'))
    g['full|silent']=d[d.silent].groupby('bin').full.mean()
    print(g.round(3).to_string())
    # AUC of appc for silence
    from sklearn.metrics import roc_auc_score
    print("AUC(-appc -> silent) =", round(roc_auc_score(d.silent, -d.appc),3), " AUC(-pre_par -> silent)=", round(roc_auc_score(d.silent,-d.par),3), " AUC(-perp ->silent)=", round(roc_auc_score(d.silent,-d.perp),3))
    # app-matched comparison full vs non-silent, within bins 1..5 (low app)
    low=d[d.appc<d.appc.quantile(0.5)]
    print(" low-appc half: silent rate", low.silent.mean().round(3))
    for k,gg in d.groupby('kind'):
        print(f"  {k:8s} n={len(gg):6d} appc={gg.appc.mean():.3f} par={gg.par.mean():.3f} perp={gg.perp.mean():.3f} pre/thr={gg.pre_thr.mean():.3f} ep={gg.ep.mean():.3f} |e|={gg.enorm.mean():.3f} errp={gg.errp.mean():.3f} xerr={gg.xerr.mean():.3f} xhatc={gg.xhatc.mean():.3f} bdp={gg.bdp.mean():.3f}")
    # matched: compare perp for silent vs not within appc bin
    print(" perp (interference) by appc-bin, silent vs fires:")
    t=d.groupby(['bin','silent']).perp.mean().unstack(); print(t.round(3).T.to_string())
    t=d.groupby(['bin','silent']).par.mean().unstack(); print(" par:\n",t.round(3).T.to_string())
    # regress pre on appc among firing, predict for silent
    from numpy.polynomial import polynomial as Pn
    fire=d[~d.silent]
    A=np.c_[np.ones(len(d)),d.appc]; coef=np.linalg.lstsq(np.c_[np.ones(len(fire)),fire.appc], fire.pre,rcond=None)[0]
    res=d.pre-(coef[0]+coef[1]*d.appc)
    print(" resid of pre vs appc (fit on firing prompts): silent mean %.3f  fires mean %.3f  sd %.3f"%(res[d.silent].mean(),res[~d.silent].mean(),res.std()))
    print(" corr(pre, appc) all=%.3f"%np.corrcoef(d.pre,d.appc)[0,1], " R2 of pre on appc=%.3f"%(np.corrcoef(d.pre,d.appc)[0,1]**2))
    # absorber contribution to main pre-activation
    f=d[d.full]
    print(" FULL: hole_abs (e_perp.w_abs * x.w_abs) mean=%.4f  |.|mean=%.4f ; vs main pre-thr gap mean %.3f ; xa(x.w_abs) mean=%.3f"%(f.hole_abs.mean(),f.hole_abs.abs().mean(),(f.thr-f.pre).mean(),f.xa.mean()))
    print(" FULL: unique absorber ids/prompts:", f.ab.nunique(), len(f), " top absorber share:", Counter(zip(f.sd,f.ab)).most_common(3))
    print(" abpre/thr FULL:", (f.abpre/f.thr).mean().round(2)," abs act", f.abact.mean().round(2))
