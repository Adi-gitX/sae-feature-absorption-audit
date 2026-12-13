
import json, numpy as np
from collections import defaultdict
D=json.load(open('results/evergreen_autopsy.json'))
def agg(meth, kinds, f):
    v=[]
    for d in D:
        if d['method']!=meth: continue
        for r in d['rows']:
            if r['kind'] in kinds: v+= f(r)
    return np.array(v,float)
def S(a): 
    return f"n={len(a)} mean={np.nanmean(a):.4f} med={np.nanmedian(a):.4f}" if len(a) else "n=0"
print("== counts per method (prompts) ==")
for m in ['BatchTopK','CoDI']:
    c=defaultdict(int)
    for d in D:
        if d['method']==m:
            for r in d['rows']: c[r['kind']]+=1; c['silent']+= r['silent']; c['silent&full']+= (r['silent'] and r['kind']=='full'); c['full_wrongprobe|silent']+= (r['silent'] and r['full_wrong']); c['all']+=1
    print(m, dict(c), "P(full|silent)=%.3f  P(full_wrongprobe|silent)=%.3f"%(c['silent&full']/max(1,c['silent']), c['full_wrongprobe|silent']/max(1,c['silent'])))
print("g", [ (d['method'],d['seed'],{k:round(v,4) for k,v in d['g'].items()}) for d in D][:1], [ (d['method'],round(d['g']['mean_max_abs_cos'],3)) for d in D])
for m in ['BatchTopK','CoDI']:
  print("=====",m)
  for kinds in [('full',),('partial',),('af1',),('none',)]:
    print("--",kinds)
    print(" |cos(w_main,w_abs)| mean over mains", S(agg(m,kinds,lambda r:[np.mean(np.abs(r['cos_w_mm']))])))
    print(" signed cos(w_main,w_abs)", S(agg(m,kinds,lambda r:[np.mean(r['cos_w_mm'])])))
    print(" max|cos(w_main,w_abs)|", S(agg(m,kinds,lambda r:[np.max(np.abs(r['cos_w_mm']))])))
    print(" cos(w_abs,probe)", S(agg(m,kinds,lambda r:[r['abs_cos_p']])))
    print(" cos(w_main,probe) mean mains", S(agg(m,kinds,lambda r:[np.mean(r['main_cos_p'])])))
    print(" |cos(e_main,e_abs)|", S(agg(m,kinds,lambda r:[np.mean(np.abs(r['cos_e_mm']))])))
    print(" |cos(e_main,w_abs)|", S(agg(m,kinds,lambda r:[np.mean(np.abs(r['cos_e_main_w_abs']))])))
    print(" cos(e_main,probe)", S(agg(m,kinds,lambda r:[np.mean(r['cos_e_main_p'])])), " cos(e_abs,probe)", S(agg(m,kinds,lambda r:[r['cos_e_abs_p']])))
    print(" abs_act", S(agg(m,kinds,lambda r:[r['abs_act']])), " abs_pre/thr", S(agg(m,kinds,lambda r:[r['abs_pre']/r['thr']])))
    print(" best-main pre/thr", S(agg(m,kinds,lambda r:[max(r['main_pre'])/r['thr']])), " frac main pre>0 but <thr", S(agg(m,kinds,lambda r:[float(0<max(r['main_pre'])<r['thr'])])), " frac all main pre<=0", S(agg(m,kinds,lambda r:[float(max(r['main_pre'])<=0)])))
    print(" main_rank(best)", S(agg(m,kinds,lambda r:[r['main_rank']])), " abs_rank", S(agg(m,kinds,lambda r:[r['abs_rank']])))
    print(" app (x.probe)", S(agg(m,kinds,lambda r:[r['app']])), " app_hat/app", S(agg(m,kinds,lambda r:[r['app_hat']/r['app'] if r['app']>0 else np.nan])))
    print(" abs_proj_frac", S(agg(m,kinds,lambda r:[r['abs_proj_frac']])), " n_main", S(agg(m,kinds,lambda r:[r['n_main']])), " n_main_fire", S(agg(m,kinds,lambda r:[r['n_main_fire']])))
    print(" xnorm", S(agg(m,kinds,lambda r:[r['xnorm']])))
# null probe stats
for m in ['BatchTopK','CoDI']:
    sd=[v[0] for d in D if d['method']==m for v in d['null_probe'].values()]
    p025=[v[1] for d in D if d['method']==m for v in d['null_probe'].values()]
    p01=[v[2] for d in D if d['method']==m for v in d['null_probe'].values()]
    print(m,"cos(w_j,probe) over all latents: sd=%.4f  frac>=0.025: %.3f  frac>=0.1: %.4f"%(np.mean(sd),np.mean(p025),np.mean(p01)))
    mc=[c for d in D if d['method']==m for v in d['mains'].values() for c in v['cosp']]
    ec=[c for d in D if d['method']==m for v in d['mains'].values() for c in v['ecosp']]
    print("  main latents cos(w,probe)", S(np.array(mc)), " cos(e,probe)", S(np.array(ec)), "n main latents", len(mc))
