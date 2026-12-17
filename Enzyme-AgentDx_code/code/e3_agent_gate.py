from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E3: Enzyme-AgentDx critic gates on top of the original EnzymeDx protocol.
Saves per-variant scored table and evaluates annotation/consistency/confidence gates.
"""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit as sp_logit

V4 = str(ROOT) + r"/data/repo/enzymedx_v4_dataset.pkl"
OUT_CSV = str(ROOT) + r"/results/e3_vus_scored.csv"
OUT_JSON = str(ROOT) + r"/results/e3_gates.json"
F = ["is_active_site","is_binding_site","log_min_dist_act","log_min_dist_bind",
     "local_act_density","local_bind_density","norm_position"]
THR = 0.564

def asym_v2(am, enz, thr=THR, lo=0.10, hi=0.80):
    r = am.copy()
    r[(am>=thr)&(enz>=0.5)] = np.maximum(am[(am>=thr)&(enz>=0.5)], enz[(am>=thr)&(enz>=0.5)])
    r[(am<thr)&(enz>=hi)] = enz[(am<thr)&(enz>=hi)]
    r[(am>=thr)&(enz<=lo)] = enz[(am>=thr)&(enz<=lo)]
    return r

def tiers(s):
    return np.where(s < 0.20, 'LB', np.where(s < 0.40, 'B', np.where(s < 0.70, 'VUS',
           np.where(s < 0.90, 'P', 'LP'))))

df = pd.read_pickle(V4).reset_index(drop=True)
eps = 1e-6
df['am_logit'] = sp_logit(df['am_score'].clip(eps, 1-eps))
X = np.column_stack([df['am_logit'].values, StandardScaler().fit_transform(df[F].values)])
y = df['label'].values; am = df['am_score'].values
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv = np.zeros(len(df))
for tr, te in skf.split(X, y):
    lr = LogisticRegression(C=0.1, solver='lbfgs', max_iter=2000).fit(X[tr], y[tr])
    cv[te] = asym_v2(am[te], lr.predict_proba(X[te])[:, 1])
df['enz_score'] = cv
df['am_tier'] = tiers(am); df['ez_tier'] = tiers(cv)
v = df[df.am_tier == 'VUS'].copy()
v['reclass'] = v.ez_tier != 'VUS'
v['ez_benign'] = v.ez_tier.isin(['LB','B'])
v['correct'] = v.reclass & (((v.ez_benign) & (v.label == 0)) | ((~v.ez_benign) & (v.label == 1)))
v['wrong'] = v.reclass & ~v.correct
print("baseline: VUS=%d reclass=%d correct=%d wrong=%d acc=%.1f%%" % (
    len(v), v.reclass.sum(), v.correct.sum(), v.wrong.sum(), 100*v.correct.sum()/v.reclass.sum()))
v.to_csv(OUT_CSV, index=False)
print("saved", OUT_CSV)

r = v[v.reclass]
print("\nwrong cases (30):")
cols = ['gene','protein_variant','am_score','enz_score','ez_tier','label','n_active_sites','n_binding_sites',
        'is_active_site','is_binding_site','min_dist_act','min_dist_bind']
print(r[r.wrong][cols].to_string(index=False))

def show_gate(name, mask):
    """mask = boolean on reclassified variants, True = allow reclassification."""
    keep = r[mask]; drop = r[~mask]
    print(f"{name:<34s} keep={len(keep):>4d} correct={int(keep.correct.sum()):>4d} wrong={int(keep.wrong.sum()):>3d} "
          f"acc={100*keep.correct.mean():.1f}%  drop={len(drop)} (wrong dropped={int(drop.wrong.sum())})")
    return dict(name=name, keep=int(len(keep)), correct=int(keep.correct.sum()), wrong=int(keep.wrong.sum()),
                acc=float(100*keep.correct.mean()), dropped=int(len(drop)), wrong_dropped=int(drop.wrong.sum()))

res = [show_gate('baseline (all reclassified)', pd.Series(True, index=r.index))]
res.append(show_gate('gate: gene has binding sites', r.n_binding_sites > 0))
res.append(show_gate('gate: gene has active+binding', (r.n_active_sites > 0) & (r.n_binding_sites > 0)))
res.append(show_gate('gate: dist>5 to both sites', (r.min_dist_act > 5) & (r.min_dist_bind > 5)))
res.append(show_gate('gate: density==0 both', (r.local_act_density == 0) & (r.local_bind_density == 0)))
res.append(show_gate('gate: enz_score<=0.30', r.enz_score <= 0.30))
res.append(show_gate('gate: annot + score<=0.30', (r.n_binding_sites > 0) & (r.enz_score <= 0.30)))
res.append(show_gate('gate: annot + dist + score', (r.n_binding_sites > 0) & (r.min_dist_act > 5) & (r.min_dist_bind > 5) & (r.enz_score <= 0.30)))
json.dump(res, open(OUT_JSON,'w',encoding='utf-8'), ensure_ascii=False, indent=2)
print("\nsaved", OUT_JSON)
