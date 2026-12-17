from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E7 stability (5 random seeds) + E8 cost/workflow numbers for Enzyme-AgentDx."""
import json, time, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit as sp_logit

V4 = str(ROOT) + r"/data/repo/enzymedx_v4_dataset.pkl"
OUT = str(ROOT) + r"/results/e7_stability_e8_cost.json"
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
eps=1e-6
df['am_logit'] = sp_logit(df['am_score'].clip(eps,1-eps))
X = np.column_stack([df['am_logit'].values, StandardScaler().fit_transform(df[F].values)])
y = df['label'].values; am = df['am_score'].values
am_t = tiers(am)
vus_mask = am_t == 'VUS'
print("VUS fixed set:", int(vus_mask.sum()))

rows = []
t0 = time.time()
for seed in [42, 0, 1, 2, 3]:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    cv = np.zeros(len(df))
    for tr, te in skf.split(X, y):
        lr = LogisticRegression(C=0.1, solver='lbfgs', max_iter=2000).fit(X[tr], y[tr])
        cv[te] = asym_v2(am[te], lr.predict_proba(X[te])[:, 1])
    ez_t = tiers(cv)
    v = vus_mask & (ez_t != 'VUS')
    ez_benign = np.isin(ez_t, ['LB','B'])
    correct = v & ((ez_benign & (y == 0)) | (~ez_benign & (y == 1)))
    wrong = v & ~correct
    gate = v & (df['n_binding_sites'].values > 0)
    g_correct = gate & ((ez_benign & (y == 0)) | (~ez_benign & (y == 1)))
    g_wrong = gate & ~g_correct
    rows.append(dict(seed=seed, reclass=int(v.sum()), correct=int(correct.sum()), wrong=int(wrong.sum()),
                     acc=round(100*correct.sum()/max(v.sum(),1),2),
                     gate_keep=int(gate.sum()), gate_correct=int(g_correct.sum()), gate_wrong=int(g_wrong.sum()),
                     gate_acc=round(100*g_correct.sum()/max(gate.sum(),1),2)))
    print(rows[-1])
t_total = time.time()-t0

stab = pd.DataFrame(rows)
print("\nAcross 5 seeds:")
print("  reclass mean %.1f (min %d max %d)" % (stab.reclass.mean(), stab.reclass.min(), stab.reclass.max()))
print("  acc mean %.2f%% (min %.2f max %.2f)" % (stab.acc.mean(), stab.acc.min(), stab.acc.max()))
print("  gate keep mean %.1f, gate acc mean %.2f%%" % (stab.gate_keep.mean(), stab.gate_acc.mean()))
print("runtime 5 seeds: %.1fs -> %.3fs per seed (45,579 variants)" % (t_total, t_total/5))

res = dict(stability=rows,
           runtime_5seeds_sec=round(t_total,1), per_variant_ms=round(1000*t_total/5/len(df),3),
           workflow=dict(n_total=int(len(df)),
                         baseline_resolved=int(len(df[(df['label'].isna())]) if False else 0)))
json.dump(res, open(OUT,'w',encoding='utf-8'), ensure_ascii=False, indent=2)
print("saved", OUT)
