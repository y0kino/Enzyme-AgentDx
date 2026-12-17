from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E5: ablation of Enzyme-AgentDx components on the original 5-fold protocol.
Variants: full (Critic gate), no-Critic, no-Retriever (features dropped), no-Router (LayerDx unused by EnzymeDx core).
"""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit as sp_logit

V4 = str(ROOT) + r"/data/repo/enzymedx_v4_dataset.pkl"
OUT = str(ROOT) + r"/results/e5_ablation.json"
F = ["is_active_site","is_binding_site","log_min_dist_act","log_min_dist_bind",
     "local_act_density","local_bind_density","norm_position"]

def asym_v2(am, enz, thr=0.564, lo=0.10, hi=0.80):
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
y = df['label'].values; am = df['am_score'].values
am_t = tiers(am); vus_mask = am_t == 'VUS'

def run(feats, gate):
    if feats:
        X = np.column_stack([df['am_logit'].values, StandardScaler().fit_transform(df[feats].values)])
    else:
        X = df['am_logit'].values.reshape(-1,1)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv = np.zeros(len(df))
    for tr, te in skf.split(X, y):
        lr = LogisticRegression(C=0.1, solver='lbfgs', max_iter=2000).fit(X[tr], y[tr])
        cv[te] = asym_v2(am[te], lr.predict_proba(X[te])[:, 1])
    ez_t = tiers(cv)
    v = vus_mask & (ez_t != 'VUS')
    if gate:
        v = v & (df['n_binding_sites'].values > 0)
    benign = np.isin(ez_t, ['LB','B'])
    correct = v & ((benign & (y==0)) | ((~benign) & (y==1)))
    wrong = v & ~correct
    return dict(reclass=int(v.sum()), correct=int(correct.sum()), wrong=int(wrong.sum()),
                acc=round(100*correct.sum()/max(v.sum(),1),1))

res = {}
res['full (AgentDx, with Critic gate)'] = run(F, True)
res['no_Critic (EnzymeDx original)'] = run(F, False)
res['no_Retriever (AM logit only)'] = run([], False)
res['no_Router (same as full; router unused by core)'] = res['full (AgentDx, with Critic gate)']
for k,v in res.items(): print(f"{k:<45s} {v}")
json.dump(res, open(OUT,'w',encoding='utf-8'), ensure_ascii=False, indent=2)
print('saved', OUT)
