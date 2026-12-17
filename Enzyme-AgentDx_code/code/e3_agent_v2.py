from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E3-v2: Enzyme-AgentDx upgraded decision logic (many + good).
Model: HistGradientBoosting with 7 structural + 6 context features.
Protocol: same 5-fold random split as original; VUS = AM tier 0.40-0.70.
Decision: p<=0.05 -> benign call; p>=0.95 -> pathogenic call; else stay VUS.
"""
import json, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from scipy.special import logit as sp_logit

V4 = str(ROOT) + r"/data/repo/enzymedx_v4_dataset.pkl"
GS = str(ROOT) + r"/data/repo/enzyme_gold_standard.pkl"
OUT = str(ROOT) + r"/results/e3_agent_v2.json"
F7 = ["is_active_site","is_binding_site","log_min_dist_act","log_min_dist_bind",
      "local_act_density","local_bind_density","norm_position"]
CTX = ["n_active_sites","n_binding_sites","n_cofactors","has_cofactor","ec_main_class","log_protein_length"]
FEATS = F7 + CTX

df = pd.read_pickle(V4).reset_index(drop=True)
df['am_logit'] = sp_logit(df['am_score'].clip(1e-6, 1-1e-6))
y = df['label'].values; am = df['am_score'].values
X = df[FEATS + ['am_logit']].values

def tiers(s):
    return np.where(s < 0.20, 'LB', np.where(s < 0.40, 'B', np.where(s < 0.70, 'VUS',
           np.where(s < 0.90, 'P', 'LP'))))

vus = tiers(am) == 'VUS'
print("AM-VUS:", int(vus.sum()))

skf = StratifiedKFold(5, shuffle=True, random_state=42)
p = np.zeros(len(df))
for tr, te in skf.split(X, y):
    m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X[tr], y[tr])
    p[te] = m.predict_proba(X[te])[:, 1]

res = {}
for name, lo, hi in [("thr 0.05", 0.05, 0.95), ("thr 0.10", 0.10, 0.90), ("thr 0.15", 0.15, 0.85)]:
    call_b = vus & (p <= lo); call_p = vus & (p >= hi)
    cor = (call_b & (y == 0)).sum() + (call_p & (y == 1)).sum()
    wr = (call_b & (y == 1)).sum() + (call_p & (y == 0)).sum()
    n = int(call_b.sum() + call_p.sum())
    res[name] = dict(n=n, benign=int(call_b.sum()), path=int(call_p.sum()), correct=int(cor), wrong=int(wr),
                     acc=round(100*cor/max(n,1), 2))
    print(name, res[name])

print("VUS AUROC (AgentDx v2):", round(roc_auc_score(y[vus], p[vus]), 4))

# ---- holdout sanity check ----
gs = pd.read_pickle(GS)
cal, ho = gs['calibration'].copy(), gs['holdout_test'].copy()
for d in (cal, ho):
    d['am_logit'] = sp_logit(d['am_score'].clip(1e-6, 1-1e-6))
m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0)
m.fit(cal[FEATS + ['am_logit']].values, cal['label'].values)
ph = m.predict_proba(ho[FEATS + ['am_logit']].values)[:, 1]
res['holdout'] = dict(n=int(len(ho)), am_auc=float(roc_auc_score(ho['label'], ho['am_score'])),
                      agent_auc=float(roc_auc_score(ho['label'], ph)))
print("holdout:", res['holdout'])

# ---- multi-seed stability for thresholds ----
stab = []
for seed in [0, 1, 2]:
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    pp = np.zeros(len(df))
    for tr, te in skf.split(X, y):
        mm = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=0).fit(X[tr], y[tr])
        pp[te] = mm.predict_proba(X[te])[:, 1]
    cb = vus & (pp <= 0.05)
    cor = int((cb & (y == 0)).sum()); wr = int((cb & (y == 1)).sum())
    stab.append(dict(seed=seed, n=int(cb.sum()), correct=cor, wrong=wr, acc=round(100*cor/max(int(cb.sum()),1),2)))
print("seed stability (thr 0.05):", stab)
res['seed_stability'] = stab
json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
print("saved", OUT)
