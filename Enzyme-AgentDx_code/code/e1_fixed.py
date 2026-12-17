from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E1-fixed: reproduce EnzymeDx numbers with the original D-drive data and original definitions."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from scipy.special import logit as sp_logit

V4 = str(ROOT) + r"/data/repo/enzymedx_v4_dataset.pkl"
ORIG = str(ROOT) + r"/data/enzymedx_dataset_all.csv.gz"
OUT = str(ROOT) + r"/results/e1_fixed.json"
F = ["is_active_site","is_binding_site","log_min_dist_act","log_min_dist_bind",
     "local_act_density","local_bind_density","norm_position"]
AM_THR = 0.564

def asym_v2_sdc(am, enz, thr=AM_THR, enz_lo=0.10, enz_hi=0.80):
    r = am.copy()
    agree_p = (am >= thr) & (enz >= 0.5)
    ov_p = (am < thr) & (enz >= enz_hi)
    ov_b = (am >= thr) & (enz <= enz_lo)
    r[agree_p] = np.maximum(am[agree_p], enz[agree_p])
    r[ov_p] = enz[ov_p]; r[ov_b] = enz[ov_b]
    return r

df = pd.read_pickle(V4)
eps = 1e-6
df['am_logit'] = sp_logit(df['am_score'].clip(eps, 1-eps))
X = np.column_stack([df['am_logit'].values, StandardScaler().fit_transform(df[F].values)])
y = df['label'].values
am = df['am_score'].values

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv = np.zeros(len(df))
for tr, te in skf.split(X, y):
    lr = LogisticRegression(C=0.1, solver='lbfgs', max_iter=2000).fit(X[tr], y[tr])
    cv[te] = asym_v2_sdc(am[te], lr.predict_proba(X[te])[:, 1])

def tiers(s):
    return np.where(s < 0.20, 'LB', np.where(s < 0.40, 'B', np.where(s < 0.70, 'VUS',
           np.where(s < 0.90, 'P', 'LP'))))

am_t, ez_t = tiers(am), tiers(cv)
vus = am_t == 'VUS'
reclass = vus & (ez_t != 'VUS')
correct = reclass & (((ez_t == 'LB') | (ez_t == 'B')) & (y == 0) | ((ez_t == 'P') | (ez_t == 'LP')) & (y == 1))
wrong = reclass & ~correct
print("="*64); print("E1-FIXED  original definition (asym_v2_full_metrics.py)"); print("="*64)
print(f"VUS (AM tier)       : {int(vus.sum())}")
print(f"Reclassified        : {int(reclass.sum())}")
print(f"Correct             : {int(correct.sum())}")
print(f"Wrong               : {int(wrong.sum())}")
print(f"Accuracy            : {100*correct.sum()/max(reclass.sum(),1):.1f}%")
print(f"VUS label==0 share  : {100*(y[vus]==0).mean():.1f}%  (label of uncertain is 0 by construction)")
print(f"reclass -> benign   : {int(((ez_t=='LB')|(ez_t=='B'))[reclass].sum())}")
print(f"reclass -> path     : {int(((ez_t=='P')|(ez_t=='LP'))[reclass].sum())}")

# ---- expert panel: attach review_status from original CSV ----
df['key'] = df['gene'] + '_' + df['protein_variant'].astype(str)
orig = pd.read_csv(ORIG, low_memory=False, usecols=['gene','hgvs_p','review_status'])
orig['key'] = orig['gene'] + '_' + orig['hgvs_p'].astype(str)
m = df.merge(orig[['key','review_status']].drop_duplicates('key'), on='key', how='left')
m['expert'] = m['review_status'].fillna('').str.contains('expert panel|practice guideline', case=False)
ex = m[m['expert']]
gs = pd.read_pickle(str(ROOT) + r"/data/repo/enzyme_gold_standard.pkl")
t1 = set(gs['tier1_genes'])
ex_t1 = ex[ex['gene'].isin(t1)]
print("\nExpert-panel match back to original CSV (review_status):")
print(f"  all genes        : {len(ex)}  (P={int((ex.label==1).sum())}, B={int((ex.label==0).sum())}), genes={ex.gene.nunique()}")
print(f"  tier1 61 genes   : {len(ex_t1)}  (P={int((ex_t1.label==1).sum())}, B={int((ex_t1.label==0).sum())}), genes={ex_t1.gene.nunique()}")
print("  paper reports 686 (457 P / 229 B): exact definition not found in the saved scripts.")

res = dict(vus=int(vus.sum()), reclassified=int(reclass.sum()), correct=int(correct.sum()),
           wrong=int(wrong.sum()), accuracy=float(100*correct.sum()/max(reclass.sum(),1)),
           vus_label0_share=float((y[vus]==0).mean()),
           expert_all=int(len(ex)), expert_all_P=int((ex.label==1).sum()), expert_all_B=int((ex.label==0).sum()),
           expert_tier1=int(len(ex_t1)), expert_tier1_P=int((ex_t1.label==1).sum()), expert_tier1_B=int((ex_t1.label==0).sum()),
           note="578/608/95.1% reproduces with original script/data. Expert 686 not recovered: matched set is 1664 (all) or 676 (tier1 genes).")
json.dump(res, open(OUT,'w',encoding='utf-8'), ensure_ascii=False, indent=2)
print("\nsaved ->", OUT)
