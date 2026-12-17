from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E4: expert-panel validation using review_status from the original D-drive ClinVar table.
Recovery note: exact 686 set is not in saved scripts; we rebuild the closest defensible sets
(all matched expert variants; tier-1 61-gene subset) and evaluate with two training schemes.
"""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from scipy.special import logit as sp_logit

V4 = str(ROOT) + r"/data/repo/enzymedx_v4_dataset.pkl"
GS = str(ROOT) + r"/data/repo/enzyme_gold_standard.pkl"
ORIG = str(ROOT) + r"/data/enzymedx_dataset_all.csv.gz"
OUT = str(ROOT) + r"/results/e4_expert.json"
F = ["is_active_site","is_binding_site","log_min_dist_act","log_min_dist_bind",
     "local_act_density","local_bind_density","norm_position"]

df = pd.read_pickle(V4).reset_index(drop=True)
gs = pd.read_pickle(GS)
orig = pd.read_csv(ORIG, low_memory=False, usecols=['gene','hgvs_p','review_status'])
orig['key'] = orig['gene'] + '_' + orig['hgvs_p'].astype(str)
df['key'] = df['gene'] + '_' + df['protein_variant'].astype(str)
m = df.merge(orig[['key','review_status']].drop_duplicates('key'), on='key', how='left')
m['expert'] = m['review_status'].fillna('').str.contains('expert panel|practice guideline', case=False)
P = m['significance'].str.contains(r'(?i)pathogenic', na=False)
B = m['significance'].str.contains(r'(?i)benign', na=False)
ref = m[P ^ B].copy(); ref['label_pb'] = P[ref.index].astype(int)

def sdc(am, enz, thr=0.564, lo=0.10, hi=0.90):
    r = am.copy()
    r[(am>=thr)&(enz>=0.5)] = np.maximum(am[(am>=thr)&(enz>=0.5)], enz[(am>=thr)&(enz>=0.5)])
    r[(am<thr)&(enz<0.5)] = np.minimum(am[(am<thr)&(enz<0.5)], enz[(am<thr)&(enz<0.5)])
    r[(am<thr)&(enz>=hi)] = enz[(am<thr)&(enz>=hi)]
    r[(am>=thr)&(enz<=lo)] = enz[(am>=thr)&(enz<=lo)]
    return r

def fit_gene(g, feats=F):
    rg = ref[ref.gene==g].dropna(subset=feats)
    if len(rg)<5 or rg.label_pb.nunique()<2: return None
    eps=1e-6
    sc = StandardScaler().fit(rg[feats].values)
    X = np.column_stack([sp_logit(rg.am_score.clip(eps,1-eps).values), sc.transform(rg[feats].values)])
    lr = LogisticRegression(C=0.01, solver='lbfgs', max_iter=2000).fit(X, rg.label_pb.values)
    return lr, sc

def predict(model, d, feats=F):
    lr, sc = model; eps=1e-6
    X = np.column_stack([sp_logit(d.am_score.clip(eps,1-eps).values), sc.transform(d[feats].values)])
    return sdc(d.am_score.values, lr.predict_proba(X)[:,1])

def evaluate(ex, tag):
    ex = ex.dropna(subset=F).copy()
    ex['ez'] = np.nan
    for g, d in ex.groupby('gene'):
        mod = fit_gene(g)
        if mod is None: continue
        ex.loc[d.index, 'ez'] = predict(mod, d)
    e = ex.dropna(subset=['ez'])
    if e.label.nunique() < 2:
        return dict(tag=tag, n=int(len(e)), note='single class')
    res = dict(tag=tag, n=int(len(e)), P=int((e.label==1).sum()), B=int((e.label==0).sum()),
               am_auc=float(roc_auc_score(e.label, e.am_score)),
               ez_auc=float(roc_auc_score(e.label, e.ez)),
               am_acc=float(((e.am_score>=0.564).astype(int)==e.label).mean()),
               ez_acc=float(((e.ez>=0.564).astype(int)==e.label).mean()))
    # expert AM-VUS
    v = e[(e.am_score>0.40)&(e.am_score<0.70)]
    res['am_vus_n'] = int(len(v))
    res['am_vus_reclass'] = int(((v.ez>=0.564).astype(int) != (v.am_score>=0.564).astype(int)).sum()) if len(v) else 0
    res['am_vus_correct'] = int((((v.ez>=0.564).astype(int)==v.label) & ((v.am_score>=0.564).astype(int)!=v.label)).sum()) if len(v) else 0
    print(tag, {k: round(x,4) if isinstance(x,float) else x for k,x in res.items()})
    return res

t1 = set(gs['tier1_genes'])
out = []
out.append(evaluate(m[m.expert], 'expert_all_genes'))
out.append(evaluate(m[m.expert & m.gene.isin(t1)], 'expert_tier1_only'))
json.dump(out, open(OUT,'w',encoding='utf-8'), ensure_ascii=False, indent=2)
print('saved', OUT)
