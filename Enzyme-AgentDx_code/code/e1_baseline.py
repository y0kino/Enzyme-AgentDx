from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
"""E1: baseline reproduction of EnzymeDx from the public package (2026-12-17)."""
import json, numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold
from scipy.special import logit as sp_logit

R = str(ROOT) + r"/data/repo"
OUT = str(ROOT) + r"/results/e1_baseline.json"
FEATS = ["is_active_site","is_binding_site","log_min_dist_act","log_min_dist_bind",
         "local_act_density","local_bind_density","norm_position"]

def sdc(am, enz, thr=0.564, lo=0.10, hi=0.90):
    r = am.copy()
    m = (am>=thr)&(enz>=0.5); r[m]=np.maximum(am[m],enz[m])
    m = (am<thr)&(enz<0.5);  r[m]=np.minimum(am[m],enz[m])
    m = (am<thr)&(enz>=hi);  r[m]=enz[m]
    m = (am>=thr)&(enz<=lo); r[m]=enz[m]
    return r

v4 = pd.read_pickle(f"{R}/enzymedx_v4_dataset.pkl")
gs = pd.read_pickle(f"{R}/enzyme_gold_standard.pkl")
calib, holdout = gs['calibration'].copy(), gs['holdout_test'].copy()
P = v4['significance'].str.contains(r'(?i)pathogenic', na=False)
B = v4['significance'].str.contains(r'(?i)benign', na=False)
ref = v4[P ^ B].copy(); ref['label'] = P[ref.index].astype(int)
vus = v4[v4['significance'].str.contains(r'(?i)uncertain', na=False)]

print("="*62); print("E1  BASELINE REPRODUCTION"); print("="*62)
print(f"v4: {v4.shape}, ref: {ref.shape}, vus: {len(vus)}, genes: {v4.gene.nunique()}")

# ---------- 1. holdout per-gene LR ----------
holdout['enzdx_score'] = np.nan
rows=[]
for gene in sorted(calib['gene'].unique()):
    cg = calib[calib['gene']==gene].dropna(subset=FEATS)
    hg = holdout[holdout['gene']==gene].dropna(subset=FEATS)
    if len(cg)<5 or cg['label'].nunique()<2: continue
    eps=1e-6
    x = sp_logit(cg['am_score'].clip(eps,1-eps).values)
    sc = StandardScaler().fit(cg[FEATS].values)
    lr = LogisticRegression(C=0.01, solver='lbfgs', max_iter=2000)
    lr.fit(np.column_stack([x, sc.transform(cg[FEATS].values)]), cg['label'].values)
    if len(hg):
        xh = sp_logit(hg['am_score'].clip(eps,1-eps).values)
        eh = lr.predict_proba(np.column_stack([xh, sc.transform(hg[FEATS].values)]))[:,1]
        holdout.loc[hg.index,'enzdx_score'] = sdc(hg['am_score'].values, eh)
        am_auc_g = roc_auc_score(hg['label'], hg['am_score']) if hg['label'].nunique()>1 else np.nan
        ez_auc_g = roc_auc_score(hg['label'], holdout.loc[hg.index,'enzdx_score']) if hg['label'].nunique()>1 else np.nan
        rows.append(dict(gene=gene, n=len(hg), n_bind=int(hg['n_binding_sites'].iloc[0]),
                         n_act=int(hg['n_active_sites'].iloc[0]), am_auc=am_auc_g, ez_auc=ez_auc_g,
                         delta=(ez_auc_g-am_auc_g) if am_auc_g==am_auc_g else np.nan))
h = holdout.dropna(subset=['enzdx_score'])
am_auc = roc_auc_score(h['label'], h['am_score']); ez_auc = roc_auc_score(h['label'], h['enzdx_score'])
print(f"\n[holdout] n={len(h)}  AM={am_auc:.4f}  EnzymeDx={ez_auc:.4f}  delta={ez_auc-am_auc:+.4f} ({100*(ez_auc-am_auc):+.2f} pp)")
per = pd.DataFrame(rows).sort_values('delta')
print("\nper-gene holdout delta (worst 8):")
print(per.head(8).round(4).to_string(index=False))
print("per-gene holdout delta (best 5):")
print(per.tail(5).round(4).to_string(index=False))
per.to_csv(str(ROOT) + r"/results/e1_per_gene_holdout.csv", index=False)

# ---------- 2. 5-fold VUS reclassification ----------
gene_stats = ref.groupby('gene').agg(n_P=('label','sum'), n_B=('label',lambda x:(x==0).sum()))
trainable = sorted(gene_stats[(gene_stats['n_P']>=5)&(gene_stats['n_B']>=5)].index)
tr = ref[ref['gene'].isin(trainable)].dropna(subset=FEATS).copy()
am_vus = vus[(vus.am_score>0.40)&(vus.am_score<0.70)].copy()
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
tot_vus=0; tot_changed=0; fold_stats=[]
for fold,(tri,tei) in enumerate(sgkf.split(tr, tr['label'], tr['gene'])):
    trn = tr.iloc[tri]; test_genes = set(tr.iloc[tei]['gene'])
    tv = am_vus[am_vus['gene'].isin(test_genes)].dropna(subset=FEATS)
    eps=1e-6
    x = sp_logit(trn['am_score'].clip(eps,1-eps).values)
    sc = StandardScaler().fit(trn[FEATS].values)
    lr = LogisticRegression(C=0.01, solver='lbfgs', max_iter=2000)
    lr.fit(np.column_stack([x, sc.transform(trn[FEATS].values)]), trn['label'].values)
    xv = sp_logit(tv['am_score'].clip(eps,1-eps).values)
    ev = lr.predict_proba(np.column_stack([xv, sc.transform(tv[FEATS].values)]))[:,1]
    ezv = sdc(tv['am_score'].values, ev)
    am_p = (tv['am_score'].values>=0.564).astype(int); ez_p=(ezv>=0.564).astype(int)
    ch = int((am_p!=ez_p).sum())
    tot_vus += len(tv); tot_changed += ch
    fold_stats.append(dict(fold=fold, n_vus=len(tv), changed=ch))
print(f"\n[5-fold VUS] scored={tot_vus}  reclassified={tot_changed} ({100*tot_changed/tot_vus:.1f}%)  per fold: {fold_stats}")

# ---------- 3. ablation (correct test fold) ----------
sgkf2 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
abl = {'AM_logit_only':[], 'AM_plus_noise':[], 'AM_plus_enzyme':[]}
for fold,(tri,tei) in enumerate(sgkf2.split(tr, tr['label'], tr['gene'])):
    trn = tr.iloc[tri]; tst = tr.iloc[tei]
    eps=1e-6
    xa0 = sp_logit(trn['am_score'].clip(eps,1-eps).values).reshape(-1,1)
    xb0 = sp_logit(tst['am_score'].clip(eps,1-eps).values).reshape(-1,1)
    for name in abl:
        if name=='AM_plus_noise':
            rng=np.random.RandomState(42+fold)
            xa=np.column_stack([xa0, rng.randn(len(trn),7)])
            xb=np.column_stack([xb0, rng.randn(len(tst),7)])
        elif name=='AM_plus_enzyme':
            sc=StandardScaler().fit(trn[FEATS].values)
            xa=np.column_stack([xa0, sc.transform(trn[FEATS].values)])
            xb=np.column_stack([xb0, sc.transform(tst[FEATS].values)])
        else:
            xa, xb = xa0, xb0
        lr=LogisticRegression(C=0.01, solver='lbfgs', max_iter=2000)
        lr.fit(xa, trn['label'].values)
        enz=lr.predict_proba(xb)[:,1]
        abl[name].append(roc_auc_score(tst['label'], sdc(tst['am_score'].values, enz)) - roc_auc_score(tst['label'], tst['am_score']))
print("\n[ablation, corrected test fold]")
for k,v in abl.items(): print(f"  {k:<16s} mean delta = {np.mean(v):+.4%}  (std {np.std(v):.4f})")

res = dict(n_variants=int(len(v4)), n_genes=int(v4.gene.nunique()),
           holdout_n=int(len(h)), am_auc=float(am_auc), enzdx_auc=float(ez_auc),
           delta_auroc=float(ez_auc-am_auc),
           vus_scored=int(tot_vus), vus_reclassified=int(tot_changed),
           fold_stats=fold_stats,
           ablation={k: float(np.mean(v)) for k,v in abl.items()},
           note="Public package has no ClinVar review-status field; expert-panel 686 cannot be recomputed here. VUS correctness (578 correct/30 errors) is not derivable from the public labels.")
json.dump(res, open(OUT,'w',encoding='utf-8'), ensure_ascii=False, indent=2)
print("\nsaved ->", OUT)
