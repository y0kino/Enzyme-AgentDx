# EnzymeDx: Reproducible Benchmark Package

**From LayerDx Diagnosis to Clinical-Grade Enzyme Variant Resolution**

---

## Quick Start

```bash
python 01_layerdx_diagnosis.py
python 02_enzymedx_core.py
python 03_clinical_validation.py
python 04_three_tier_benchmark.py
```

Each script is self-contained and prints results to stdout. No external downloads required.

---

## Input Data (pre-computed, in `outputs/`)

| File | Description |
|------|-------------|
| `enzymedx_v4_dataset.pkl` | 45,579 variants, 199 enzyme genes |
| `enzyme_gold_standard.pkl` | 5,151 gold standard variants, 61 genes |
| `dbnsfp_scores_fast.pkl` | Tier 2 scores (myvariant.info dbNSFP v4.5a) |
| `gold_standard_with_esm2.pkl` | ESM2 zero-shot LLR scores |
| `gold_standard_with_esm1v.pkl` | ESM-1v zero-shot LLR scores |

---

## Script Overview

### 01 — LayerDx Diagnosis
- Module A (Monotonicity Checker): Friedman test, per-layer AUROC
- Module B (Decoupling Detector): benign variance vs AUROC (Spearman rho)
- Module C (Safety Recommender): variance-weighted vs last-layer
- **Output**: 14/15 families UNSAFE or WARNING

### 02 — EnzymeDx Core
- AUROC on gold standard holdout
- Feature ablation (5-fold CV, AM-only / AM+noise / AM+enzyme)
- VUS resolution in 5-fold CV
- **Output**: +0.78% AUROC, 95.1% VUS accuracy, +578 diagnoses

### 03 — Clinical Validation
- ClinVar expert panel external validation
- ACMG evidence mapping (BP4/PP3)
- Clinical workflow simulation (NNS=10.0)
- Disease specialty stratification
- **Output**: AUROC 0.981 expert panel, 163 ACMG, 7-specialty generalization

### 04 — Three-Tier SOTA Benchmark
- 11-tool AUROC ranking (Tier 1/2/3)
- Bootstrap 2,000 iterations pairwise p-values
- 95% confidence intervals
- **Output**: EnzymeDx SOTA (rank 1/11), all T2 below AM, T3 at chance

---

## Tier Definitions

| Tier | Definition | Tools |
|------|-----------|-------|
| **T1** | Supervised ClinVar-trained predictors | EnzymeDx, AlphaMissense |
| **T2** | General ensemble/constraint tools (no strong ClinVar supervision) | ClinPred, REVEL, BayesDel, MetaLR, MVP, PrimateAI, MPC |
| **T3** | Unsupervised pLM zero-shot | ESM2-8M, ESM-1v 650M |

---

## Key Results

| Metric | Value |
|--------|-------|
| LayerDx families tested | 15 (7 ClinVar + 8 ProteinGym) |
| Families UNSAFE/WARNING | 14/15 (93.3%) |
| Total variants | 45,579 (199 enzyme genes) |
| EnzymeDx AUROC | 0.954 (+0.78% over AM) |
| Best Tier 2 AUROC | 0.938 (ClinPred, -0.78% vs AM) |
| VUS resolution (5-fold) | 608 of 5,808 (95.1% accuracy) |
| Net definitive diagnoses | +578 (+1.3 pp) |
| NNS | 10.0 |
| Expert panel AUROC | 0.981 (+1.57% over AM) |
| Bootstrap p (vs ClinPred) | 0.031 |
| Bootstrap p (vs AM) | <0.001 |

---

## Dependencies

```
Python 3.8+
numpy, pandas, scipy, scikit-learn
```

All pre-computed. No GPU, no API calls, no internet required.

---

