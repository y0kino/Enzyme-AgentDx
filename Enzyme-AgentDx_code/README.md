# Enzyme-AgentDx: Protein-Knowledge-Driven Agent for Enzyme Missense Variant Interpretation

Reproducibility package for the manuscript *Enzyme-AgentDx: A Protein-Knowledge-Driven Agent for Enzyme Missense Variant Interpretation*.

## Contents

```
Enzyme-AgentDx_code/
├── code/
│   ├── e1_baseline.py      # E1: baseline reproduction (EnzymeDx / AlphaMissense)
│   ├── e1_fixed.py         # E1 fixed: reproduction of the 5,808 / 608 / 578 / 95.1% protocol
│   ├── e2_retriever.py     # E2: UniProt retriever consistency check (120 variants)
│   ├── e3_agent_gate.py    # E3: critique gate precision-coverage trade-off
│   ├── e3_agent_v2.py      # E3 main: Enzyme-AgentDx (13 features, dual thresholds 0.05/0.95)
│   ├── e4_expert.py        # E4: expert panel check
│   ├── e5_ablation.py      # E5: module ablation
│   └── e7_e8.py            # E7 stability (seeds) and E8 runtime
├── data/
│   ├── enzymedx_dataset_all.csv.gz   # variant-level dataset (199 enzyme genes, 45,579 missense variants, gzipped)
│   └── repo/                      # public EnzymeDx data bundle (v4 dataset, gold standard, original scripts)
├── results/                # JSON / CSV / Markdown outputs for every experiment
├── requirements.txt
└── README.md
```

## Environment

Python 3.10+, install dependencies:

```bash
pip install -r requirements.txt
```

## How to run

Run scripts from the package root, for example:

```bash
python code/e3_agent_v2.py
python code/e5_ablation.py
python code/e7_e8.py
```

All paths are resolved relative to the package root through `ROOT = Path(__file__).resolve().parents[1]`. The UniProt script (`e2_retriever.py`) requires internet access; its queried responses are cached in `results/e2_uniprot_cache.json`.

## Main results

| Method | Holdout AUROC | Reclassified (of 5,808) | Correct | Error | Accuracy |
|---|---|---|---|---|---|
| EnzymeDx | 0.9538 | 608 | 578 | 30 | 95.1% |
| Enzyme-AgentDx (main, threshold 0.05) | 0.9831 | 2,266 | 2,237 | 29 | 98.7% |

Stability across three random seeds: 2,265 to 2,319 reclassifications, 98.85% to 99.05% accuracy.

## Data sources

- ClinVar variant summary (2024)
- AlphaMissense hg38 scores
- UniProt protein annotations
- Protein Data Bank (PDB) structures
- EnzymeDx public data bundle (`data/repo/`)

## Notes

- The LLM baseline (`e6_llm_*`) uses DeepSeek V4.1 Flash; its 30 sampled variants and judgments are stored in `results/e6_llm_input.json`, `results/e6_llm_sample_truth.csv`, and `results/e6_llm_pred.json`.
- `results/E1_基线复现报告_2026-12-17.md`, `results/final_report_of_eight_experiments_2026-12-17.md`, and `results/E3_v2_comparison_table.md` document the experiment details.
