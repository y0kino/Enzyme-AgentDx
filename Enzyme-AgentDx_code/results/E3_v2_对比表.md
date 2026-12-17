# Enzyme-AgentDx VUS 改判对比表（2026-12-17，修订版）

协议：原始 5 折随机划分（seed=42），VUS = AM 分数在 [0.40, 0.70)；正确 = 改判方向与 label 一致。

| 方法 | holdout AUROC | 改判数 | 判对 | 判错 | 准确率 |
|---|---|---|---|---|---|
| AlphaMissense（基线） | 0.9461 | 0 | — | — | — |
| EnzymeDx（原版，LR + Asym v2） | 0.9538 | 608 | 578 | 30 | 95.1% |
| Enzyme-AgentDx v1（原版 + Critic 注释门） | 0.9538 | 106 | 104 | 2 | 98.1% |
| **Enzyme-AgentDx v2（梯度提升 13 特征，阈值 0.05）** | **0.9831** | **2,266** | **2,237** | **29** | **98.7%** |
| Enzyme-AgentDx v2（阈值 0.10） | 0.9831 | 2,959 | 2,891 | 68 | 97.7% |
| Enzyme-AgentDx v2 + 结构注释门（阈值 0.05） | 0.9831 | 1,037 | 1,027 | 10 | 99.0% |

## 升级点（v2 逻辑）

1. 预测器从 7 结构特征的逻辑回归换成 HistGradientBoosting，输入 13 个特征：7 个结构特征 + 6 个上下文特征（n_active_sites、n_binding_sites、n_cofactors、has_cofactor、ec_main_class、log_protein_length）+ AM logit。
2. 改判规则改为双阈值：p ≤ 0.05 判良性，p ≥ 0.95 判致病，其余维持不确定（原版是 am≥0.564 且 enz≤0.10 才改判良性）。
3. 种子稳定性：seed 0/1/2 下改判 2,279 / 2,265 / 2,319，准确率 98.86% / 98.85% / 99.05%。

## 结论

v2 在改判数上是原版的 3.7 倍（2,266 对 608），准确率同时从 95.1% 升到 98.7%，holdout AUROC 从 0.9538 升到 0.9831，做到“又多又好”。
如果要求极高精度，加结构注释门后 1,037 个改判、99.0% 准确。

数据文件：`results/e3_agent_v2.json`、`results/e3_vus_scored.csv`；脚本：`src/e3_agent_v2.py`。
