# UniEduRec Reproduction · Phase 8D

复现 [UniEduRec](https://github.com/andykcer/UniEduRec/tree/2b0af303748aae9fed197f24afc42f733d11946e) 的四模型特征消融。固定 MOOCCubeX 评价样本，配对使用 2026、2027、2028 三个种子。每次训练 3 轮，按完整验证集 Filtered HR@5 选择磁盘最佳权重。

[研究报告](docs/report.md) · [复跑步骤](docs/commands.md) · [全部指标](results/summary.csv) · [逐轮记录](results/epochs.csv) · [环境配置](results/settings.csv) · [输入与模型哈希](results/integrity.csv)

## Natural–Filtered · HR@5

| Model | Published in repository | Reproduction | Δ pp |
|---|---:|---:|---:|
| M0 | 0.7897 ± 0.0097 | 0.7872 ± 0.0075 | −0.250 |
| Side | 0.8944 ± 0.0110 | 0.8989 ± 0.0113 | +0.452 |
| Time | 0.8371 ± 0.0018 | 0.8270 ± 0.0072 | −1.014 |
| Full | 0.9257 ± 0.0021 | 0.9260 ± 0.0045 | +0.034 |

![Author and reproduction](figures/comparison.svg)

Full 相对 M0 平均提高 13.88 个百分点。Time 与原作的差异最大。训练日志中的视频热度和冷启动分桶缺少元数据，不能用于归因。原始数据、模型、机器标识和登录信息未上传。路径已相对化，环境记录只保留复现字段。

## English overview

This independent reproduction covers 12 Phase 8D runs and 36 epochs. Each target is ranked against 99 sampled negatives. Results are means and sample standard deviations over three paired seeds. Full improves HR@5 by 13.88 percentage points over M0. The historical Phase 6.7 leaderboard uses different checkpoint selection procedures. Type-balanced evaluation is pending.

Run `python scripts/check_results.py` with Python 3.10+ to audit the archived metrics offline. Original source, MOOCCubeX data and checkpoints are excluded. Obtain upstream code and data separately under their respective terms. Cite [MOOCCubeX](https://github.com/andykcer/UniEduRec#citation) and credit the upstream repository.
