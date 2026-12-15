# UniEduRec Reproduction · Phase 8D

## 原始项目与复现声明

本仓库独立复现 [andykcer/UniEduRec](https://github.com/andykcer/UniEduRec) 公开版本 **V0.0** 的 Phase 8D 特征消融实验，代码基于上游提交 [`2b0af30`](https://github.com/andykcer/UniEduRec/tree/2b0af303748aae9fed197f24afc42f733d11946e)。UniEduRec 的原始模型设计及相关研究成果归原项目作者。本仓库用于独立复现、实验验证和后续研究。

我们固定 MOOCCubeX 的数据划分和评价样本，分别训练 M0、Side-only、Time-only 和 Full。每个模型使用相同的三个随机种子，共完成 **4 个模型 × 3 个种子 = 12 组实验**。每轮在完整 Natural 验证集上评价，按 Filtered HR@5 选择最佳轮次，测试前重新加载对应的 `best.pt`。

[研究报告](docs/report.md) · [复跑步骤](docs/commands.md) · [全部指标](results/summary.csv) · [逐轮记录](results/epochs.csv) · [环境配置](results/settings.csv) · [输入与模型哈希](results/integrity.csv)

## 实验环境（Environment）

| 硬件或软件 | 实验配置 |
|---|---|
| 操作系统 | Linux 5.15 |
| GPU | NVIDIA GeForce GTX 1080 Ti |
| 显存 | 11 GiB |
| NVIDIA 驱动 | 550.163.01 |
| Python | 3.11.11 |
| PyTorch | 2.5.1+cu124 |
| CUDA | 12.4 |
| cuDNN | 9.1.0 |
| NumPy | 2.2.4 |
| pandas | 3.1.2 |
| PyArrow | 26.0.1 |

[运行环境记录](experiments/M1a_Full/seed_2026/environment.json) · [完整依赖版本](environment/requirements.freeze.txt)

## 实验超参数（Hyperparameters）

| 参数 | 取值 |
|---|---|
| 嵌入维度 | 64 |
| Transformer 层数 | 每条历史流 2 层 |
| 注意力头数 | 4 |
| 最大序列长度 | 每条历史流 50 |
| 训练批大小 | 128 |
| 训练轮数 | 3 |
| 学习率 | 0.001 |
| 权重衰减 | 0.000001 |
| 优化器 | AdamW |
| 损失函数 | BPR |
| 训练随机种子 | 2026、2027、2028 |

## 原作者代码与本次复现工作

**原作者提供**了 UniEduRec 模型架构、数据预处理逻辑、BPR 训练逻辑、评价协议和 [Phase 8D 消融实验设计](https://github.com/andykcer/UniEduRec/blob/2b0af303748aae9fed197f24afc42f733d11946e/docs/V3_phase8D_factorial_experiment_report.md)。

**本次复现**沿用上游训练函数，完成以下工作。

- 搭建独立实验环境，验证数据完整性，执行 CUDA 预检查和小规模训练测试。
- 新增[单模型训练入口](scripts/run_selected_experiments.py)和[多种子调度脚本](scripts/run_full_multiseed.py)，运行[完整消融实验](scripts/run_ablation.py)。
- 核对模型权重和输入数据的 SHA256，汇总三种子的均值、样本标准差及配对差异，绘制图表并与[原作者结果逐项对比](results/comparison.csv)。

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
