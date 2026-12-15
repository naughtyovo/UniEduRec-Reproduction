# Phase 8D 复跑清单

在本仓库根目录执行 python scripts/check_results.py 可离线核对记录。以下命令仅用于全新 Linux 环境。克隆原仓库后复制本仓库 scripts 下的独立入口，依照原作数据许可自行准备原始数据。

## 独立复跑（会产生 GPU 费用）

只在全新 Linux 工作目录复跑。使用已有 CUDA 版 PyTorch 2.5.1+cu124 环境，按 environment/requirements.freeze.txt 对齐版本。将随包 scripts 下三个独立入口放入项目 scripts 目录，原仓库未跟踪这些文件。准备好 docs/DATASET_SETUP.md 要求的原始数据。已有冻结数据时跳过全部预处理，避免重新采样。

```bash
git clone https://github.com/andykcer/UniEduRec.git UniEduRec_repro
cd UniEduRec_repro
git checkout 2b0af303748aae9fed197f24afc42f733d11946e
cp ../scripts/*.py scripts/
python -m pip install numpy==2.2.4 pandas==3.1.2 pyarrow==26.0.1 pytest
python -m pytest -q
python scripts/check_dataset.py --raw-root data/MOOCCubeX
python -m src.data_mooccubex.run_phase1 --raw-root data/MOOCCubeX --out-root data/processed/v3
python -m src.data_mooccubex.phase2 --root data/processed/v3
python -m src.data_mooccubex.phase3 --root data/processed/v3 --seed 2026 --n-neg 99
for i in 1 2 3; do python scripts/validate_phase${i}.py --root data/processed/v3 || exit 1; done
```

确认三阶段均 PASS 后，调用本次 Phase 4 数据构建函数。README 的 run_phase4.py 还运行其他基线，当前流程只构建样本。

```bash
python - <<'PY'
from pathlib import Path
from src.baselines.training_data import audit
r=Path("data/processed/v3")
if (r/"phase4").exists():raise SystemExit("Existing phase4 preserved")
audit(r,r/"phase4")
PY
export CUDA_VISIBLE_DEVICES=0
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python scripts/phase8d_run_all.py --data-root data/processed/v3 --preflight-only
```

预检通过才运行以下训练命令。使用独立入口调用原生 run_training，测试前加载磁盘最佳权重。只支持完整组跳过，不支持 epoch 恢复。

```bash
set -e
python -u scripts/run_selected_experiments.py --model M1a_Full --seed 2026 --run
python -u scripts/run_full_multiseed.py --run
python -u scripts/run_ablation.py
python -u scripts/run_ablation.py --run
```

保存 logs、data/processed/v3/phase8d_selected 和源码快照。不要在本次已完成的服务器目录重新执行预处理。
