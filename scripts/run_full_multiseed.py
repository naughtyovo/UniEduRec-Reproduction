"""Verify the existing Full/2026 run, then optionally run only Full/2027 and Full/2028."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
import time
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_selected_experiments as one
import numpy as np
import torch

MODEL = "M1a_Full"
SEEDS = (2026, 2027, 2028)
PENDING = (2027, 2028)
ROOT = one.PROJECT / "data/processed/v3"
BASE = ROOT / "phase8d_selected"
RUNNER = Path(one.__file__).resolve()
read, require, sha = one.read, one.require, one.native.sha256


def folder(seed):
    return BASE / MODEL / f"seed_{seed}"


def check_inputs(reference):
    for rel in one.FILES:
        path = ROOT / (rel + ".parquet")
        require(sha(path) == reference[str(path)], f"Input differs from seed 2026: {path}")
    print("[OK] all nine inputs match seed 2026, including training pairs and Natural valid/test", flush=True)


def check_code(path):
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        files = [RUNNER, Path(one.native.__file__).resolve(), one.PROJECT/"configs/phase8/m1a.yaml",
                 *(one.PROJECT/"src").rglob("*.py")]
        for p in files:
            name = p.relative_to(one.PROJECT).as_posix()
            require(name in names and z.read(name) == p.read_bytes(), f"Source differs: {name}")


def check_environment(reference):
    current = dict(python=sys.version, torch=str(torch.__version__), cuda=torch.version.cuda,
                   cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0))
    for key, val in current.items():
        require(reference[key] == val, f"{key}: 2026={reference[key]}, current={val}")
    freeze = subprocess.check_output([sys.executable,"-m","pip","freeze","--all"], text=True)
    old = (folder(2026)/"requirements.freeze.txt").read_text(encoding="utf-8")
    diff = set(freeze.splitlines()) ^ set(old.splitlines())
    if diff:
        print("[WARN] pip freeze changed:", sorted(line.split('==')[0].split(" @ ")[0] for line in diff))
        require(not any(line.lower().startswith(("torch=", "numpy=", "pyarrow=", "pandas="))
                        for line in diff), "Core dependency changed")


def verify(seed, reference):
    d = folder(seed)
    print(f"[verify] {MODEL} seed={seed}", flush=True)
    require(one.completed(d, MODEL, seed), f"Missing completed.json: {d}. No overwrite or epoch resume.")
    cfg = one.configuration(one.ENTRIES[MODEL],seed)
    cfg.update(data_root=str(ROOT),output=str(d))
    actual = read(d/"config.json")
    different = [k for k in set(cfg)|set(actual) if cfg.get(k)!=actual.get(k)]
    require(actual == cfg,f"Config mismatch seed={seed}: {different}")
    require(read(d/"input_sha256.json")==reference==read(d/"input_sha256_after.json"),
            f"Data hashes differ: {d}")
    check_code(d/"source.zip")
    env = read(d/"environment.json")
    env0 = read(folder(2026)/"environment.json")
    require(all(env[k]==env0[k] for k in ("python","torch","cuda","cudnn","gpu")),
            f"Environment mismatch: {d}")
    require((d/"requirements.freeze.txt").stat().st_size>0,"Empty environment snapshot")
    log = read(d/"training_log.json")
    test = read(d/"test.json")
    result = read(d/"completed.json")
    vals = read(d/"validation_epochs.json")
    audit = read(d/"initialization_audit.json")
    require(audit==log["init_audit"] and audit["max_abs_diff"]==0 and audit["seed"]==seed
            and audit["common_keys"]==63 and audit["feature"]==cfg["features"], "Init audit mismatch")
    require(log["feature"]==cfg["features"] and all(log["config"][k]==v for k,v in cfg["training"].items()),
            "Logged config mismatch")
    require(test==log["test"] and log["tested_checkpoint"]=="best.pt","Test log mismatch")
    for p in ("filtered","full"):
        require(result["test"][p]==test["protocols"][p]["all"], f"Summary mismatch: {p}")
    for i,(e,v) in enumerate(zip(log["epochs"],vals),1):
        require(i==e["epoch"]==v["epoch"] and math.isfinite(e["train_loss"])
                and e["val_protocols"]==v["metrics"]["protocols"]
                and e["val"]==e["val_protocols"]["filtered"]["all"],f"Invalid epoch {i}")
    best = max(log["epochs"], key=lambda e:e["val"]["HR@5"])
    require(best["epoch"]==result["best_epoch"] and
            best["val"]["HR@5"]==result["best_val_hr5"]==log["best_val_hr5"],"Wrong best epoch")
    for field in ("wall_seconds","train_including_validation_seconds","test_seconds","peak_gpu_allocated_MiB"):
        require(0<result[field]<math.inf, f"Invalid {field}")
    require(result["train_including_validation_seconds"]==log["train_seconds"],"Timing mismatch")
    shapes = None
    for filename in ("best.pt","last.pt"):
        ck = torch.load(d/filename, map_location="cpu", weights_only=True)
        require(ck["config"]==log["config"] and ck["feature"]==cfg["features"] and
                ck["params"]==log["params"] and ck["model_kind"]=="flex","Checkpoint config mismatch")
        tensors = ck["model"]
        require(len(tensors)==70 and (shapes is None or set(tensors)==set(shapes)),
                f"Checkpoint keys: {filename}")
        if filename=="best.pt":
            shapes={k:t.shape for k,t in tensors.items()}
        require(all(t.shape==shapes[k] and torch.isfinite(t).all().item() for k,t in tensors.items()),
                f"Broken tensor in {filename}")
        require(sum(t.numel() for t in tensors.values() if t.is_floating_point())==log["params"],
                f"Parameter count mismatch: {filename}")
        del tensors,ck
    print(f"[PASS] {MODEL} seed={seed} epoch={best['epoch']} "
          f"test HR@5={result['test']['filtered']['HR@5']:.6f}", flush=True)
    return result


def summarize(results, out):
    lines = ["# M1a_Full · Natural 1:99", "", "样本标准差使用 ddof=1。所有统计使用未舍入指标。"]
    header = ["指标","Seed2026","Seed2027","Seed2028","Mean","Std"]
    summary = {}
    for protocol in ("filtered","full"):
        stats = summary[protocol] = {}
        lines += ["", "## "+protocol.title(), "", " | ".join(header), "---|---:|---:|---:|---:|---:"]
        with (out/f"{protocol}.csv").open("w",encoding="utf-8-sig",newline="") as f:
            writer=csv.writer(f)
            writer.writerow(header)
            for metric in one.METRICS:
                values=[results[s]["test"][protocol][metric] for s in SEEDS]
                mean,std=float(np.mean(values)),float(np.std(values,ddof=1))
                stats[metric]=dict(values=values,mean=mean,std=std)
                writer.writerow([metric,*values,mean,std])
                lines.append(metric+" | "+" | ".join(f"{x:.6f}" for x in (*values,mean,std)))
    h=summary["filtered"]["HR@5"]
    diff=(h["mean"]-0.9257)*100
    lines += ["","## Natural–Filtered HR@5","",
              f"本次 {h['mean']:.6f} ± {h['std']:.6f}，作者 0.9257 ± 0.0021。均值差 {diff:+.4f} 个百分点，样本标准差差值 {h['std']-0.0021:+.6f}。",
              "作者同种子参考值按 2026、2027、2028 排列为 0.9251、0.9239、0.9279。对应差值（百分点）为 "+
              "、".join(f"{100*(x-y):+.4f}" for x,y in zip(h["values"],[0.9251,0.9239,0.9279]))+"。",
              "三次运行均使用相同的预处理文件和评价样本。跨环境算子差异、训练轨迹及最佳轮次选择可能影响结果，三个种子不足以确定因果或显著性。",
              "","Seed | 最佳轮次 | 训练含验证（分钟） | 测试（秒） | 总耗时（分钟） | GPU 峰值 MiB","---|---:|---:|---:|---:|---:"]
    for s in SEEDS:
        r=results[s]
        lines.append(f"{s} | {r['best_epoch']} | {r['train_including_validation_seconds']/60:.2f} | "
                     f"{r['test_seconds']:.2f} | {r['wall_seconds']/60:.2f} | {r['peak_gpu_allocated_MiB']}")
    one.write(out/"summary.json",dict(seeds=SEEDS,ddof=1,metrics=summary,runs=results,hr5_delta_pp=diff))
    text="\n".join(lines)+"\n"
    (out/"report.md").write_text(text,encoding="utf-8")
    print(text,flush=True)


def execute(out,run):
    ref = read(folder(2026)/"input_sha256.json")
    results = {2026:verify(2026,ref)}
    check_inputs(ref)
    pending=[]
    for s in PENDING:
        if folder(s).exists():
            results[s]=verify(s,ref)
        else:
            pending.append(s)
    print("[plan] model=M1a_Full; 2026=read-only; pending=",pending,flush=True)
    one.write(out/"plan.json",dict(model=MODEL,pending=pending,verified=list(results),inputs=ref))
    if pending:
        require(torch.cuda.is_available(),"CUDA unavailable")
        check_environment(read(folder(2026)/"environment.json"))
        if not run:
            print("[check only] No training started.")
            return
    for s in pending:
        require(s in (2027,2028) and not folder(s).exists(),"Unexpected run or existing directory")
        check_code(folder(2026)/"source.zip")
        check_inputs(ref)
        cmd = [sys.executable,"-u",str(RUNNER),"--model",MODEL,"--seed",str(s),
               "--data-root",str(ROOT),"--output-root",str(BASE),"--run"]
        print("[start]",s,"log:",out/f"seed_{s}.log",flush=True)
        with (out/f"seed_{s}.log").open("x",encoding="utf-8") as log:
            subprocess.run(cmd,cwd=one.PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True)
        results[s]=verify(s,ref)
    check_inputs(ref)
    summarize(results,out)
    print("[done] verified 3 seeds; launched", pending, flush=True)


def main():
    import fcntl
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run",action="store_true",help="Run missing Full seeds 2027 and 2028 sequentially")
    args=ap.parse_args()
    logs=one.PROJECT/"logs/full_multiseed"
    logs.mkdir(parents=True,exist_ok=True)
    out=logs/str(time.time_ns())
    out.mkdir()
    print("Audit and report:",out,flush=True)
    torch.set_num_threads(min(4,torch.get_num_threads()))
    with (logs/".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        execute(out,args.run)


if __name__=="__main__":
    main()
