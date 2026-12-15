"""Phase 8D paired ablation. Audit only unless --run. Full is read-only."""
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


def verify(seed, reference, MODEL):
    d = BASE / MODEL / f"seed_{seed}"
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
                ck["params"]==log["params"] and ck["model_kind"]==audit["model_kind"]==cfg["model_kind"],"Checkpoint config mismatch")
        tensors = ck["model"]
        require(len(tensors)==63+len(audit["extra_keys"]) and set(audit["extra_keys"])<=set(tensors) and (shapes is None or set(tensors)==set(shapes)),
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



import json
import shutil
import statistics as stats
import traceback

M, S, T, F = MODELS = ("M0_baseline","M1a_S_side_only","M1a_T_time_only",MODEL)
QUEUE = [(m,s) for m in (M,S,T) for s in SEEDS]
ALL = [(F,s) for s in SEEDS] + QUEUE
EFFECTS = {"Side - M0":(S,M), "Time - M0":(T,M), "Full - M0":(F,M),
           "Full - Side":(F,S), "Full - Time":(F,T), "Interaction":(F,S,T,M)}


def chart(path, protocol, points):
    # Separate symmetric axes per metric. Dots are paired seeds, bars mean +/- sample SD.
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="530" viewBox="0 0 1100 530">',
           '<rect width="100%" height="100%" fill="#f7fafc"/>',
           '<g font-family="Arial,sans-serif" font-size="14" fill="#142d47">']
    def label(x,y,t,size=14,anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}">{t}</text>')
    label(24,36,f"Phase 8D    /    Natural {protocol}    /    Paired effects (percentage points)",23)
    colors = ["#087f83","#b45418","#7553b5"]
    for i,s in enumerate(SEEDS):
        svg.append(f'<circle cx="{35+i*90}" cy="65" r="5" fill="{colors[i]}"/>')
        label(46+i*90,70,s)
    label(317,70,"Black dot and line: mean ± sample SD     |     Vertical line: zero")
    for j,name in enumerate(EFFECTS):
        label(24,151+60*j,name,16)
    for i,k in enumerate(one.METRICS):
        x=245+188*i
        limit=max(1, math.ceil(max(max(map(abs,v))+stats.stdev(v) for (n,m),v in points.items() if m==k)))
        scale=80/limit
        label(x,103,k,17,"middle")
        label(x,122,f"−{limit}   to   +{limit}",12,"middle")
        svg.append(f'<path d="M{x} 130v350" stroke="#a1b1bf"/>')
        for j,name in enumerate(EFFECTS):
            y=148+60*j
            v=points[name,k]
            a,b=stats.mean(v),stats.stdev(v)
            svg.append(f'<path d="M{x+scale*(a-b)} {y}h{2*b*scale}" stroke="#132d44" stroke-width="3"/>')
            for r,(value,color) in enumerate(zip(v+[a],colors+["#132d44"])):
                svg.append(f'<circle cx="{x+scale*value}" cy="{y+[-10,0,10,0][r]}" r="4" fill="{color}"/>')
            label(x,y+29,f"{a:+.3f}",13,"middle")
    label(24,513,"Interaction = Full − Side − Time + M0. Positive values indicate a larger joint gain than the sum of separate gains.")
    path.write_text("".join(svg)+"</g></svg>",encoding="utf-8")


def report(results,out):
    require(set(results)==set(ALL),"Expected 12 verified runs")
    one.write(out/"runs.json",list(results.values()))
    lines=["# Phase 8D · Natural 1:99","", "按种子配对，Std 为样本标准差。相对提升为逐种子相对变化的均值。交互项为 Full − Side − Time + M0。",""]
    def table(name,head,rows):
        with (out/(name+".csv")).open("x",newline="",encoding="utf-8-sig") as f:
            csv.writer(f).writerows([head]+rows)
        lines.extend(["## "+name,""," | ".join(head)," | ".join(["---"]*len(head))])
        for row in rows:
            lines.append(" | ".join(f"{x:.6f}" if isinstance(x,float) else str(x) for x in row))
        lines.append("")
    fields=["model","seed","best_epoch","best_val_hr5","train_including_validation_seconds",
            "train_excluding_validation_approx_seconds","validation_seconds","test_seconds","wall_seconds","peak_gpu_allocated_MiB"]
    table("resources",fields,[[results[key][f] for f in fields] for key in ALL])
    for p in ("filtered","full"):
        scores,changes,points=[],[],{}
        for k in one.METRICS:
            vals={m:[results[m,s]["test"][p][k] for s in SEEDS] for m in MODELS}
            for m,v in vals.items():
                scores.append([m,k,*v,stats.mean(v),stats.stdev(v)])
            for name,models in EFFECTS.items():
                v=[100*sum(sign*vals[m][i] for sign,m in zip((1,-1,-1,1),models)) for i in range(3)]
                points[name,k]=v
                rel=[x/y for x,y in zip(v,vals[models[1]])] if len(models)==2 and all(vals[models[1]]) else []
                changes.append([name,k,*v,stats.mean(v),stats.stdev(v),sum(x>0 for x in v),
                                stats.mean(rel) if rel else "NA",stats.stdev(rel) if rel else "NA"])
        table(p+"_scores",["Model","Metric","2026","2027","2028","Mean","Std"],scores)
        table(p+"_effects",["Contrast","Metric","2026 pp","2027 pp","2028 pp","Mean pp","Std pp","Positive seeds","Mean %","Std %"],changes)
        chart(out/(p+".svg"),p,points)
        lines.extend([f"![{p}]({p}.svg)",""])
        for name in EFFECTS:
            v=points[name,"HR@5"]
            lines.append(f"- {name} 的 HR@5 平均变化 {stats.mean(v):+.3f} 个百分点，三个种子中 {sum(x>0 for x in v)} 个为正。")
        a=stats.mean(points["Interaction","HR@5"])
        lines.extend(["", "HR@5 联合增益"+("高于" if a>0 else "低于" if a<0 else "等于")+"两项独立增益之和。仅三个种子，不能据此断言统计显著。",""])
    (out/"report.md").write_text("\n".join(lines),encoding="utf-8")


def execute(run,out):
    torch.set_num_threads(min(4,torch.get_num_threads()))
    ref=read(folder(2026)/"input_sha256.json")
    results={}
    pending=[]
    for m,s in ALL:
        if m==F or (BASE/m/f"seed_{s}").exists():
            results[m,s]=verify(s,ref,m)
            print("[reuse]",m,s)
        else:
            pending.append((m,s))
    check_inputs(ref)
    if not pending:
        report(results,out)
        print("[DONE] 12/12",out)
        return
    require(torch.cuda.device_count()==1,"Expose one CUDA GPU")
    check_environment(read(folder(2026)/"environment.json"))
    hours=stats.mean(results[F,s]["wall_seconds"] for s in SEEDS)*len(pending)/3600
    free=shutil.disk_usage(BASE).free/2**30
    plan=dict(verified=len(results),pending=len(pending),estimated_hours=hours,free_GiB=free,
              budget_GiB=len(pending)+2,configs=[one.configuration(one.ENTRIES[m],s) for m,s in pending])
    one.write(out/"plan.json",plan)
    print(json.dumps(plan,indent=2),flush=True)
    require(free>=plan["budget_GiB"],"Insufficient disk budget")
    if not run:
        print("[PLAN ONLY] verified",len(results),"pending",len(pending))
        return
    for m,s in pending:
        require((m,s) in QUEUE and m!=F,"Forbidden run")
        require(not (BASE/m/f"seed_{s}").exists(),"Output appeared after planning")
        check_code(folder(2026)/"source.zip")
        check_inputs(ref)
        path=out/f"{m}_{s}.log"
        print("[start]",m,s,path,flush=True)
        with path.open("x",encoding="utf-8") as log:
            subprocess.run([sys.executable,"-u",str(RUNNER),"--model",m,"--seed",str(s),"--run"],
                           cwd=one.PROJECT,stdout=log,stderr=subprocess.STDOUT,check=True)
        results[m,s]=verify(s,ref,m)
        print(f"[progress] {len(results)}/12",flush=True)
    check_inputs(ref)
    report({(m,s):verify(s,ref,m) for m,s in ALL},out)
    print("[DONE] 12/12",out)


if __name__=="__main__":
    import fcntl
    parser=argparse.ArgumentParser()
    parser.add_argument("--run",action="store_true")
    args=parser.parse_args()
    root=one.PROJECT/"logs/phase8d_ablation"
    out=root/str(time.time_ns())
    out.mkdir(parents=True,exist_ok=False)
    print("[directory]",out,flush=True)
    try:
        with (root/"queue.lock").open("a") as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            shutil.copyfile(__file__,out/"run_ablation.py")
            execute(args.run,out)
    except BaseException:
        (out/"error.log").write_text(traceback.format_exc(),encoding="utf-8")
        raise