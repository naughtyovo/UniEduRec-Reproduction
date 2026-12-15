"""One Phase 8D model/seed. Plan by default; --run starts the selected experiment."""
import argparse
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from unittest.mock import patch
import zipfile

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import pyarrow.parquet as pq
import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "scripts"))
import phase8d_run_all as native

ENTRIES = {entry[0]: entry for entry in native.MODELS}
TRAIN_N = 1_248_781
EVAL_N = 320_310
FILTERED = {"valid": 315815, "test": 312760}
METRICS = ("HR@5", "HR@10", "NDCG@5", "NDCG@10", "MRR")
FILES = {
    "catalog_video": 2801289, "catalog_problem": 2454422,
    "phase2/events_s0": 14483891, "phase3/candidate_pool": 1417808,
    "phase3/samples_natural_valid": EVAL_N, "phase3/samples_natural_test": EVAL_N,
    "phase4/id_map_users": 64062, "phase4/id_map_items": 1417809,
    "phase4/training_pairs": TRAIN_N,
}


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def configuration(entry, seed):
    cfg = native.UniEduRecConfig(epochs=3, batch_size=128, max_len=50,
                                 max_train_records=None, seed=seed)
    values = asdict(cfg)
    # The legacy val_records field is unused by run_training/evaluate_scorer.
    values.pop("val_records", None)
    return dict(model=entry[0], model_kind=entry[2], features=asdict(entry[1]), seed=seed,
                training=values, loss="BPR", optimizer="AdamW", side_dim=32, age_buckets=10,
                train_records=TRAIN_N, negatives_per_train_record=4, protocol="Natural 1:99",
                valid_records=EVAL_N, test_records=EVAL_N, eval_batch_size=256,
                selection="max valid filtered HR@5; earliest tie; reload best.pt before test",
                cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                deterministic_algorithms="warn_only", cudnn_benchmark=False,
                cudnn_deterministic=True, precision="float32")


def env_snapshot(out):
    def capture(*cmd):
        return subprocess.check_output(cmd, text=True, cwd=PROJECT, errors="replace").strip()
    info = dict(commit=capture("git","rev-parse","HEAD"), status=capture("git","status","--short"),
                python=sys.version, executable=sys.executable, platform=platform.platform(),
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                gpu=torch.cuda.get_device_name(0), argv=sys.argv,
                cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"))
    if shutil.which("nvidia-smi"):
        info["nvidia_smi"] = capture("nvidia-smi")
    write(out/"environment.json", info)
    (out/"requirements.freeze.txt").write_text(
        capture(sys.executable,"-m","pip","freeze","--all")+"\n", encoding="utf-8")
    with zipfile.ZipFile(out/"source.zip","x",zipfile.ZIP_DEFLATED) as z:
        for p in [Path(__file__).resolve(),Path(native.__file__).resolve(),
                  PROJECT/"configs/phase8/m1a.yaml",*sorted((PROJECT/"src").rglob("*.py"))]:
            z.write(p,p.relative_to(PROJECT).as_posix())


def video_slices(root):
    # Same optional diagnostics as native.main, without retaining 320,310 rows.
    meta_path = root/"phase6_video_representation_diagnostics/video_target_enriched.parquet"
    meta = ({(r["user_id"],r["event_idx"],r["target_item"]):r
             for r in pq.read_table(meta_path).to_pylist()} if meta_path.exists() else {})
    video = []
    pf = pq.ParquetFile(root/"phase3/samples_natural_test.parquet")
    for batch in pf.iter_batches(batch_size=4096):
        for row in batch.to_pylist():
            if row["target_type"] == 0 and row["positive_eligible"] and not row["is_repeat_target"]:
                video.append(row)
    return video,meta


def validate_metrics(result, split):
    require(result["n_targets"] == EVAL_N, f"Incomplete {split}")
    for key, count in (("full",EVAL_N),("filtered",FILTERED[split])):
        metrics = result["protocols"][key]["all"]
        require(metrics["n"] == count and all(math.isfinite(metrics[m]) and 0 <= metrics[m] <= 1
                                             for m in METRICS), f"Invalid {split}/{key} metrics")


def run_one(root, base, entry, seed, data, ci, ei, nc, ne, device, video, meta):
    out = base/entry[0]/f"seed_{seed}"
    validations = []
    original_evaluate = native.evaluate_scorer
    original_build = native.build_model
    timing = {}
    expected = configuration(entry,seed)
    best_hash = None

    def build(*args, **kwargs):
        model, audit, cfg = original_build(*args, **kwargs)
        require(all(getattr(cfg,k)==v for k,v in expected["training"].items()),"Native config changed")
        require(audit["seed"] == seed and audit["feature"] == expected["features"]
                and audit["common_keys"] == 63 and audit["max_abs_diff"] == 0, "Initialization mismatch")
        return model,audit,cfg

    def evaluate(scorer, path, **kwargs):
        nonlocal best_hash
        split = "valid" if len(validations) < 3 else "test"
        require(path == root/"phase3"/f"samples_natural_{split}.parquet"
                and kwargs.get("batch_size")==256 and best_hash is None, "Unexpected evaluation")
        if split == "test":
            # Native best_state is a shallow state_dict view. Restore the serialized winner.
            checkpoint = out/"best.pt"
            t = time.perf_counter()
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            require(state["config"]["seed"]==seed and state["feature"]==expected["features"],
                    "Wrong checkpoint")
            scorer.model.load_state_dict(state["model"],strict=True)
            scorer.model.eval()
            del state
            best_hash = native.sha256(checkpoint)
            timing["restore_seconds"] = time.perf_counter()-t
            print("[test] reloaded best.pt", best_hash, flush=True)
        print(f"[{split}] evaluating all {EVAL_N:,} Natural targets", flush=True)
        t = time.perf_counter()
        score = scorer.score
        def finite_score(*args, **kw):
            values = score(*args, **kw)
            require(np.isfinite(values).all(), f"Non-finite {split} scores")
            return values
        with patch.object(scorer, "score", finite_score):
            res = original_evaluate(scorer,path,**kwargs)
        seconds = time.perf_counter()-t
        validate_metrics(res,split)
        if split == "valid":
            validations.append({"epoch":len(validations)+1,"seconds":seconds,"metrics":res})
            write(out/"validation_epochs.json",validations)
        else:
            timing["test_eval_seconds"]=seconds
            write(out/"test.json",res)
        return res

    events3 = {u:ev[:3] for u,ev in data["events"].items()} if entry[2]=="base" else {}
    with patch.multiple(native, ROOT=root, OUT=base, build_model=build, evaluate_scorer=evaluate):
        native.run_training(entry,seed,data,ci,ei,nc,ne,events3,device,video,meta)
    log = read(out/"training_log.json")
    require(len(validations)==len(log["epochs"])==3 and best_hash, "Incomplete experiment")
    winner = max(validations,key=lambda x:x["metrics"]["protocols"]["filtered"]["all"]["HR@5"])
    require(log["best_epoch"]==winner["epoch"] and log["records"]==TRAIN_N, "Wrong winner or train size")
    for e,v in zip(log["epochs"],validations):
        require(e["epoch"]==v["epoch"] and math.isfinite(e["train_loss"]), "Invalid epoch")
        e["val_protocols"] = v["metrics"]["protocols"]
        e["validation_seconds"] = v["seconds"]
    log.update(timing, tested_checkpoint="best.pt", tested_sha256=best_hash)
    write(out/"training_log.json",log)
    peak = max([e["gpu_peak_allocated_MiB"] for e in log["epochs"]]+
               [log["test_peak_allocated_MiB"],int(torch.cuda.max_memory_allocated()/2**20)])
    val_seconds = sum(v["seconds"] for v in validations)
    return dict(model=entry[0],seed=seed,best_epoch=log["best_epoch"],best_val_hr5=log["best_val_hr5"],
                test={p:log["test"]["protocols"][p]["all"] for p in ("filtered","full")},
                train_including_validation_seconds=log["train_seconds"],
                train_excluding_validation_approx_seconds=max(0,log["train_seconds"]-val_seconds),
                validation_seconds=val_seconds,
                test_seconds=timing["test_eval_seconds"],peak_gpu_allocated_MiB=peak,
                tested_sha256=best_hash)


def completed(out, model, seed):
    if not (out/"completed.json").is_file():
        return False
    result = read(out/"completed.json")
    log = read(out/"training_log.json")
    require(result["status"]=="completed" and result["model"]==model and result["seed"]==seed
            and log["model"]==model and log["seed"]==seed and len(log["epochs"])==3
            and log["best_epoch"]==result["best_epoch"] and log["records"]==TRAIN_N
            and log["tested_sha256"]==result["tested_sha256"]==native.sha256(out/"best.pt"),
            "Existing artifacts inconsistent. Preserved for inspection.")
    validate_metrics(log["test"],"test")
    validations = read(out/"validation_epochs.json")
    require(len(validations)==3,"Missing validation history")
    for v in validations:
        validate_metrics(v["metrics"],"valid")
    return True


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", choices=list(ENTRIES), default="M1a_Full")
    ap.add_argument("--seed", type=int, choices=native.SEEDS, default=2026)
    ap.add_argument("--data-root", type=Path, default=Path("data/processed/v3"))
    ap.add_argument("--output-root", type=Path, default=Path("data/processed/v3/phase8d_selected"))
    ap.add_argument("--run", action="store_true",help="Start exactly one run. Otherwise print plan only.")
    args=ap.parse_args()
    root,base=args.data_root.resolve(),args.output_root.resolve()
    entry,seed=ENTRIES[args.model],args.seed
    out=base/entry[0]/f"seed_{seed}"
    config=configuration(entry,seed)
    config.update(data_root=str(root),output=str(out))
    print(json.dumps(config,indent=2),flush=True)
    if completed(out,entry[0],seed):
        print("[skip] completed; pending=0",flush=True)
        print((out/"completed.json").read_text(encoding="utf-8"))
        return
    require(not out.exists(),f"Incomplete or unrecognized directory preserved: {out}. No epoch resume.")
    print("[plan] selected=1 pending=1",flush=True)
    if not args.run:
        print("[plan only] no training launched")
        return
    require(torch.cuda.is_available(),"CUDA unavailable")
    files=[]
    for rel,n in FILES.items():
        p=root/(rel+".parquet")
        require(pq.ParquetFile(p).metadata.num_rows==n, f"Wrong row count: {p}")
        files.append(p)
    base.mkdir(parents=True,exist_ok=True)
    require(shutil.disk_usage(base).free>2*1024**3,"Need 2 GiB of free space including reserve")
    out.mkdir(parents=True,exist_ok=False)
    start=time.perf_counter()
    try:
        write(out/"config.json",config)
        env_snapshot(out)
        before={str(p):native.sha256(p) for p in files}
        write(out/"input_sha256.json",before)
        device=torch.device("cuda:0")
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.use_deterministic_algorithms(True,warn_only=True)
        print("[data] loading full training data",flush=True)
        keys,_,count=native.load_id_maps(root)
        ci,ei,nc,ne,stats=native.build_side_maps(root,keys,count)
        del keys
        write(out/"side_stats.json",stats)
        cfg=native.UniEduRecConfig(**config["training"])
        data=native.build_m1a_arrays(root,cfg)
        require(len(data["uids"])==TRAIN_N and data["neg"].shape==(TRAIN_N,4)
                and data["vi"].shape==data["pi"].shape==(TRAIN_N,50)
                and data["pos"].min()>0 and data["neg"].min()>0,"Unexpected training inputs")
        video,meta=video_slices(root)
        print(f"[run] {entry[0]} seed={seed} records={TRAIN_N} epochs=3 batch=128 max_len=50",flush=True)
        result=run_one(root,base,entry,seed,data,ci.numpy(),ei.numpy(),nc,ne,device,video,meta)
        after={str(p):native.sha256(p) for p in files}
        write(out/"input_sha256_after.json",after)
        require(before==after,"Input hashes changed during training")
        result["wall_seconds"]=time.perf_counter()-start
        result["status"]="completed"
        write(out/"completed.json",result)
        print(json.dumps(result,indent=2),flush=True)
        print("[done] completed=1",flush=True)
    except BaseException as exc:
        write(out/"failure.json",{"error":repr(exc),"elapsed_seconds":time.perf_counter()-start})
        raise


if __name__=="__main__":
    main()
