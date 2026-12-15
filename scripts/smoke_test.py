"""CUDA smoke test for M1a_Full. Run from repository root. Never writes formal runs."""
import argparse
import csv
from dataclasses import asdict
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase8d_run_all as phase8

ROOT = Path("data/processed/v3")
ENTRY = next(x for x in phase8.MODELS if x[0] == "M1a_Full")
SEED, STEPS, WARMUP, VALID = 2026, 100, 10, 1024
MIB = 1024**2


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def rss():
    if sys.platform.startswith("linux"):
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return None


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory(device):
    result = {"peak_process_RSS_MiB": rss()}
    if device.type == "cuda":
        result.update(peak_allocated_MiB=torch.cuda.max_memory_allocated(device)/MIB,
                      peak_reserved_MiB=torch.cuda.max_memory_reserved(device)/MIB)
    return result


def setup(out, bs, report, device):
    report["stage"] = "data"
    t = time.perf_counter()
    files = {"phase4/training_pairs": 1248781, "phase4/id_map_items": 1417809,
             "phase4/id_map_users": 64062, "phase2/events_s0": 14483891,
             "phase3/samples_natural_valid": 320310}
    for rel, count in files.items():
        actual = pq.ParquetFile(ROOT/(rel+".parquet")).metadata.num_rows
        require(actual == count, f"{rel}: {actual} != {count}")
    # Read validation only. The test set is never opened.
    val = pq.ParquetFile(ROOT/"phase3/samples_natural_valid.parquet")
    batch = next(val.iter_batches(batch_size=VALID))
    require(batch.num_rows == VALID and all(len(v) == 99 for v in batch.column(
        batch.schema.get_field_index("neg_items")).to_pylist()), "Invalid validation subset")
    pq.write_table(pa.Table.from_batches([batch]), out/"valid_subset.parquet")
    key2idx, _, n_items = phase8.load_id_maps(ROOT)
    ci, ei, nc, ne, stats = phase8.build_side_maps(ROOT, key2idx, n_items)
    del key2idx
    report["side_stats"] = stats
    cfg = phase8.UniEduRecConfig(epochs=3, batch_size=bs, max_len=50, seed=SEED, max_train_records=None)
    print("[data] Building native full training arrays once", flush=True)
    data = phase8.build_m1a_arrays(ROOT, cfg)
    n = len(data["uids"])
    require(n == 1248781 and data["neg"].shape == (n, 4), "Training data mismatch")
    require(data["vi"].shape == data["pi"].shape == (n, 50), "History shape mismatch")
    require(data["pos"].min() > 0 and data["neg"].min() > 0, "Unmapped train candidate")
    require(max(data["pos"].max(), data["neg"].max()) < n_items, "Candidate ID out of range")
    report.update(records=n, data_seconds=time.perf_counter()-t, data_memory=memory(device))
    write_json(out/"report.json", report)
    return data, ci.numpy(), ei.numpy(), nc, ne


def initialize(data, ci, ei, nc, ne, bs):
    _, features, kind = ENTRY
    model, audit, cfg = phase8.build_model(kind, features, data, ci, ei, nc, ne, SEED)
    require(audit["common_keys"] == 63 and audit["max_abs_diff"] == 0.0, f"Init failed: {audit}")
    require(model.use_side and model.use_video_time and model.use_problem_time, "Wrong features")
    require(cfg.max_len == 50 and cfg.batch_size == 128, "Native defaults changed")
    cfg.batch_size = bs
    return model, audit, cfg


def train100(model, data, bs, opt, out, report, device):
    report["stage"] = "training"
    model.train()
    order = np.random.RandomState(SEED).permutation(len(data["uids"]))[:STEPS*bs]
    require(len(order) == STEPS*bs, "Not enough training records")
    order = order.reshape(STEPS, bs)
    probe = model.score_head[-1].weight
    times, checks, losses = [], [], []
    sync(device)
    start = time.perf_counter()
    with (out/"batches.csv").open("x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["batch","loss","grad_tensors","update_max_abs","seconds","extra_check_seconds","peak_RSS_MiB"])
        for step, idx in enumerate(order, 1):
            t = time.perf_counter()
            scores = phase8.score_batch(model, ENTRY[2], data, idx, device)
            require(scores.shape == (bs, 5) and scores.device == probe.device, f"Bad scores: {scores.shape}")
            loss = -F.logsigmoid(scores[:, :1] - scores[:, 1:]).mean()
            require(torch.isfinite(scores).all().item() and torch.isfinite(loss).item(), f"Nonfinite step {step}")
            opt.zero_grad()
            loss.backward()
            sync(device)
            c0 = time.perf_counter()
            gradients = [(name, p.grad) for name,p in model.named_parameters() if p.grad is not None]
            require(gradients and probe.grad is not None, f"Missing gradients at {step}")
            finite = torch.stack([torch.isfinite(g).all() for _,g in gradients]).tolist()
            bad = [name for (name,_),ok in zip(gradients,finite) if not ok]
            require(not bad, f"Nonfinite gradients step {step}: {bad}")
            previous = probe.detach().clone()
            check = time.perf_counter()-c0
            opt.step()
            value = loss.item()
            sync(device)
            c1 = time.perf_counter()
            delta = (probe.detach()-previous).abs().max().item()
            require(math.isfinite(delta) and delta > 0, f"No finite parameter update at step {step}")
            check += time.perf_counter()-c1
            duration = time.perf_counter()-t
            times.append(duration)
            checks.append(check)
            losses.append(value)
            w.writerow([step,value,len(gradients),delta,duration,check,rss()])
            f.flush()
            report["steps_completed"] = step
            if step % 10 == 0:
                print(f"[train] {step}/{STEPS} BPR={value:.6f} mean10={np.mean(losses[-10:]):.6f} "
                      f"delta={delta:.3g} samples/s={10*bs/sum(times[-10:]):.1f}",flush=True)
    seconds = time.perf_counter()-start
    require(all(torch.isfinite(p).all().item() for p in model.parameters()), "Nonfinite final weights")
    steady = np.array(times[WARMUP:])-np.array(checks[WARMUP:])
    report.update(train_seconds=seconds, examples_per_second=STEPS*bs/seconds,
                  batches_per_second=STEPS/seconds, mean_loss=float(np.mean(losses)),
                  first10_loss=float(np.mean(losses[:10])), last10_loss=float(np.mean(losses[-10:])),
                  steady_batch_seconds=float(steady.mean()),
                  steady_batch_p10_p90=np.percentile(steady,[10,90]).tolist(),
                  check_seconds=sum(checks), train_memory=memory(device))
    write_json(out/"report.json", report)
    return order[0][:8]


def roundtrip(model, data, idx, out, report, device):
    report["stage"] = "weight_roundtrip"
    model.eval()
    with torch.no_grad():
        before = phase8.score_batch(model, ENTRY[2], data, idx, device).cpu()
    path = out/"smoke_weights.pt"
    torch.save({"model":model.state_dict(), "config":report["config"], "seed":SEED,
                "step":STEPS,"debug_only":True}, path)
    # Check every saved tensor on CPU and reload into the same architecture.
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require(checkpoint["step"] == STEPS and checkpoint["seed"] == SEED, "Checkpoint metadata")
    for name, tensor in model.state_dict().items():
        require(torch.equal(tensor.cpu(), checkpoint["model"][name]), f"Checkpoint mismatch: {name}")
    with torch.no_grad():
        model.score_head[-1].weight.zero_()
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    with torch.no_grad():
        after = phase8.score_batch(model, ENTRY[2], data, idx, device).cpu()
    torch.testing.assert_close(before, after, rtol=1e-5, atol=1e-6)
    report.update(reload_max_abs_diff=(before-after).abs().max().item(), checkpoint_bytes=path.stat().st_size)
    print("[reload] strict state and scores passed",flush=True)

def validate(model, data, out, report, device):
    report["stage"] = "validation"
    scorer = phase8.make_scorer(model, ENTRY[2], data, None, device)
    original = scorer.score
    def checked(*args):
        s = original(*args)
        require(np.isfinite(s).all(), "Nonfinite validation scores")
        return s
    scorer.score = checked
    sync(device)
    t = time.perf_counter()
    result = phase8.evaluate_scorer(scorer, out/"valid_subset.parquet", batch_size=256)
    sync(device)
    elapsed = time.perf_counter()-t
    require(result["n_targets"] == VALID, "Wrong validation size")
    for protocol in ("filtered","full"):
        metrics = result["protocols"][protocol]["all"]
        require(metrics["n"] > 0 and all(math.isfinite(x) for x in metrics.values()), protocol)
        print("[debug only]", protocol, metrics)
    report.update(validation_seconds=elapsed, validation_targets=VALID)
    write_json(out/"validation_debug.json",result)


def estimate(r):
    steps = math.ceil(r["records"]/r["batch_size"])
    train = 3*steps*r["steady_batch_seconds"]
    one_eval = r["validation_seconds"]*320310/r["validation_targets"]
    return dict(batch_size=r["batch_size"], steps_per_epoch=steps, train_3epochs_hours=train/3600,
                one_validation_minutes=one_eval/60, three_validations_minutes=3*one_eval/60,
                one_test_minutes=one_eval/60,
                one_run_hours=(r["data_seconds"]+train+4*one_eval)/3600,
                twelve_runs_rough_hours=(r["data_seconds"]+12*(train+4*one_eval))/3600,
                method="First 10 batches excluded, subtract extra checks. Validation throughput proxies test. "
                       "Excludes checkpoint I/O, extra slice evaluation and setup beyond data loading. "
                       "Twelve-run projection assumes shared data loading and Full speed for every variant.")


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size",type=int,default=128,choices=[128,64,32])
    ap.add_argument("--run-id",default=time.strftime("%Y%m%d_%H%M%S"))
    args=ap.parse_args()
    require(args.run_id and all(s.isalnum() or s in "_-" for s in args.run_id),"Invalid run id")
    out=Path("smoke_test")/args.run_id
    out.mkdir(parents=True,exist_ok=False)
    bs=args.batch_size
    start=time.perf_counter()
    device=torch.device("cuda:0")
    r=dict(status="INCOMPLETE",stage="startup",debug_only=True,model=ENTRY[0],seed=SEED,
           batch_size=bs,max_len=50,steps=STEPS,warmup= WARMUP,optimizer="AdamW",loss="BPR",
           training_examples=STEPS*bs,torch=str(torch.__version__),cuda=torch.version.cuda,
           python=sys.version,feature=asdict(ENTRY[1]),evaluation_batch_size=256)
    print(json.dumps(r,indent=2),flush=True)
    try:
        require(torch.cuda.is_available(),"CUDA unavailable; no CPU fallback")
        require(shutil.disk_usage(out).free>1024**3,"Less than 1 GiB free")
        r["gpu"]=torch.cuda.get_device_name(0)
        r["git_commit"]=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
        print("GPU:",r["gpu"],"Output:",out,flush=True)
        torch.cuda.reset_peak_memory_stats()
        data,ci,ei,nc,ne=setup(out,bs,r,device)
        r["stage"]="initialization"
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic=True
        torch.backends.cudnn.benchmark=False
        torch.use_deterministic_algorithms(True,warn_only=True)
        model,audit,cfg=initialize(data,ci,ei,nc,ne,bs)
        model.to(device)
        r.update(config=asdict(cfg),init_audit=audit,parameters=sum(p.numel() for p in model.parameters()))
        print("[init]",audit,"params",r["parameters"],flush=True)
        opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr,weight_decay=cfg.weight_decay)
        write_json(out/"report.json",r)
        idx=train100(model,data,bs,opt,out,r,device)
        del opt
        model.zero_grad(set_to_none=True)
        roundtrip(model,data,idx,out,r,device)
        validate(model,data,out,r,device)
        r["estimate"]=estimate(r)
        r.update(status="PASS",stage="finished")
    except BaseException as exc:
        r.update(status="FAILED",error=repr(exc))
        if isinstance(exc,torch.cuda.OutOfMemoryError):
            r["oom"]=True
            print("[OOM] stage:",r["stage"],"No automatic batch reduction.",flush=True)
            (out/"oom.txt").write_text(torch.cuda.memory_summary(),encoding="utf-8")
        (out/"error.log").write_text(traceback.format_exc(),encoding="utf-8")
        raise
    finally:
        r["elapsed_seconds"]=time.perf_counter()-start
        r["resources"]=memory(device) if torch.cuda.is_initialized() else {"peak_process_RSS_MiB":rss()}
        write_json(out/"report.json",r)
    print(json.dumps({"resources":r["resources"],"estimate":r["estimate"]},indent=2))
    print("SMOKE TEST PASS - DEBUG ONLY",flush=True)


if __name__ == "__main__":
    main()
