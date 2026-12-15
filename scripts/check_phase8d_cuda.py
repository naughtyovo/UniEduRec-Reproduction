"""Linux launcher: observe the native Phase 8D preflight, never request training."""
import json
from pathlib import Path
import sys
import time

START = time.perf_counter()
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase8d_run_all as native

EXPECTED = {
    "M0_baseline": (False, False),
    "M1a_S_side_only": (True, False),
    "M1a_T_time_only": (False, True),
    "M1a_Full": (True, True),
}
SIDE = {"course_emb.weight", "exercise_emb.weight", "course_proj.weight",
        "exercise_proj.weight", "video_course_idx", "problem_exercise_idx"}


def require(value, message):
    if not value:
        raise RuntimeError(message)


def inspect_arrays(data):
    n = len(data["uids"])
    print("Input records/users/items:", n, data["n_users"], data["n_items"], flush=True)
    require((n, data["n_users"], data["n_items"]) == (1248781, 64062, 1417809),
            "Unexpected record, user or item count")
    for key in ("uidx", "eidx", "pos", "pos_types", "neg", "neg_types",
                "vi", "vt", "vm", "va", "pi", "pt", "pm", "pa"):
        shape = (n, 4) if key in ("neg", "neg_types") else (
            (n, 50) if len(key) == 2 else (n,))
        require(data[key].shape == shape, f"{key}: {data[key].shape} != {shape}")
    for key, low, high in (("pos", 1, data["n_items"]), ("neg", 1, data["n_items"]),
                           ("vi", 0, data["n_items"]), ("pi", 0, data["n_items"]),
                           ("uidx", 0, data["n_users"]), ("va", 0, 10), ("pa", 0, 10)):
        a = data[key]
        require(low <= a.min() and a.max() < high, f"Invalid range: {key}")
    for i, (uid, idx) in enumerate(zip(data["uids"], data["eidx"])):
        ev = data["events"].get(uid)
        require(ev is not None and 0 <= idx < len(ev[0]) and ev[2][idx] == idx
                and ev[0][idx] == data["pos"][i] and ev[1][idx] == data["pos_types"][i]
                and data["user2idx"][uid] == data["uidx"][i], f"Target mismatch at row {i}")


def verify(pre):
    require(pre["device"].split(":")[0] == "cuda", "CPU fallback")
    require(pre["data_records"] == 1248781, "Training size mismatch")
    require([r["model"] for r in pre["checks"]] == list(EXPECTED), "Unexpected models")
    for r in pre["checks"]:
        name = r["model"]
        side, age = EXPECTED[name]
        f, a = r["feature"], r["audit"]
        require((f["use_side"], f["use_age"], f["use_video_time"], f["use_problem_time"])
                == (side, age, age, age), name + " feature flags")
        extras = (SIDE if side else set()) | ({"age_emb.weight"} if age else set())
        require(a["common_keys"] == 63 and a["max_abs_diff"] == 0 and a["seed"] == 2026
                and set(a["extra_keys"]) == extras, name + " init mismatch")
        require(r["finite"] and r["forward_shape"] == [8, 5] and r["params"] > 0,
                name + " forward mismatch")
        print(name, "params", r["params"], "shape", r["forward_shape"],
              "finite", r["finite"], "common", a["common_keys"], "diff", a["max_abs_diff"])


def main():
    import resource
    require(len(sys.argv) == 3 and sys.argv[1] == "--preflight-only",
            "Usage: python scripts/check_phase8d_cuda.py --preflight-only NEW_OUTPUT_DIRECTORY")
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    report = {"status": "INCOMPLETE", "torch": str(torch.__version__), "models": []}
    original = native.score_batch
    old_argv = sys.argv
    try:
        require(torch.cuda.is_available(), "CUDA unavailable, stopped before data loading")
        report["gpu"] = torch.cuda.get_device_name(0)
        print("CUDA:", report["gpu"], flush=True)
        torch.cuda.reset_peak_memory_stats()
        names = iter(EXPECTED)
        common = set()

        def observe(model, kind, data, idxs, device):
            name = next(names)
            if not report["models"]:
                inspect_arrays(data)
                common.update(model.state_dict())
            require(len(common) == 63 and common.issubset(model.state_dict()), name + " missing keys")
            devices = {str(t.device) for t in (*model.parameters(), *model.buffers())}
            require(devices == {"cuda:0"}, f"{name}: unexpected devices {devices}")
            torch.cuda.synchronize()
            t = time.perf_counter()
            scores = original(model, kind, data, idxs, device)
            torch.cuda.synchronize()
            row = dict(model=name, model_devices=sorted(devices), output_device=str(scores.device),
                       forward_seconds=time.perf_counter()-t,
                       nan=int(torch.isnan(scores).sum().item()), inf=int(torch.isinf(scores).sum().item()))
            report["models"].append(row)
            print(row, flush=True)
            require(scores.device == torch.device("cuda:0"), name + " output not on cuda:0")
            return scores

        native.score_batch = observe
        sys.argv = [native.__file__, "--preflight-only", "--data-root", "data/processed/v3",
                    "--out-dir", str(out), "--log-dir", str(out/"native_logs")]
        require(native.main() == 0, "Native preflight failed")
        require(len(report["models"]) == 4, "Missing CUDA observations")
        pre = json.loads((out/"preflight.json").read_text(encoding="utf-8"))
        verify(pre)
        print("Side maps:", pre["side_stats"])
        report["status"] = "PASS"
    finally:
        native.score_batch = original
        sys.argv = old_argv
        report["elapsed_seconds"] = time.perf_counter()-START
        report["peak_rss_MiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
        if torch.cuda.is_initialized():
            report["peak_allocated_MiB"] = torch.cuda.max_memory_allocated()/2**20
            report["peak_reserved_MiB"] = torch.cuda.max_memory_reserved()/2**20
        (out/"resources.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    print("CUDA PREFLIGHT PASS - NO TRAINING")


if __name__ == "__main__":
    main()
