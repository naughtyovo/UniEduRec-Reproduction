"""Validate the archived metrics with Python's standard library."""
import csv, json, math, statistics
from pathlib import Path

root = Path(__file__).resolve().parents[1]
models = dict(M0="M0_baseline", Side="M1a_S_side_only", Time="M1a_T_time_only", Full="M1a_Full")
seeds = [2026, 2027, 2028]
results = {}
baseline = None
for name, model in models.items():
    for seed in seeds:
        folder = root / "experiments" / model / f"seed_{seed}"
        def load(key):
            return json.loads((folder / (key + ".json")).read_text(encoding="utf8"))
        r, log, test = load("completed"), load("training_log"), load("test")
        assert (r["model"], r["seed"], r["status"]) == (model, seed, "completed")
        assert r["tested_sha256"] == log["tested_sha256"]
        assert len(log["epochs"]) == len(load("validation_epochs")) == 3
        assert max(log["epochs"], key=lambda x:x["val"]["HR@5"])["epoch"] == r["best_epoch"]
        baseline = baseline or load("input_sha256")
        assert baseline == load("input_sha256") == load("input_sha256_after")
        for p, n in [("filtered",312760), ("full",320310)]:
            assert r["test"][p] == test["protocols"][p]["all"]
            assert r["test"][p]["n"] == n
        results[name, seed] = r["test"]
with (root/"results/summary.csv").open(encoding="utf-8-sig") as f:
    rows = list(csv.reader(f))[1:]
    assert len(rows) == 40
    for p, name, k, *numbers in rows:
        values = [results[name,s][p][k] for s in seeds]
        target = values + [statistics.mean(values), statistics.stdev(values)]
        assert len(numbers) == 5 and all(math.isclose(x,float(y),abs_tol=1e-12) for x,y in zip(target,numbers))
print("PASS: 12 runs, 36 epochs, 40 metric summaries")
