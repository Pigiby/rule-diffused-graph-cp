import csv
import itertools
import json
import os
from pathlib import Path

import numpy as np

from conformal import DAPS, RULE, SNAPS, ConformalManager, ScoreManager
from graphs import HeterophilicDataManager
from models import GCN, H2GCN

cfg = json.loads(Path("configs/synthetic/heterophily_sweep.json").read_text())
results_dir = Path("results/heterophilic_synthetic")

# the lists of the config
g = cfg["grid"]
n_nodes, out_degrees = g["n_nodes"], g["out_degree"]
p1_pos, p1_neg, p2_pos, p2_neg = g["p1_pos"], g["p1_neg"], g["p2_pos"], g["p2_neg"]
grid = list(itertools.product(n_nodes, out_degrees, p1_pos, p1_neg, p2_pos, p2_neg))

# SLURM array: task t of N runs the configurations t, t + N, t + 2N, ... (all of them outside an array)
task = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
n_tasks = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", 1))
my_configs = [(i, values) for i, values in enumerate(grid, 1) if (i - 1) % n_tasks == task]
print(f"task {task} of {n_tasks}: {len(my_configs)} of {len(grid)} configurations", flush=True)

# one results file per model (and task): results/heterophilic_synthetic/<model>/results[_task<t>].csv,
# one row per configuration, split and CP method
Models = (H2GCN, GCN)
results_files = {}
for Model in Models:
    (results_dir / Model.name).mkdir(parents=True, exist_ok=True)
    name = "results.csv" if n_tasks == 1 else f"results_task{task:03d}.csv"
    results_files[Model.name] = results_dir / Model.name / name
    results_files[Model.name].unlink(missing_ok=True)


def save_rows(path: Path, rows: list[dict]) -> None:
    new_file = not path.exists()
    with path.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new_file:
            writer.writeheader()
        writer.writerows(rows)


data = HeterophilicDataManager(cfg)
n_ok = 0
for i, values in my_configs:
    data.set_parameters(*values)
    if not data.generate():
        print(f"[{i}/{len(grid)}] {data.name}: infeasible ({data.infeasible})", flush=True)
        continue
    n_ok += 1

    # scores: the standard one (cfg["cp"]["score"]: APS or 1-p) and the ones with evidence, with and without +L
    standard = ScoreManager(cfg, data)
    scorers = [Scorer(cfg, data, use_labels=use_labels) for Scorer in (DAPS, SNAPS, RULE) for use_labels in (False, True)]
    # CP methods: the standard score, and every evidence score with fixed and tuned weights
    methods = [ConformalManager(cfg, standard)]
    methods += [ConformalManager(cfg, scorer, tuned=tuned) for scorer in scorers for tuned in (False, True)]

    print(f"[{i}/{len(grid)}] {data.name}", flush=True)
    for Model in Models:
        model = Model(cfg, data)
        rows, test_accs = [], []
        for k in range(cfg["split"]["n_splits"]):
            train, val, test = data.split(k)
            logits = model.fit(train, val, data.seed(k))
            acc = model.accuracy(logits, test)
            test_accs.append(acc)
            for method in methods:
                result = method.run(logits, train, val, test, data.seed(k))
                result["weights"] = " ".join(f"{w:g}" for w in result["weights"])
                rows.append({**data.info, "model": model.name, "split": k, "accuracy": acc, **result})
        save_rows(results_files[model.name], rows)

        print(f"  {model.name}: test accuracy {np.mean(test_accs):.3f} +- {np.std(test_accs):.3f}")
        for method in methods:
            mine = [r for r in rows if r["method"] == method.name]
            coverage, set_size, hit = (np.mean([r[key] for r in mine])
                                       for key in ("coverage", "set_size", "singleton_hit"))
            print(f"    {method.name:<16} coverage {coverage:.3f}   set size {set_size:.2f}   "
                  f"singleton hit {hit:.3f}", flush=True)
print(f"{n_ok} / {len(my_configs)} feasible graphs -> {', '.join(str(p) for p in results_files.values())}")
