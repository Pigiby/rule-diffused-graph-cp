import csv
import json
import os
from pathlib import Path

import numpy as np

from conformal import DAPS, RULE, SNAPS, ConformalManager, ScoreManager
from graphs import HeterogeneousDataManager
from models import GCN, HAN, HGT
from models.gat import GAT

cfg = json.loads(Path("configs/heterogeneous/han_datasets.json").read_text())
results_dir = Path("results") / "heterogeneous"
Models = (GCN, GAT, HAN, HGT)

# SLURM array: task t runs the dataset t of cfg["run"] (all of them outside an array)
task = os.environ.get("SLURM_ARRAY_TASK_ID")
datasets = cfg["run"] if task is None else [cfg["run"][int(task)]]


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


data = HeterogeneousDataManager(cfg)
for name in datasets:
    data.load(name)
    print(f"{name}: {data.n} {data.spec['target']} nodes, {len(data.classes)} classes, "
          f"DAPS / SNAPS graph {data.spec['model_metapath']}", flush=True)
    for row in data.stats():
        print(f"    {row['metapath']:<6} {row['edges']:>9} edges   isolated {row['isolated']:>5}   "
              f"homophily {row['homophily']:.3f}", flush=True)

    standard = ScoreManager(cfg, data)
    scorers = [Scorer(cfg, data, use_labels=use_labels) for Scorer in (DAPS, SNAPS, RULE) for use_labels in (False, True)]
    methods = [ConformalManager(cfg, standard)]
    methods += [ConformalManager(cfg, scorer, tuned=tuned) for scorer in scorers for tuned in (False, True)]

    splits = [data.split(k) for k in range(cfg["split"]["n_splits"])]

    for Model in Models:
        model = Model(cfg, data)
        rows, test_accs = [], []
        for k, (train, val, test) in enumerate(splits):
            logits = model.fit(train, val, data.seed(k))
            acc = model.accuracy(logits, test)
            test_accs.append(acc)
            for method in methods:
                result = method.run(logits, train, val, test, data.seed(k))
                result["weights"] = " ".join(f"{w:g}" for w in result["weights"])
                rows.append({**data.info, "model": model.name, "split": k, "accuracy": acc, **result})
        save_rows(results_dir / name / model.name / "results.csv", rows)

        print(f"  {model.name}: test accuracy {np.mean(test_accs):.3f} +- {np.std(test_accs):.3f}")
        for method in methods:
            mine = [r for r in rows if r["method"] == method.name]
            coverage, set_size, hit = (np.mean([r[key] for r in mine])
                                       for key in ("coverage", "set_size", "singleton_hit"))
            print(f"    {method.name:<16} coverage {coverage:.3f}   set size {set_size:.2f}   "
                  f"singleton hit {hit:.3f}", flush=True)
