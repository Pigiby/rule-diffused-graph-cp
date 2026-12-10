import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from conformal import cp_methods
from graphs import HeterogeneousDataManager
from models import GAT, GCN, HAN, MAGNN

cfg = json.loads(Path("configs/heterogeneous/han_datasets.json").read_text())
results_dir = Path(cfg["results_dir"])
# the targets 1 - alpha of CP: every model is calibrated with each of them
coverages = cfg["cp"]["coverages"]
# the four GNNs of MAGNN (Fu et al., WWW 2020): GCN and GAT on the best metapath graph (on val), HAN, MAGNN
Models = (GCN, GAT, HAN, MAGNN)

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
    split_cfg = data.spec.get("split", cfg["split"])
    print(f"{name}: {data.n} {data.spec['target']} nodes, {len(data.classes)} classes, split {split_cfg}", flush=True)
    for row in data.stats():
        print(f"    {row['metapath']:<6} {row['edges']:>9} edges   isolated {row['isolated']:>5}   "
              f"homophily {row['homophily']:.3f}", flush=True)

    methods = cp_methods(cfg, data)
    splits = [data.split(k) for k in range(cfg["split"]["n_splits"])]
    evidence = next(m.scorer for m in methods if m.name == "RULE+H+S-evi").evidence_links
    hop = evidence.hop_pairs
    y = data.y
    print(f"  hop neighbourhood (k = {cfg['cp']['hop_k']}): {hop.shape[1]} pairs, "
          f"{data.n - len(torch.unique(hop[0]))} nodes without, homophily {(y[hop[0]] == y[hop[1]]).double().mean():.3f}")
    print("  evi(rho->) on the labelled nodes of split 0:")
    for text, evi in next(m.scorer for m in methods if m.name == "RULE+H+S-evi").weight_table(
            torch.cat(splits[0][:2])):
        print(f"    {evi:.3f}  {text}")

    for Model in Models:
        model = Model(cfg, data)
        rows, accs, f1s = [], [], []
        for k, (train, val, test) in enumerate(splits):
            logits = model.fit(train, val, data.seed(k))
            acc, f1 = model.accuracy(logits, test), model.macro_f1(logits, test)
            accs.append(acc)
            f1s.append(f1)
            for coverage in coverages:
                for method in methods:
                    out = method.run(logits, train, val, test, data.seed(k), coverage)
                    out["weights"] = " ".join(f"{w:g}" for w in out["weights"])
                    rows.append({**data.info, "model": model.name, "graph": model.chosen, "split": k,
                                 "n_train": len(train), "n_val": len(val), "alpha": round(1 - coverage, 4),
                                 "accuracy": acc, "macro_f1": f1, **out})
        save_rows(results_dir / name / model.name / "results.csv", rows)

        print(f"  {model.name}: macro-F1 {np.mean(f1s):.4f} +- {np.std(f1s):.4f}   "
              f"micro-F1 {np.mean(accs):.4f} +- {np.std(accs):.4f}", flush=True)
        for target in coverages:
            alpha = round(1 - target, 4)
            print(f"   alpha = {alpha:g} (coverage {target:g})", flush=True)
            for method in methods:
                mine = [r for r in rows if r["method"] == method.name and r["alpha"] == alpha]
                coverage, set_size, hit = (np.mean([r[key] for r in mine])
                                           for key in ("coverage", "set_size", "singleton_hit"))
                print(f"    {method.name:<24} coverage {coverage:.3f}   set size {set_size:.2f}   "
                      f"singleton hit {hit:.3f}", flush=True)
