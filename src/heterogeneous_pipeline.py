import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from conformal import DAPS, RULE, SNAPS, ConformalManager, ScoreManager, WeightedRULE
from graphs import HeterogeneousDataManager
from models import GCN, HAN, HGT
from models.gat import GAT

cfg = json.loads(Path("configs/heterogeneous/han_datasets.json").read_text())
results_dir = Path("results") / "heterogeneous"
Models = (GCN, GAT, HAN, HGT)

# SLURM array: task t runs the dataset t of cfg["run"] (all of them outside an array)
task = os.environ.get("SLURM_ARRAY_TASK_ID")
datasets = cfg["run"] if task is None else [cfg["run"][int(task)]]


def rule_sets(spec: dict) -> dict[str, dict | None]:
    """The runs of cfg["cp"]["rule_sets"]: "all_rules" (every rule) and, for every pair of thresholds of
    "filtered", "filtered/pos<min_pos>_neg<min_neg>" (the rules with p+ >= min_pos and p- >= min_neg)."""
    runs: dict[str, dict | None] = {"all_rules": None}
    f = spec.get("filtered")
    if f is not None:
        for min_pos in f["min_pos"]:
            for min_neg in f["min_neg"]:
                runs[f"filtered/pos{min_pos:g}_neg{min_neg:g}"] = {"min_pos": min_pos, "min_neg": min_neg,
                                                                   "estimate_on": f["estimate_on"]}
    return runs


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


data = HeterogeneousDataManager(cfg)
runs = rule_sets(cfg["cp"]["rule_sets"])
for name in datasets:
    data.load(name)
    print(f"{name}: {data.n} {data.spec['target']} nodes, {len(data.classes)} classes, "
          f"DAPS / SNAPS graph {data.spec['model_metapath']}", flush=True)
    for row in data.stats():
        print(f"    {row['metapath']:<6} {row['edges']:>9} edges   isolated {row['isolated']:>5}   "
              f"homophily {row['homophily']:.3f}", flush=True)

    standard = ScoreManager(cfg, data)
    shared = [ConformalManager(cfg, standard)]
    shared += [ConformalManager(cfg, Scorer(cfg, data, use_labels=use_labels), tuned=tuned)
               for Scorer in (DAPS, SNAPS) for use_labels in (False, True) for tuned in (False, True)]

    splits = [data.split(k) for k in range(cfg["split"]["n_splits"])]

    # one run per rule set: same models and splits, only the rules used by RULE change
    # RULE: plain mean of the rules; RULE-w: mean weighted by the p+ of the rules
    rule_methods = {run: [ConformalManager(cfg, Scorer(cfg, data, use_labels=use_labels, rule_filter=rule_filter),
                                           tuned=tuned)
                          for Scorer in (RULE, WeightedRULE) for use_labels in (False, True) for tuned in (False, True)]
                    for run, rule_filter in runs.items()}
    labelled0 = torch.cat(splits[0][:2])
    print("  rules (p+, p- on " + (cfg["cp"]["rule_sets"].get("filtered") or {}).get("estimate_on", "all")
          + " labels, split 0):")
    for r in rule_methods["all_rules"][0].scorer.rule_table(labelled0):
        print(f"    p+ {r['p+']:.3f}  p- {r['p-']:.3f}  {r['rule']}")
    for run, methods in rule_methods.items():
        print(f"    {run:<28} {len(methods[0].scorer.select(labelled0)):>3} rules", flush=True)

    for Model in Models:
        model = Model(cfg, data)
        rows = {run: [] for run in runs}
        test_accs = []
        for k, (train, val, test) in enumerate(splits):
            logits = model.fit(train, val, data.seed(k))
            acc = model.accuracy(logits, test)
            test_accs.append(acc)
            labelled = torch.cat([train, val])

            def result(method: ConformalManager) -> dict:
                out = method.run(logits, train, val, test, data.seed(k))
                out["weights"] = " ".join(f"{w:g}" for w in out["weights"])
                return {**data.info, "model": model.name, "split": k, "accuracy": acc, **out}

            shared_rows = [result(method) for method in shared]
            done: dict[tuple, dict] = {}            # runs that keep the same rules share their results
            for run, methods in rule_methods.items():
                kept = methods[0].scorer.select(labelled)
                rule_rows = []
                for method in methods:
                    key = (tuple(kept), method.name)
                    if key not in done:
                        done[key] = result(method)
                    rule_rows.append(done[key])
                f = runs[run] or {"min_pos": 0.0, "min_neg": 0.0}
                meta = {"rule_set": run, "min_pos": f["min_pos"], "min_neg": f["min_neg"], "n_rules": len(kept)}
                rows[run] += [{**r, **meta} for r in shared_rows + rule_rows]

        print(f"  {model.name}: test accuracy {np.mean(test_accs):.3f} +- {np.std(test_accs):.3f}")
        for run in runs:
            save_rows(results_dir / run / name / model.name / "results.csv", rows[run])
        summary = [(m.name, "all_rules") for m in shared] + [(m.name, run) for run, ms in rule_methods.items()
                                                              for m in ms if m.name.endswith("+L-tuned")]
        for method, run in summary:
            mine = [r for r in rows[run] if r["method"] == method]
            coverage, set_size, hit = (np.mean([r[key] for r in mine])
                                       for key in ("coverage", "set_size", "singleton_hit"))
            label = method if method.startswith(("APS", "1-p", "DAPS", "SNAPS")) else f"{method} [{run}]"
            print(f"    {label:<46} coverage {coverage:.3f}   set size {set_size:.2f}   "
                  f"singleton hit {hit:.3f}", flush=True)
