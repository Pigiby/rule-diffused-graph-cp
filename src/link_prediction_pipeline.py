"""Link prediction user -> artist on Last.fm (MAGNN) as binary classification, with conformal prediction.

Config configs/link_prediction/lastfm.json. Split k (graphs.link_prediction): 70% of the interactions observed (the
graph and training positives of the models), 10% validation, 20% test; validation and test pairs = the positives
and as many uniform random negatives, as in MAGNN. The models (models.link_models: GCN, GAT, HAN, MAGNN, trained as
in MAGNN) give p(link) of every pair; CP (conformal.link_binary) on the test pairs: APS, DAPS, SNAPS and the rules of
the six metapaths (RULE, RULE+H, RULE+S, RULE+H+S; tuned or evi weights; fixed or tuned) at every coverage of
cfg["cp"]["coverages"]; coverage, set size, singleton hit.

SLURM array: task t runs the split t (all the splits outside an array) and writes
<results_dir>/<model>/results_split<t>.csv, one row per (coverage, method).
"""
import csv
import json
import os
import time
from pathlib import Path

import torch

from conformal.link_binary import (EXPERIMENTS, NAMES, PairRules, conformal, diffusing_terms, evidence,
                                   pair_scores)
from graphs.link_prediction import LastFMLinks
from models.link_models import fit

cfg = json.loads(Path(os.environ.get("LP_CONFIG", "configs/link_prediction/lastfm.json")).read_text())
results_dir = Path(cfg["results_dir"])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
task = os.environ.get("SLURM_ARRAY_TASK_ID")
splits = range(cfg["n_splits"]) if task is None else [int(task)]


def save_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


data = LastFMLinks(cfg)
for k in splits:
    t = time.time()
    s = data.split(k)
    R = PairRules(cfg, s)
    u, a = s.test_pairs.numpy()
    y = s.test_y.long()
    print(f"split {k}: observed {s.observed.shape[1]}, validation {s.val_pos.shape[1]}, test {s.test_pos.shape[1]}; "
          f"test pairs {len(y)}; rules kept {' '.join(R.kept)} ({time.time() - t:.0f}s)", flush=True)
    print("  evi: " + "  ".join(f"{n} {e:.3f}" for n, e in R.evi.items()), flush=True)
    for name, m in cfg["models"].items():
        t = time.time()
        emb, perf = fit(name, s, m, device)
        print(f"  {name}: test AUC {perf['auc']:.4f}   AP {perf['ap']:.4f}   ({time.time() - t:.0f}s)", flush=True)
        gen = torch.Generator().manual_seed(s.seed)
        sc = pair_scores(s, emb, u, a, gen)
        dts = diffusing_terms(R, emb, u, a, gen)
        rows = []
        for components, weighting in EXPERIMENTS:
            ev = evidence(R, sc, dts, components, weighting)
            method = NAMES[components] + ("-evi" if weighting == "evi" else "")
            for tuned in ([False, True] if components else [False]):
                for coverage in cfg["cp"]["coverages"]:
                    out = conformal(cfg["cp"], sc, ev, y, components, weighting, tuned, coverage, s.seed)
                    rows.append({"dataset": "lastfm", "model": name, "split": k, "alpha": round(1 - coverage, 4),
                                 "rules_kept": " ".join(R.kept), **perf,
                                 "method": method + ("-tuned" if tuned else ""), **out})
        for coverage in cfg["cp"]["coverages"]:
            alpha = round(1 - coverage, 4)
            print(f"   alpha = {alpha:g}", flush=True)
            for r in rows:
                if r["alpha"] == alpha:
                    print(f"    {r['method']:<22} coverage {r['coverage']:.3f}   set size {r['set_size']:.3f}   "
                          f"singleton hit {r['singleton_hit']:.3f}", flush=True)
        save_rows(results_dir / name / f"results_split{k}.csv", rows)
