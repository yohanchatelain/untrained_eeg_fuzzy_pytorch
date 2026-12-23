"""Prototype: uncertainty of the model ranking on each binary task, by bootstrap.

Each resample draws participants with replacement (a participant's blocks stay together) and,
for models with several instances, instances with replacement. Models are ranked by their
median-instance AUC or by their ensemble AUC (averaged predictions); the result is each model's
95% rank interval and the share of resamples where it ranks first. Uses the saved out-of-fold
predictions (cv_seed 0), so the probe is not refit: probe variability is left out.

    python scripts/rank_bootstrap.py --resamples 1000
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from untrained_eeg.data import REPO

DATASETS = ["ds003478", "ds004504", "ds002778", "lemon", "bnci2014_001"]  # binary tasks only


def auc(y, p):
    """Rank-based AUC; duplicated samples (bootstrap) get tied average ranks."""
    r = rankdata(p)
    n1 = y.sum()
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1))


def ranking(stat, rng, models, P, y, clusters, n_res):
    """Rank (1 = best) of each model in each resample; stat is 'median' or 'ensemble'."""
    ids = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in ids}
    ranks = np.empty((n_res, len(models)))
    for b in range(n_res):
        idx = np.concatenate([members[c] for c in rng.choice(ids, len(ids))])
        yb = y[idx]
        vals = []
        for m in models:
            inst = P[m][rng.integers(0, len(P[m]), len(P[m]))] if len(P[m]) > 1 else P[m]
            if stat == "median":
                vals.append(np.median([auc(yb, p[idx]) for p in inst]))
            else:
                vals.append(auc(yb, inst.mean(axis=0)[idx]))
        ranks[b] = rankdata(-np.array(vals))
    return ranks


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--resamples", type=int, default=1000)
parser.add_argument("--stat", choices=["median", "ensemble"], default="median")
args = parser.parse_args()
rng = np.random.default_rng(0)
rows = []
for ds in DATASETS:
    pred = pd.read_csv(REPO / "results" / "phase1" / ds / "predictions.csv.gz")
    pred = pred[pred.cv_seed == 0]
    for task, g in pred.groupby("task"):
        wide = g.pivot_table(index="sample", columns=["extractor", "instance"], values="prob")
        y = g.drop_duplicates("sample").set_index("sample").label.loc[wide.index].to_numpy()
        clusters = wide.index.str.split("/").str[0].to_numpy()  # ec_eo: blocks of one participant
        models = sorted(wide.columns.get_level_values(0).unique())
        P = {m: wide[m].to_numpy().T for m in models}  # instances x samples
        observed = [np.median([auc(y, p) for p in P[m]]) if args.stat == "median" else auc(y, P[m].mean(axis=0))
                    for m in models]
        n_res = args.resamples if len(y) < 1000 else args.resamples // 4  # motor imagery: 2,592 trials
        r = ranking(args.stat, rng, models, P, y, clusters, n_res)
        point = rankdata(-np.array(observed))
        for j, m in enumerate(models):
            rows.append(dict(dataset=ds, task=task, extractor=m, auc=observed[j], rank=point[j],
                             rank_lo=np.percentile(r[:, j], 2.5), rank_hi=np.percentile(r[:, j], 97.5),
                             p_first=(r[:, j] == 1).mean()))
        print(f"{ds} {task}: {len(models)} models, {len(np.unique(clusters))} clusters, {n_res} resamples", flush=True)
out = pd.DataFrame(rows).sort_values(["dataset", "task", "rank"])
pd.set_option("display.width", 200)
print(out.to_string(index=False, float_format="%.3f"))
