"""Group B (#31, task 7): ensembles of K random CNNs, and how their variability shrinks with K.

From the round-to-nearest runs of group A (w000_rn ... w029_rn), for each K (default: every
K from 1 to the number of seeds) and up to R draws of K distinct weight seeds (fixed RNG; when
fewer than R distinct sets of K seeds exist, all of them are used), the K CNNs are combined:
  features     average the K CNNs' participant features, then one probe
  average      average the K per-seed probe outputs P(high BDI) (soft voting)
  vote         majority vote of the K per-seed predicted classes (one model per seed); the
               score is the share of seeds voting high, ties (even K) go to the average P
Same probe and fixed CV split as everywhere else.

Writes <out>/predictions.csv.gz (tidy: participant x model x condition x K x draw x kind),
<out>/summary.csv (per model x condition x kind x K: AUC mean and SD over draws, median
per-participant SD of the score over draws, flip rate) and <out>/ensemble_curve.png
(AUC and median SD against K).

    python scripts/seed_ensembles.py --config configs/paper.yaml --features results/paper/gpu_features \\
        --out results/paper/B7 --draws 50
"""

import argparse
import itertools
import math
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from untrained_eeg.cli import seed_range
from untrained_eeg.data import load_config, load_participants
from untrained_eeg.models import MODELS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_runs import THRESHOLD, participant_features, probe  # noqa: E402

KINDS = ("features", "average", "vote")


def seed_draws(seeds, k, n_draws, rng):
    """Up to n_draws distinct sets of k seeds: all of them if there are few, else random ones."""
    if math.comb(len(seeds), k) <= n_draws:
        return [np.array(c) for c in itertools.combinations(seeds, k)]
    draws = set()
    while len(draws) < n_draws:
        draws.add(tuple(sorted(rng.choice(seeds, size=k, replace=False))))
    return [np.array(d) for d in sorted(draws)]


def vote(probs):
    """Majority vote of per-seed classes. Score = share voting high; ties go to the mean P."""
    share = (probs > THRESHOLD).mean(axis=0)
    tie = share == 0.5
    share[tie] = np.where(probs[:, tie].mean(axis=0) > THRESHOLD, 0.5 + 1e-9, 0.5)
    return share


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--config", default=None)
parser.add_argument("--features", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--weight-seeds", type=seed_range, default=list(range(30)))
parser.add_argument("--k", type=int, nargs="+", default=None, help="default: 1 .. number of seeds")
parser.add_argument("--draws", type=int, default=50)
parser.add_argument("--models", nargs="+", choices=MODELS, default=None)
args = parser.parse_args()

cfg = load_config(args.config) if args.config else load_config()
labels = load_participants(cfg).set_index("participant_id")["label"]
ks = args.k or list(range(1, len(args.weight_seeds) + 1))
rng = np.random.default_rng(0)
rows, summary = [], []
for model in args.models or cfg["models"]:
    for condition in cfg["conditions"]:
        feats = {}  # seed -> (n_participants, n_features)
        for w in args.weight_seeds:
            f = participant_features(np.load(Path(args.features) / model / f"w{w:03d}_rn.npz"), condition)
            pids = [p for p in labels.index if p in f]
            feats[w] = np.stack([f[p] for p in pids])
        y = labels[pids].to_numpy()
        single = {w: probe(X, y, cfg["cv_seed"], cfg["cv_folds"]) for w, X in feats.items()}
        for k in ks:
            draws = seed_draws(args.weight_seeds, k, args.draws, rng)
            for kind in KINDS:
                scores = []
                for d in draws:
                    if kind == "features":
                        s = probe(np.mean([feats[w] for w in d], axis=0), y, cfg["cv_seed"], cfg["cv_folds"])
                    elif kind == "average":
                        s = np.mean([single[w] for w in d], axis=0)
                    else:
                        s = vote(np.array([single[w] for w in d]))
                    scores.append(s)
                scores = np.array(scores)  # draws x participants
                for i, (d, s) in enumerate(zip(draws, scores)):
                    rows.append(pd.DataFrame(dict(model=model, condition=condition, kind=kind, k=k, draw=i,
                                                  seeds=" ".join(map(str, d)), participant_id=pids,
                                                  label=y, score=s)))
                aucs = np.array([roc_auc_score(y, s) for s in scores])
                pred = scores > THRESHOLD
                one = len(draws) == 1  # K = all seeds: a single ensemble, no spread
                summary.append(dict(model=model, condition=condition, kind=kind, k=k, draws=len(draws),
                                    auc_mean=aucs.mean(), auc_sd=np.nan if one else aucs.std(ddof=1),
                                    median_score_sd=np.nan if one else np.median(scores.std(axis=0, ddof=1)),
                                    flip_rate=(pred.any(axis=0) & ~pred.all(axis=0)).mean()))
                s = summary[-1]
                print(f"{model:8s} {condition:6s} {kind:8s} K={k:2d} ({len(draws):2d} draws): "
                      f"AUC {s['auc_mean']:.3f} ± {s['auc_sd']:.3f}, median score sd {s['median_score_sd']:.3f}, "
                      f"flips {s['flip_rate']:.1%}", flush=True)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
pd.concat(rows).to_csv(out / "predictions.csv.gz", index=False, float_format="%.10g")
summary = pd.DataFrame(summary)
summary.to_csv(out / "summary.csv", index=False, float_format="%.6g")

# Curve: AUC (top) and median per-participant score SD (bottom) against K, one column per
# model x condition, one line per way of combining the K CNNs.
pairs = list(summary.groupby(["model", "condition"], sort=False).groups)
fig, axes = plt.subplots(2, len(pairs), figsize=(3.2 * len(pairs), 5.6), sharex=True, squeeze=False)
colors = {"features": "#1b6e8a", "average": "#c9731b", "vote": "#6a51a3"}
for j, (model, condition) in enumerate(pairs):
    g = summary[(summary.model == model) & (summary.condition == condition)]
    for kind, gk in g.groupby("kind"):
        axes[0, j].plot(gk.k, gk.auc_mean, color=colors[kind], label=kind)
        axes[0, j].fill_between(gk.k, gk.auc_mean - gk.auc_sd, gk.auc_mean + gk.auc_sd,
                                color=colors[kind], alpha=0.15, lw=0)
        axes[1, j].plot(gk.k, gk.median_score_sd, color=colors[kind])
    axes[0, j].axhline(0.5, color="grey", ls="--", lw=0.8)
    axes[0, j].set_title(f"{model} · {condition}", fontsize=9)
    axes[1, j].set_yscale("log")
    axes[1, j].set_xlabel("K (CNNs in the ensemble)")
axes[0, 0].set_ylabel("AUC (mean ± SD over draws)")
axes[1, 0].set_ylabel("median per-participant SD")
axes[0, 0].legend(fontsize=8)
fig.tight_layout()
fig.savefig(out / "ensemble_curve.png", dpi=200)
print(f"wrote {out}")
