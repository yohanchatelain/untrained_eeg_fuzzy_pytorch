"""Phase 1, step 2: probe every instance's features on a dataset's tasks.

Tasks and probe: src/untrained_eeg/tasks.py (per dataset; ds003478 by default).

Every instance (seed or checkpoint) is probed with the config's CV split. The first
instance of each extractor is also probed with --cv-seeds, the CV-split variability.

Reads results/phase1/<dataset>/features (phase1_features.py). Writes, next to it:
  metrics.csv            extractor, group, instance, task, cv_seed, n, auc, balanced_accuracy,
                         and for within-subject tasks (motor imagery) auc_subject_mean / _sd, the
                         per-subject AUC over subjects (auc pools all subjects' trials)
  predictions.csv.gz     out-of-fold P(class 1) per sample (prob_<k> per class for a
                         multi-class task), for the ensembles of phase 2
  probe_parts/           the same, one pair of files per extractor, written as each extractor
                         finishes; a rerun reuses an extractor's part while it is newer than the
                         extractor's features and was made with the same CV settings

Probes run in parallel (--workers, default $SLURM_CPUS_PER_TASK): the first instance's
(task, CV split) probes share its features with the workers; each other instance is one job
that loads its own features. Set OMP_NUM_THREADS=1 so the workers do not oversubscribe.
Results do not depend on --workers.

    python scripts/phase1_probe.py                                   # ds003478
    python scripts/phase1_probe.py --config configs/ds004504.yaml
    python scripts/phase1_probe.py --config configs/lee2019_mi.yaml --extractors eegpt,bendr  # parts only
"""

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from untrained_eeg.data import load_config
from untrained_eeg.tasks import WITHIN_SUBJECT, probe, subject_auc, task_data, task_labels, task_names


def seed_range(text):
    a, _, b = text.partition("-")
    return list(range(int(a), int(b or a) + 1))


def probe_one(X, y, groups, ids, task, cv_seed, folds, meta):
    """One probe: its metrics row and its out-of-fold predictions."""
    prob, auc, bacc = probe(X, y, groups, task, cv_seed, folds)
    # within-subject tasks: also the per-subject AUC (mean, SD over subjects)
    subj = subject_auc(y, prob, groups) if task in WITHIN_SUBJECT else (np.nan, np.nan)
    row = dict(extractor=meta["extractor"], group=meta["group"], instance=meta["instance"],
               task=task, cv_seed=cv_seed, n=len(y), auc=auc, balanced_accuracy=bacc,
               auc_subject_mean=subj[0], auc_subject_sd=subj[1])
    # P(class 1), or one column prob_<k> per class for a multi-class task
    cols = {"prob": prob} if prob.ndim == 1 else {f"prob_{k}": prob[:, k] for k in range(prob.shape[1])}
    pred = pd.DataFrame(dict(extractor=meta["extractor"], instance=meta["instance"], task=task,
                             cv_seed=cv_seed, sample=ids, label=y, **cols))
    return [(row, pred)]


def probe_file(path, extractor, tasks, labels, cv_seed, folds):
    """Every task of one instance (not the first), with the config's CV split."""
    f = np.load(path)
    meta = dict(extractor=extractor, group=str(f["group"]), instance=path.stem)
    out = []
    for task in tasks:
        X, y, groups, ids = task_data(f["feats"], f["cond"], f["participant_id"], task, labels)
        out += probe_one(X, y, groups, ids, task, cv_seed, folds, meta)
    return out


def shared(X, tmp):
    """X as a read-only memmap: the workers map one file instead of receiving copies."""
    path = Path(tmp) / f"X{len(os.listdir(tmp))}.npy"
    np.save(path, X)
    return np.load(path, mmap_mode="r")


parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--config", default=None)
parser.add_argument("--cv-seeds", type=seed_range, default=list(range(30)),
                    help="CV splits for the first instance of each extractor, e.g. 0-29")
parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
parser.add_argument("--extractors", default=None,
                    help="comma-separated: probe only these, write their parts but not the combined files")
args = parser.parse_args()

cfg = load_config(args.config) if args.config else load_config()
if "cv_split_seeds" in cfg:  # a dataset whose probes are slow (sleep staging) uses fewer
    args.cv_seeds = args.cv_seeds[: cfg["cv_split_seeds"]]
if cfg["cv_seed"] not in args.cv_seeds:  # the first instance also needs the fixed split
    args.cv_seeds = [cfg["cv_seed"], *args.cv_seeds]
root = Path(cfg["results_dir"]) / "phase1" / cfg["openneuro"]["id"]
parts = root / "probe_parts"
parts.mkdir(exist_ok=True)
labels = task_labels(cfg)
tasks = task_names(cfg)
only = set(args.extractors.split(",")) if args.extractors else None

ext_dirs = sorted(p for p in (root / "features").iterdir() if p.is_dir() and (only is None or p.name in only))
if only is not None and (missing := only - {p.name for p in ext_dirs}):
    sys.exit(f"no features for {sorted(missing)}")
all_metrics, all_preds = [], []
for ext_dir in ext_dirs:
    paths = sorted(ext_dir.glob("*.npz"))
    settings = dict(cv_folds=cfg["cv_folds"], cv_seed=cfg["cv_seed"], cv_seeds=args.cv_seeds,
                    tasks=tasks, instances=[p.stem for p in paths])
    m_part, p_part, s_part = (parts / f"{ext_dir.name}.{s}" for s in ("metrics.csv", "predictions.csv.gz", "json"))
    newest = max(p.stat().st_mtime for p in paths)
    if (all(p.exists() for p in (m_part, p_part, s_part)) and json.loads(s_part.read_text()) == settings
            and min(p.stat().st_mtime for p in (m_part, p_part, s_part)) > newest):
        m, preds = pd.read_csv(m_part), pd.read_csv(p_part)
        print(f"{ext_dir.name:18s} reused {m_part}", flush=True)
    else:
        f = np.load(paths[0])
        meta = dict(extractor=ext_dir.name, group=str(f["group"]), instance=paths[0].stem)
        jobs, tmp = [], tempfile.TemporaryDirectory(dir=os.environ.get("SLURM_TMPDIR"))
        for task in tasks:  # first instance: every CV split; its features go to the workers once (memmap)
            X, y, groups, ids = task_data(f["feats"], f["cond"], f["participant_id"], task, labels)
            X = shared(X, tmp.name)
            jobs += [delayed(probe_one)(X, y, groups, ids, task, s, cfg["cv_folds"], meta) for s in args.cv_seeds]
        jobs += [delayed(probe_file)(p, ext_dir.name, tasks, labels, cfg["cv_seed"], cfg["cv_folds"])
                 for p in paths[1:]]  # one job per other instance
        out = [r for res in Parallel(n_jobs=args.workers)(jobs) for r in res]
        del f, X, jobs
        tmp.cleanup()
        m = pd.DataFrame([r for r, _ in out])
        preds = pd.concat([p for _, p in out])
        for df, dest in ((m, m_part), (preds, p_part)):  # write, then rename: no half-written part
            staging = dest.with_name(dest.name + ".tmp")
            df.to_csv(staging, index=False, float_format="%.6g", compression="gzip" if dest.suffix == ".gz" else None)
            staging.replace(dest)
        s_part.write_text(json.dumps(settings))
    fixed = m[m.cv_seed == cfg["cv_seed"]]
    for task, g in fixed.groupby("task"):
        print(f"{ext_dir.name:18s} {task:10s} {len(g):3d} instances: AUC {g.auc.mean():.3f} ± {g.auc.std():.3f}",
              flush=True)
    all_metrics.append(m)
    all_preds.append(preds)

if only is None:
    pd.concat(all_metrics).to_csv(root / "metrics.csv", index=False, float_format="%.6g")
    pd.concat(all_preds).to_csv(root / "predictions.csv.gz", index=False, float_format="%.6g")
    print(f"wrote {root / 'metrics.csv'}")
