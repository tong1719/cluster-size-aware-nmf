"""Run one or more spectral initializations on the listed MAT inputs."""
import argparse
import csv
import hashlib
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.io import loadmat
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from model import data, fit, score, unpack_label, unpack_views


with Path(__file__).with_name("inputs.csv").open(encoding="utf8") as stream:
    INPUTS = {row["dataset"]: row for row in csv.DictReader(stream)}

METHODS = {
    "full": "Proposed",
    "pooled": "Uncorrected",
    "unweighted": "Uniform",
    "add": "Additive",
    "original": "Feature only",
    "walk": "Walk only",
}


def prepare(key, path):
    """Check the exact file, then use the recorded orientation and view order."""
    spec = INPUTS[key]
    if hashlib.sha256(path.read_bytes()).hexdigest() != spec["sha256"]:
        raise ValueError(f"File differs from inputs.csv for {key}: {path}")
    n, k = int(spec["n"]), int(spec["classes"])
    raw = loadmat(path)
    blocks = unpack_views(raw)
    views = []
    for j in map(int, spec["columns_1_based"].split()):
        x = blocks[j - 1]
        views.append(np.asarray(x if len(x) == n else x.T, float))
    if [x.shape for x in views] != [(n, int(d)) for d in spec["dimensions"].split()]:
        raise ValueError(f"Unexpected view shapes for {key}")
    return raw, k, data(views, k)


def runs(key, path, seeds, variants, tau):
    """Use one starting partition per seed for all requested variants."""
    with threadpool_limits(limits=1):
        raw, k, (X, R, P, Z, _) = prepare(key, path)
        for seed in seeds:
            start = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
            for variant in variants:
                labels, costs = fit(X, R, P, start, k, variant, seed, tau=tau)
                metrics = score(unpack_label(raw, len(labels)), labels)
                yield [key, seed, METHODS[variant], tau, *metrics, -costs[-1]], costs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=[*INPUTS, "all"])
    parser.add_argument("path", type=Path, help="MAT file or folder with files named as in inputs.csv")
    parser.add_argument("--seed", type=int, default=601, help="First seed")
    parser.add_argument("--repeat", type=int, default=1, help="Number of consecutive seeds")
    parser.add_argument("--tau", type=float, default=0.5)
    parser.add_argument("--variant", choices=[*METHODS, "panel"], default="full",
                        help="panel runs all ablations on the 21 main datasets")
    parser.add_argument("--output", type=Path, help="Write a new CSV with per-run scores")
    args = parser.parse_args()
    if args.repeat < 1 or not 0 <= args.seed <= 2**32 - args.repeat:
        parser.error("Expected a positive count and seeds in the uint32 range")
    if not np.isfinite(args.tau) or args.tau <= 0:
        parser.error("tau must be finite and positive")
    if args.dataset == "all" and not args.path.is_dir():
        parser.error("all requires an input directory")
    keys = list(INPUTS) if args.dataset == "all" else [args.dataset]
    seeds = range(args.seed, args.seed + args.repeat)
    stream = args.output.open("x", newline="", encoding="utf8") if args.output else None
    try:
        if stream:
            writer = csv.writer(stream)
            writer.writerow(["dataset", "seed", "method", "tau", "ACC", "NMI", "ARI", "J"])
        for key in keys:
            path = args.path / INPUTS[key]["file"] if args.path.is_dir() else args.path
            variants = [args.variant]
            if args.variant == "panel":
                variants = ["full"] if INPUTS[key]["group"] == "Table 2 only" else list(METHODS)
            values = {METHODS[v]: [] for v in variants}
            for row, _ in runs(key, path, seeds, variants, args.tau):
                if stream:
                    writer.writerow(row)
                values[row[2]].append(row[4:7])
            for name, scores in values.items():
                acc, nmi, ari = np.mean(scores, axis=0)
                print(f"{key} {name} ({len(scores)} runs) "
                      f"ACC {acc:.4f}  NMI {nmi:.4f}  ARI {ari:.4f} (%)", flush=True)
    finally:
        if stream:
            stream.close()


if __name__ == "__main__":
    main()
