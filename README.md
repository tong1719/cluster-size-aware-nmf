# Nonnegative matrix factorization with cluster-size-aware sample weighting for multi-view clustering

**CSAW-NMF** stands for **Cluster-Size-Aware Weighted Nonnegative Matrix Factorization**. This repository implements CSAW-NMF and five ablations for multi-view clustering with spectral initialization.

A sample's weight depends on how many of its neighbors belong to its cluster and how many would be expected given the cluster size. Moving a sample changes both quantities. The solver updates the affected clusters and their neighbors incrementally.

## Quick start

We tested the code with Python 3.9.12 and the versions listed in [requirements.txt](requirements.txt). In a fresh environment, run the following commands from the repository root.

```sh
python -m pip install -r requirements.txt
python test_model.py -v
```

The tests need no downloads after installation. They compare the optimized solver with direct evaluations of the objective on small directed graphs. They also check singleton clusters, tied gains, signed views and invalid inputs.

## Run a benchmark

Download Yale.mat from [Multi-view datasets](https://github.com/ChuanbinZhang/Multi-view-datasets) and supply its local path.

```sh
python run_model.py Yale data/Yale.mat --seed 601
python run_model.py Yale data/Yale.mat --repeat 20 --variant panel --output yale.csv
```

The first command gives the following result in our environment.

```text
Yale Proposed (1 runs) ACC 69.6970  NMI 72.2231  ARI 49.2413 (%)
```

The second command evaluates all six variants from the same spectral start for each seed from 601 through 620. The console shows means, and the CSV records individual runs. Choose a fresh output filename each time. Eigenvectors and partitions can vary across numerical libraries.

[inputs.csv](inputs.csv) lists the source, expected filename, file hash, sample count, cluster count, view order and dimensions for each configuration. Follow the providers' download instructions and terms. The driver checks the file hash before loading any views. The cluster count is specified in advance. Labels are used for evaluation only. ACC uses optimal one-to-one matching, NMI uses arithmetic normalization, and ARI is adjusted for chance. All scores are in percent.

To run the entire spectral panel, place the MAT files in one folder using the filenames in the manifest.

```sh
python run_model.py all data --variant panel --repeat 20 --output spectral_runs.csv
```

The panel comprises six variants on 21 datasets and the proposed method on two additional inputs, Handwritten with five views and LandUse-21. Handwritten and Handwritten5 share the same file. The full command runs 2,560 fits. The pairwise ranking stage requires quadratic memory in the number of samples.

| Variant | Description |
| --- | --- |
| full | CSAW-NMF (default) |
| pooled | Remove the cluster-size denominator |
| unweighted | Use uniform weights without a support term |
| add | Add the support term separately from the reconstruction term |
| original | Retain only the original views in the factorization |
| walk | Retain only the two-step random walk representation in the factorization |

The label `Proposed` in the CSV files and console output refers to CSAW-NMF. This keeps the results compatible with the original experimental records.

## Implementation

In [model.py](model.py), `data` constructs the neighborhood matrix P, the random walk representation R and the spectral embedding Z. For other inputs, pass aligned, finite, real-valued NumPy arrays with samples in rows. Each view must contain at least one nonzero entry.

```python
from sklearn.cluster import KMeans
from model import data, fit

def cluster(views, k, seed=601):
    X, R, P, Z, _ = data(views, k)
    start = KMeans(k, n_init=10, random_state=seed).fit_predict(Z)
    labels, costs = fit(X, R, P, start, k, "full", seed)
    return labels, -costs[-1]
```

The parameter `tau` controls smoothing. The arguments `mass` and `reward` correspond to λ and η in the paper. Defaults are 0.5, 0.5 and 0.1, respectively. The common denominator for members of a cluster cancels when its basis vector is normalized. During reassignment, `sweep` updates the numerator and accounts for the new sizes of both clusters. The optimizer records the negative objective. The CSV reports the maximized objective J.

## Optional checks on archived results

If you have the separate research data archive, extract it and supply the folder containing SHA256.txt and the CSV files.

```sh
python deposit_checks.py path/to/extracted_records
```

This command verifies the archive and calls `verify.py` to recompute summary statistics. The checks for mixed starts, misalignment and imbalance use archived records. The benchmark driver runs the spectral experiments described above. It does not run third-party methods.
