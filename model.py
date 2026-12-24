"""Nonnegative matrix factorization with cluster-size-aware sample weighting."""

import numpy as np
from sklearn.preprocessing import normalize
from scipy.sparse import csr_matrix, diags, issparse
from scipy.sparse.linalg import eigsh
from numba import njit
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from sklearn.metrics.cluster import contingency_matrix
from scipy.optimize import linear_sum_assignment


def unpack_views(data):
    """Read a MAT cell array or a single matrix in the original view order."""
    for key in ('X', 'fea', 'feas', 'data'):
        if key not in data:
            continue
        obj = data[key]
        if isinstance(obj, np.ndarray) and obj.dtype == object:
            return [x.toarray() if issparse(x) else np.asarray(x) for x in obj.flat]
        if issparse(obj):
            return [obj.toarray()]
        if isinstance(obj, np.ndarray) and obj.ndim == 2:
            return [obj]
    return []


def unpack_label(data, n):
    """Return ground truth for evaluation only."""
    for key in ('Y', 'y', 'gt', 'gnd', 'truelabel'):
        if key not in data:
            continue
        obj = data[key]
        if isinstance(obj, np.ndarray) and obj.dtype == object:
            obj = next(iter(obj.flat))
        y = np.asarray(obj).reshape(-1)
        if y.size == n:
            return y
    return None


def ranks(views):
    """Rank neighbors by cosine similarity. Break ties with a shared permutation."""
    n = len(views[0])
    if n < 2:
        raise ValueError("At least two samples are needed.")
    k = int(np.ceil(np.log2(n) / 2))
    order = np.random.default_rng(527).permutation(n)
    tab = []
    top = []
    for a in views:
        z = normalize(a[order])
        g = z @ z.T
        np.fill_diagonal(g, -np.inf)
        ind = np.argsort(-g, axis=1, kind='stable')
        t = np.empty((n, n), dtype=np.uint16 if n <= 65536 else np.uint32)
        t[order[:, None], order[ind]] = np.arange(n)
        tab.append(t)
        c = np.empty((n, k), dtype=int)
        c[order] = order[ind[:, :k]]
        top.append(c)
    i = np.tile(np.repeat(np.arange(n), k), len(views))
    j = np.array(top).ravel()
    v = np.repeat(np.arange(len(views)), n * k)
    m = 1.0 - np.eye(len(views))[v]
    loss = -np.log((np.column_stack([t[i, j] for t in tab]) + 0.5) / (n - 1)) * m
    h = np.exp(m.sum(1) * np.log(0.5) + 0.5 * loss.sum(1))
    return (i, j, m, loss, h / (h + 0.25))


def embedding(i, j, x, n, k):
    """Return the row-normalized spectral embedding and the transition matrix."""
    G = csr_matrix((x.astype(float), (i, j)), shape=(n, n))
    G = G + G.T
    d = G.sum(1).A1
    D = diags(d ** (-0.5))
    (_, z) = eigsh(D @ G @ D, k=k, which='LA', tol=1e-08, v0=np.random.default_rng(21).normal(size=n))
    return (normalize(z), diags(1 / d) @ G)


def profile(T):
    """Square roots of two-step transition probabilities, stored sparsely."""
    R = (T @ T).tocsr()
    R.data = np.sqrt(R.data)
    assert np.allclose(R.multiply(R).sum(1).A1, 1)
    return R


def global_cos(x):
    """Cosine similarity to the global center of one view."""
    g = normalize(np.asarray(x.sum(0)).reshape(1, -1))[0]
    return x @ g


@njit(cache=False)
def sweep(y, sizes, cluster_sum, F, E, q, incoming, out_nodes, out_ptr, out_weights,
          in_nodes, in_ptr, in_weights, order, pooled, tau):
    """Update nonempty clusters in place, keeping all basis matrices fixed."""
    (n, k) = q.shape
    changed = 0
    for i in order:
        old = y[i]
        if sizes[old] < 2:
            continue
        den = 1.0 if pooled else tau + (sizes[old] - 1) / (n - 1)
        den_after_exit = 1.0 if pooled else tau + (sizes[old] - 2) / (n - 1)
        # Removing i also changes the support of samples that selected i.
        removed = E[i, old] * (tau + q[i, old]) + incoming[i, old]
        loss = (cluster_sum[old] - removed) / den_after_exit - cluster_sum[old] / den - F[i, old]
        target = old
        best = 1e-10
        # Each destination has its own size correction after insertion.
        for dest in range(k):
            if dest == old:
                continue
            extra = E[i, dest] * (tau + q[i, dest]) + incoming[i, dest]
            den = 1.0 if pooled else tau + (sizes[dest] - 1) / (n - 1)
            den_after_entry = 1.0 if pooled else tau + sizes[dest] / (n - 1)
            gain = loss + (cluster_sum[dest] + extra) / den_after_entry - cluster_sum[dest] / den + F[i, dest]
            if gain > best:
                best = gain
                target = dest
        if target == old:
            continue
        cluster_sum[old] -= removed
        cluster_sum[target] += E[i, target] * (tau + q[i, target]) + incoming[i, target]
        sizes[old] -= 1
        sizes[target] += 1
        # Every sample that chose i gains or loses support.
        for j in range(in_ptr[i], in_ptr[i + 1]):
            q[in_nodes[j], old] -= in_weights[j]
            q[in_nodes[j], target] += in_weights[j]
        # For each neighbor of i, update the contribution from i.
        for j in range(out_ptr[i], out_ptr[i + 1]):
            incoming[out_nodes[j], old] -= out_weights[j] * E[i, old]
            incoming[out_nodes[j], target] += out_weights[j] * E[i, target]
        y[i] = target
        changed += 1
    return changed


def fit(X, R, P, start, k, mode, seed, cap=60, mass=0.5, reward=0.1, tau=0.5):
    """Alternate basis and label updates. Return labels and the history of -J."""
    if mode not in {"full", "pooled", "unweighted", "add", "original", "walk", "shuffle"}:
        raise ValueError("Unknown model variant")
    if not (np.isfinite(tau) and tau > 0 and 0 <= mass <= 1 and np.isfinite(reward) and reward >= 0):
        raise ValueError("Expected tau > 0, 0 <= mass <= 1 and reward >= 0")
    if (start.shape != (P.shape[0],) or not np.issubdtype(start.dtype, np.integer)
            or not np.array_equal(np.unique(start), np.arange(k))):
        raise ValueError("Initial labels must cover all k clusters, numbered from 0")
    if cap < 0:
        raise ValueError("Expected a nonnegative iteration limit")
    rng = np.random.default_rng(seed)
    y = start.astype(np.int64, copy=True)
    n = len(y)
    I = np.arange(n)
    v = len(X)
    if mode == 'shuffle':
        R = R[np.random.default_rng(seed).permutation(n)]
    z = [R] if mode == 'walk' else X if mode == 'original' else X + [R]
    # mass = lambda (walk weight), reward = eta (global-center term).
    alpha = np.full(len(z), 1.0 / len(z))
    if len(z) == v + 1:
        alpha[:-1] = (1 - mass) / v
        alpha[-1] = mass
    s = sum((a * global_cos(x) for (a, x) in zip(alpha, z)))
    m = np.bincount(y, minlength=k)
    Q = P.T.tocsr()
    hist = []
    for it in range(cap + 1):
        Y = np.eye(k)[y]
        q = P @ Y
        w = np.ones(n) if mode in ['unweighted', 'add'] else tau + q[I, y]
        # The cluster denominator cancels in the normalized basis update.
        W = csr_matrix((w, (y, I)), shape=(k, n))
        d = np.zeros((n, k))
        for (a, x) in zip(alpha, z):
            u = W @ x
            b = normalize(u.toarray() if issparse(u) else u)
            bad = ~np.any(b, axis=1)
            if bad.any():
                b[bad] = normalize(np.asarray(x.sum(0)).reshape(1, -1))[0]
            d += a * (x @ b.T)
        d -= s[:, None]
        base_reward = reward * (1 - s)
        F = d if mode in ['unweighted', 'add'] else np.zeros_like(d)
        E = d + base_reward[:, None]
        if mode == 'add':
            E = np.broadcast_to(base_reward[:, None], d.shape).copy()
        if mode == 'unweighted':
            E = np.zeros_like(d)
        # A is the numerator per cluster. The pooled ablation omits H.
        A = np.bincount(y, weights=(tau + q[I, y]) * E[I, y], minlength=k)
        den = 1 if mode == 'pooled' else tau + (m - 1) / (n - 1)
        val = -float((A / den).sum() + F[I, y].sum())
        if not np.isfinite(val) or (hist and val > hist[-1] + 1e-07):
            raise ArithmeticError("Nonfinite objective or decrease in J")
        hist.append(val)
        if it == cap:
            break
        # P is row-stochastic. Column i of P is row i of Q.
        changed = sweep(y, m, A, F, E, q, Q @ (Y * E),
                        P.indices, P.indptr, P.data,
                        Q.indices, Q.indptr, Q.data,
                        rng.permutation(n), mode == 'pooled', tau)
        if not changed:
            break
    return (y, hist)


def score(y, p):
    """ACC (optimal label matching), arithmetic NMI and ARI in percent."""
    t = contingency_matrix(y, p)
    return [100 * t[linear_sum_assignment(-t)].sum() / len(y), 100 * normalized_mutual_info_score(y, p), 100 * adjusted_rand_score(y, p)]


def data(views, k):
    """Build model inputs from aligned sample-by-feature arrays and a cluster count."""
    if not views or not 1 <= k < len(views[0]):
        raise ValueError("Expected at least one view and 1 <= k < n")
    n = len(views[0])
    for view in views:
        if view.ndim != 2 or len(view) != n or not np.isfinite(view).all() or not view.any():
            raise ValueError("Each view must be aligned, finite and not identically zero")
    (i, j, _, _, r) = ranks(views)
    sub = np.split(np.arange(len(i)), len(views))
    P = sum((csr_matrix((np.full(len(b), n / len(b)), (i[b], j[b])), shape=(n, n)) for b in sub)) / len(views)
    (Z, T) = embedding(i, j, r, n, k)
    X = []
    for v in views:
        a = normalize(v if v.min() >= 0 else np.hstack([np.maximum(v, 0), np.maximum(-v, 0)]))
        X.append(csr_matrix(a) if np.count_nonzero(a) < a.size * 0.08 else a)
    return (X, profile(T), P, Z, T)
