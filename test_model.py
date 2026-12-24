"""Compare the fast alternating solver with direct objective evaluations."""
import unittest

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize

from model import data, fit, score


def unit(x, fallback=None):
    length = np.linalg.norm(x)
    return x / length if length else fallback


def direct(views, walk, graph, start, k, seed, tau, mass, reward):
    """Small dense reference calculation. Recompute all weights for every trial."""
    y = start.copy()
    n = len(y)
    idx = np.arange(n)
    rng = np.random.default_rng(seed)
    alpha = [(1 - mass) / len(views)] * len(views) + [mass]
    history = []

    def weights(labels):
        same = labels[:, None] == labels[None, :]
        support = (graph * same).sum(axis=1)
        return (tau + support) / (tau + (same.sum(axis=1) - 1) / (n - 1))

    for iteration in range(61):
        w = weights(y)
        energy = np.zeros((n, k))
        for a, x in zip(alpha, views + [walk]):
            g = unit(x.sum(axis=0))
            centers = np.vstack([unit(w[y == c] @ x[y == c], g) for c in range(k)])
            energy += a * (x @ (centers - g).T + reward * (1 - x @ g)[:, None])

        def objective(labels):
            return weights(labels) @ energy[idx, labels]

        history.append(-objective(y))
        if iteration == 60:
            break
        moved = False
        for i in rng.permutation(n):
            old = y[i]
            if np.count_nonzero(y == old) == 1:
                continue
            best = old
            high = objective(y) + 1e-10
            for dest in range(k):
                if dest == old:
                    continue
                trial = y.copy()
                trial[i] = dest
                value = objective(trial)
                if value > high:
                    high, best = value, dest
            if best != old:
                moved = True
                y[i] = best
        if not moved:
            break
    return y, history


class SolverTests(unittest.TestCase):
    def test_direct_objective(self):
        for seed in range(12):
            rng = np.random.default_rng(seed)
            n, k = 13, 3
            graph = rng.random((n, n))
            np.fill_diagonal(graph, 0)
            graph[graph < 0.45] = 0
            graph[np.arange(n), (np.arange(n) + 1) % n] = 1
            graph /= graph.sum(axis=1, keepdims=True)
            walk = np.sqrt(graph @ graph)
            views = [normalize(rng.random((n, d))) for d in (4, 6)]
            start = np.array([0, 1, 1] + [2] * (n - 3))
            views[0][0] = 0  # singleton with zero basis numerator in view 1
            for tau in (0.25, 0.5, 1.0):
                for mass, reward in ((0.5, 0.1), (0.0, 0.0), (1.0, 0.1)):
                    with self.subTest(seed=seed, tau=tau, mass=mass, reward=reward):
                        ref, costs = direct(views, walk, graph, start, k, seed, tau, mass, reward)
                        y, hist = fit(views, csr_matrix(walk), csr_matrix(graph), start,
                                      k, "full", seed, tau=tau, mass=mass, reward=reward)
                        np.testing.assert_array_equal(y, ref)
                        np.testing.assert_allclose(hist, costs, rtol=0, atol=1e-10)
                        self.assertTrue(np.all(np.diff(hist) <= 1e-10))
                        self.assertEqual(len(set(y)), k)

    def test_no_gain_keeps_assignment(self):
        y = np.array([0, 1, 1, 1, 1])
        graph = (np.ones((5, 5)) - np.eye(5)) / 4
        x = np.ones((5, 1))
        result, hist = fit([x], csr_matrix(x), csr_matrix(graph), y, 2, "full", 0)
        np.testing.assert_array_equal(result, y)
        self.assertEqual(len(hist), 1)
        self.assertEqual(score(y, 1 - y)[0], 100)

    def test_graph_and_signed_features(self):
        v = np.arange(40, dtype=float).reshape(10, 4) - 20
        X, R, P, _, T = data([v, v[::-1]], 2)
        self.assertTrue(np.all(X[0] >= 0))
        np.testing.assert_allclose(P.diagonal(), 0)
        np.testing.assert_allclose(P.sum(axis=1), 1)
        np.testing.assert_allclose(R.toarray() ** 2, T.toarray() @ T.toarray())

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            data([np.ones((8, 2)), np.ones((7, 3))], 2)
        with self.assertRaises(ValueError):
            data([np.zeros((8, 2))], 2)
        X, R, P, _, _ = data([np.eye(8)], 2)
        with self.assertRaises(ValueError):
            fit(X, R, P, np.zeros(8, dtype=int), 2, "full", 2)
        with self.assertRaises(ValueError):
            fit(X, R, P, np.arange(8) % 2, 2, "full", 2, tau=0)


if __name__ == "__main__":
    unittest.main()
