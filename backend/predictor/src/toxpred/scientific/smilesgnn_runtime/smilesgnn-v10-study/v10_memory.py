"""Descriptor-free hERG prototype: independent GP2 memory + unmodified SMILESGNN.

GP2 is a sum of two exact 2-D graph kernels. No RDKit descriptor table, RF,
test-batch normalization, fold id or label is needed by predict(). This is a
hybrid, not a new standalone neural checkpoint. All reference molecules need
to be represented in the fitted index. Input format: v7 node and edge arrays.
"""
from collections import Counter
from dataclasses import dataclass
import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import shortest_path


def features(nodes, edges, n):
    n = int(n)
    if n < 1 or n > len(nodes) or nodes.shape[1] != 10 or edges.shape[1] != 4:
        raise ValueError("Expected a nonempty graph in v7 format")
    nb = [[] for _ in range(n)]
    bonds = np.zeros((n, n))
    for a, b, t, direction in edges.tolist():
        if a == -1:
            break
        if not (0 <= a < n and 0 <= b < n):
            raise ValueError("Invalid edge")
        nb[a].append((b, (t, direction)))
        nb[b].append((a, (t, direction)))
        bonds[a, b] = bonds[b, a] = 1
    colors = list(map(tuple, nodes[:n].tolist()))
    local = Counter()
    for depth in range(3):
        if depth:
            colors = [(colors[i], tuple(sorted((attr, colors[j]) for j, attr in adj)))
                      for i, adj in enumerate(nb)]
        local.update((depth, col) for col in colors)
    types = list(map(tuple, nodes[:n, [0, 2, 3, 4, 5, 6, 7]].tolist()))
    d = shortest_path(bonds, method="FW", directed=False, unweighted=True)
    i, j = np.where(np.triu(np.isfinite(d), k=1))
    dist = np.minimum(20, d[i, j]).astype(int)
    pairs = Counter()
    for u, v, r in zip(i.tolist(), j.tolist(), dist.tolist()):
        a, b = types[u], types[v]
        pairs[(a, b, r) if a < b else (b, a, r)] += 1
    return local, pairs


@dataclass
class Block:
    x: sparse.csr_matrix
    norm2: np.ndarray

    def rows(self, ix):
        return Block(self.x[ix], self.norm2[ix])


def _tensor_to_numpy(x):
    return x.detach().cpu().numpy() if hasattr(x, "detach") else np.asarray(x)


def encode(graphs, vocab=None):
    """Exact feature equality. Unseen keys contribute to norm, not cross products."""
    fit = vocab is None
    if fit:
        vocab = ({}, {})
    indices, data, indptr, norms = [[], []], [[], []], [[0], [0]], [[], []]
    for graph in graphs:
        for h, counts in enumerate(features(*graph)):
            index = vocab[h]
            values = np.log1p(np.fromiter(counts.values(), dtype=float))
            norms[h].append(float(values @ values))
            for key, val in zip(counts, values):
                k = index.setdefault(key, len(index)) if fit else index.get(key)
                if k is not None:
                    indices[h].append(k)
                    data[h].append(val)
            indptr[h].append(len(data[h]))
    blocks = []
    for h in range(2):
        m = sparse.csr_matrix((np.asarray(data[h], float), np.asarray(indices[h], np.int32),
                               np.asarray(indptr[h], np.int32)), shape=(len(norms[h]), len(vocab[h])))
        m.sort_indices()
        blocks.append(Block(m, np.asarray(norms[h])))
    return vocab, blocks


def kernel(left, right, batch=384):
    """K_G + K_P. Mean-kernel ridge λ=1 is sum-kernel ridge λ=2."""
    if len(left) != 2 or len(right) != 2:
        raise ValueError("Expected local and pair features")
    ans = np.zeros((len(left[0].norm2), len(right[0].norm2)))
    for a, b in zip(left, right):
        rt = b.x.T.tocsr()
        for i in range(0, len(ans), batch):
            ix = slice(i, i+batch)
            dot = (a.x[ix] @ rt).toarray()
            den = a.norm2[ix, None] + b.norm2[None, :] - dot
            ans[ix] += np.divide(dot, den, out=np.zeros_like(dot), where=den > 0)
    return ans


def fit_coeff(k, y):
    y = np.asarray(y, dtype=float).reshape(-1)
    if k.shape != (len(y), len(y)) or set(y) != {0., 1.}:
        raise ValueError("This head requires observed binary hERG labels from the fit set")
    mu = y.mean()
    gram = np.array(k, order="F", copy=True)
    gram[np.diag_indices_from(gram)] += 2.
    factor = linalg.cho_factor(gram, lower=True, overwrite_a=True, check_finite=False)
    alpha = linalg.cho_solve(factor, y-mu)
    return mu, alpha


@dataclass
class GraphMemory:
    vocab: tuple
    reference: list
    mean: float
    alpha: np.ndarray

    @classmethod
    def fit(cls, graphs, y):
        """Fit only on the supplied training graphs and labels."""
        vocab, reference = encode(graphs)
        mu, alpha = fit_coeff(kernel(reference, reference), y)
        return cls(vocab, reference, mu, alpha)

    def predict(self, graphs):
        _, q = encode(graphs, self.vocab)
        return self.mean + kernel(q, self.reference) @ self.alpha

    def combine(self, graphs, neural_scores):
        a = np.asarray(neural_scores, dtype=float).reshape(-1)
        k = self.predict(graphs)
        if a.shape != k.shape or not np.isfinite(a).all() or not np.logical_and(a >= 0, a <= 1).all():
            raise ValueError("One finite network probability per molecule required")
        return (a+k)/2

    def score_batch(self, b, networks):
        """Canonical view. Pass fitted v7 P1d models in eval mode on the same device as b.

        Returns ordering scores, not calibrated probabilities. No adaptive gate.
        """
        import torch
        nets = list(networks)
        if not nets or any(net.training for net in nets):
            raise ValueError("Require fitted networks in eval() mode")
        with torch.inference_mode():
            view = torch.zeros(len(b["n"]), dtype=torch.long, device=b["n"].device)
            probs = torch.stack([net(b, view).sigmoid() for net in nets])
            if probs.shape != (len(nets), len(view), 1):
                raise ValueError("Expected a binary network")
            p = _tensor_to_numpy(probs.mean(0)[:, 0])
        graphs = zip(*(_tensor_to_numpy(b[k]) for k in ("nodes", "edges", "n")))
        return self.combine(graphs, p)


def output_prior(weight, omega):
    """Optional Tox21 research control. weight is tasks x features, not its transpose.

    Add rho * output_prior(W, omega_train) to the masked loss. Compare Omega=I
    at the same rho. Not used for the measured masked ICM or C8+GP2 results.
    """
    import torch
    mat = torch.as_tensor(omega, device=weight.device, dtype=weight.dtype)
    if weight.ndim != 2 or mat.shape != (weight.shape[0], weight.shape[0]):
        raise ValueError("Shape mismatch: W must be task-major")
    if not torch.allclose(mat, mat.T):
        raise ValueError("Task correlation must be symmetric")
    l = torch.linalg.cholesky(mat)
    return torch.linalg.solve_triangular(l, weight, upper=False).square().mean()
