"""Item-to-item collaborative filtering with shrunk cosine.

sim(i, j) = c(i,j) / sqrt(c(i,i) c(j,j)) * c(i,j) / (c(i,j) + shrinkage)

where c are co-like counts from the binary A-window like matrix. The diagonal is
zeroed, items with no likes get no neighbours, and each item keeps its top-N positive
neighbours. Similarities are built block by block so memory stays bounded.
A candidate's score is its mean similarity over the viewer's liked items.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse

from reelshift.baselines.base import Recommender
from reelshift.data.catalog import Catalog


def like_matrix(catalog: Catalog, user, item, positive_mask) -> sparse.csr_matrix:
    """Binary users x items matrix of positive (latest) A ratings, catalog items only."""
    u, i = user[positive_mask], item[positive_mask]
    cols = np.searchsorted(catalog.item_ids, i)
    ok = (cols < catalog.n_items) & (catalog.item_ids[np.minimum(cols, catalog.n_items - 1)] == i)
    uniq_users, rows = np.unique(u[ok], return_inverse=True)
    X = sparse.csr_matrix((np.ones(rows.size), (rows, cols[ok])),
                          shape=(uniq_users.size, catalog.n_items))
    X.data[:] = 1.0  # duplicates collapse to binary
    return X


def shrunk_cosine_topn(X: sparse.csr_matrix, neighbors: int, shrinkage: float,
                       block_size: int = 512) -> tuple[sparse.csr_matrix, dict]:
    n = X.shape[1]
    XT = X.T.tocsr()
    diag = np.asarray(X.sum(axis=0)).ravel()
    rows, cols, vals = [], [], []
    nnz_before = 0
    for start in range(0, n, block_size):
        end = min(n, start + block_size)
        C = (XT[start:end] @ X).tocoo()
        r, c, v = C.row.astype(np.int64) + start, C.col.astype(np.int64), C.data.astype(float)
        keep = (r != c) & (v > 0)
        r, c, v = r[keep], c[keep], v[keep]
        sim = v / np.sqrt(diag[r] * diag[c]) * (v / (v + shrinkage))
        nnz_before += sim.size
        order = np.lexsort((c, -sim, r))
        r, c, sim = r[order], c[order], sim[order]
        if r.size:
            starts = np.r_[0, np.flatnonzero(r[1:] != r[:-1]) + 1]
            lengths = np.diff(np.r_[starts, r.size])
            rank = np.arange(r.size) - np.repeat(starts, lengths)
            keep = (rank < neighbors) & (sim > 0)
            rows.append(r[keep])
            cols.append(c[keep])
            vals.append(sim[keep])
    if rows:
        r, c, v = np.concatenate(rows), np.concatenate(cols), np.concatenate(vals)
    else:
        r = c = np.zeros(0, dtype=np.int64)
        v = np.zeros(0)
    S = sparse.csr_matrix((v, (r, c)), shape=(n, n))
    stats = {
        "items": n,
        "items_with_no_likes": int((diag == 0).sum()),
        "pairs_before_truncation": int(nnz_before),
        "pairs_after_truncation": int(S.nnz),
        "neighbors_per_item": neighbors,
        "shrinkage": shrinkage,
        "similarity_matrix_bytes": int(S.data.nbytes + S.indices.nbytes + S.indptr.nbytes),
    }
    return S, stats


class ItemCF(Recommender):
    name = "itemcf"

    def __init__(self, catalog: Catalog, X: sparse.csr_matrix, neighbors: int,
                 shrinkage: float, block_size: int = 512):
        super().__init__(catalog)
        self.S, self.stats = shrunk_cosine_topn(X, neighbors, shrinkage, block_size)

    def score(self, liked: np.ndarray, ctx=None) -> np.ndarray:
        if liked.size == 0:
            return np.zeros(self.catalog.n_items)
        return np.asarray(self.S[liked].sum(axis=0)).ravel() / liked.size

    def contributions(self, liked: np.ndarray, j: int) -> list[tuple[int, float]]:
        """Liked items that actually contributed to item j, strongest first."""
        if liked.size == 0:
            return []
        col = np.asarray(self.S[liked][:, [j]].todense()).ravel()
        out = [(int(liked[k]), float(col[k])) for k in np.flatnonzero(col > 0)]
        return sorted(out, key=lambda x: (-x[1], self.catalog.tiebreak[x[0]]))

    def explain(self, liked: np.ndarray, j: int) -> str:
        contrib = self.contributions(liked, j)
        if not contrib:
            return "No co-like signal from your history (backfill)"
        return f"More like {self.catalog.title(contrib[0][0])}"
