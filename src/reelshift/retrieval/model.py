"""PyTorch two-tower retrieval model.

Item tower: 32-d learned movie-ID embedding + 32-d projection of the multi-hot genres,
then an MLP and L2 normalisation to 64-d.

User tower: masked mean of the *same* item input representation over (a) the long history
(up to 50 newest positives) and (b) the recent history (last 5 positives), concatenated with
the mean genre vector of low-rated movies and log counts, then an MLP and L2 normalisation.
There is no learned user ID, so a visitor who picks a few movies can be scored.

Input embeddings are tied: the user tower pools the item tower's ID embedding and genre
projection, while the two MLPs are separate. Index 0 is padding (zero, masked out of every
pool); index 1 is reserved for "unknown" and never used, because non-catalog items are
dropped before encoding.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from reelshift.retrieval.features import OFFSET, PAD, UNK


class TwoTower(nn.Module):
    def __init__(self, genres: np.ndarray, id_dim: int = 32, genre_dim: int = 32,
                 hidden: int = 128, out_dim: int = 64, use_recent: bool = True):
        super().__init__()
        n_items, n_genres = genres.shape
        g = np.zeros((n_items + OFFSET, n_genres), dtype=np.float32)
        g[OFFSET:] = genres
        self.register_buffer("genres", torch.from_numpy(g))
        self.n_items, self.use_recent = n_items, use_recent
        self.id_emb = nn.Embedding(n_items + OFFSET, id_dim, padding_idx=PAD)
        with torch.no_grad():
            self.id_emb.weight[UNK].zero_()
        # No bias: a zero genre vector (pad, or a movie with no genres) projects to zero.
        self.genre_proj = nn.Linear(n_genres, genre_dim, bias=False)
        d_in = id_dim + genre_dim
        self.item_mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(),
                                      nn.Linear(hidden, out_dim))
        user_in = d_in * (2 if use_recent else 1) + n_genres + 2
        self.user_mlp = nn.Sequential(nn.Linear(user_in, hidden), nn.ReLU(),
                                      nn.Linear(hidden, out_dim))

    def item_input(self, ids: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.id_emb(ids), self.genre_proj(self.genres[ids])], dim=-1)

    def item_vec(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.item_mlp(self.item_input(ids)), dim=-1)

    def all_item_vecs(self) -> torch.Tensor:
        return self.item_vec(torch.arange(OFFSET, self.n_items + OFFSET))

    def _pool(self, ids: torch.Tensor) -> torch.Tensor:
        m = (ids != PAD).unsqueeze(-1).float()
        return (self.item_input(ids) * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)

    def user_vec(self, hist, recent, neg_genre, counts) -> torch.Tensor:
        parts = [self._pool(hist)]
        if self.use_recent:
            parts.append(self._pool(recent))
        parts += [neg_genre, counts]
        return F.normalize(self.user_mlp(torch.cat(parts, dim=-1)), dim=-1)

    def user_from(self, feats: dict[str, torch.Tensor]) -> torch.Tensor:
        return self.user_vec(feats["hist"], feats["recent"], feats["neg_genre"],
                             feats["counts"])

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


def in_batch_loss(user: torch.Tensor, item: torch.Tensor, mask: torch.Tensor,
                  temperature: float, log_q: torch.Tensor | None = None) -> torch.Tensor:
    """Sampled softmax over the batch; row i's positive is column i.

    `log_q` (optional) is the log sampling probability of each column's item. Subtracting it
    corrects in-batch softmax's bias against popular items (Yi et al., 2019).
    """
    logits = user @ item.T / temperature
    if log_q is not None:
        logits = logits - log_q[None, :]
    logits = logits.masked_fill(mask, float("-inf"))
    return F.cross_entropy(logits, torch.arange(user.shape[0]))
