"""Пул i2i и признаки каждой пары в пуле."""
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize

from .content import PAIR_FEATURES


def interaction_matrix(history, n_items, label):
    rows, cols = [], []
    for user_number, ratings in enumerate(history.values()):
        for item, rating in ratings.items():
            if rating == label:
                rows.append(user_number)
                cols.append(item)
    return sparse.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)),
                             shape=(len(history), n_items))


def top_neighbors(scores, start, k):
    scores[np.arange(len(scores)), start + np.arange(len(scores))] = -np.inf
    k = min(k, scores.shape[1])
    ids = np.argpartition(scores, -k, axis=1)[:, -k:]
    values = np.take_along_axis(scores, ids, axis=1)
    return [idx[val > 0] for idx, val in zip(ids, values)]


@dataclass
class Pairs:
    anchor: np.ndarray
    item: np.ndarray
    indptr: np.ndarray
    features: np.ndarray
    word_cos: np.ndarray
    text_cos: np.ndarray

    def lists(self, keep=None):
        rows = np.arange(len(self.item), dtype=np.int32)
        result = np.split(rows, self.indptr[1:-1])
        if keep is not None:
            result = [ids[keep[ids]] for ids in result]
        return result


def build_pairs(graph, char, word, text, positives, negatives, limits, block_size=128):
    likes = np.asarray(positives.sum(axis=0)).ravel()
    dislikes = np.asarray(negatives.sum(axis=0)).ravel()
    like_rate = (likes + 1) / (likes + dislikes + 2)
    normalized = normalize(positives, norm="l2", axis=0).tocsr()
    fields = {name: [] for name in ("anchor", "item", "features", "word", "text")}
    counts = []
    for start in range(0, len(graph), block_size):
        stop = min(start + block_size, len(graph))
        block = slice(start, stop)
        scores = {
            "graph": graph[block] @ graph.T,
            "char": (char[block] @ char.T).toarray(),
            "co_like": (normalized[:, block].T @ normalized).toarray(),
            "text": text[block] @ text.T,
        }
        channels = {key: top_neighbors(scores[key], start, limit)
                    for key, limit in limits.items()}
        neighbors = [np.unique(np.concatenate(ids))
                     for ids in zip(*channels.values())]
        lengths = [len(row) for row in neighbors]
        counts.extend(lengths)
        cols = np.concatenate(neighbors)
        rows = np.repeat(np.arange(start, stop, dtype=np.int32), lengths)
        local = rows - start
        # Matrix products for features evaluated only on pairs in the pool.
        common = (positives[:, block].T @ positives).tocsr()
        word_cos = np.asarray(word[rows].multiply(word[cols]).sum(axis=1)).ravel()
        features = np.column_stack([
            scores["graph"][local, cols], scores["char"][local, cols],
            np.asarray(common[local, cols]).ravel(), scores["co_like"][local, cols],
            np.log1p(likes[rows]), np.log1p(likes[cols]),
            like_rate[rows], like_rate[cols],
        ]).astype(np.float32)
        assert features.shape[1] == len(PAIR_FEATURES)
        fields["anchor"].append(rows)
        fields["item"].append(cols.astype(np.int32))
        fields["features"].append(features)
        fields["word"].append(word_cos)
        fields["text"].append(scores["text"][local, cols])
    return Pairs(
        np.concatenate(fields["anchor"]), np.concatenate(fields["item"]),
        np.r_[0, np.cumsum(counts)], np.concatenate(fields["features"]),
        np.concatenate(fields["word"]), np.concatenate(fields["text"]),
    )
