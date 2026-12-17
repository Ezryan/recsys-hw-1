"""Оценка привлекательности пары и сбор пользовательской выдачи."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


USER_FEATURES = ("rel_max", "rel_mean", "attr_max", "attr_mean", "supports",
                 "supports_share", "user_likes", "item_likes", "item_like_rate")


def pair_examples(history, known, outcomes, lists, pair_items):
    rows, labels, groups = [], [], []
    for user, outcome in outcomes.items():
        seen = known[user]
        for anchor, rating in history[user].items():
            if rating != 1:
                continue
            ids = lists[anchor]
            matched = [(row, outcome[item]) for row, item in zip(ids, pair_items[ids])
                       if item in outcome and item not in seen]
            if matched:
                example_rows, example_labels = zip(*matched)
                rows.extend(example_rows)
                labels.extend(example_labels)
                groups.append(len(matched))
    return np.array(rows, dtype=np.int64), np.array(labels, dtype=np.int8), groups


def fit_boosting(features, labels, seed, iterations=140):
    if len(np.unique(labels)) != 2:
        raise ValueError("Для обучения нужны оценки 0 и 1")
    return HistGradientBoostingClassifier(
        max_iter=iterations, learning_rate=0.08, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=2, early_stopping=False, random_state=seed,
    ).fit(features, labels)


def aggregate(anchors, seen, lists, pair_items, relevance, attraction, likes, like_rate, limit):
    rows = np.concatenate([lists[i] for i in anchors]) if len(anchors) else np.empty(0, np.int32)
    items = pair_items[rows]
    if seen:
        new = ~np.isin(items, np.fromiter(seen, dtype=np.int64))
        rows, items = rows[new], items[new]
    if not len(items):
        return items, np.empty((0, len(USER_FEATURES)), dtype=np.float32)
    order = np.argsort(items, kind="stable")
    rows, items = rows[order], items[order]
    ids, starts, counts = np.unique(items, return_index=True, return_counts=True)
    rel, attr = relevance[rows], attraction[rows]
    features = np.column_stack([
        np.maximum.reduceat(rel, starts), np.add.reduceat(rel, starts) / counts,
        np.maximum.reduceat(attr, starts), np.add.reduceat(attr, starts) / counts,
        np.log1p(counts), counts / len(anchors), np.full(len(ids), np.log1p(len(anchors))),
        np.log1p(likes[ids]), like_rate[ids],
    ]).astype(np.float32)
    # Исходный пул пользователя ограничен по max оценки релевантности.
    order = np.lexsort((ids, -features[:, 0]))[:limit]
    return ids[order], features[order]


def profile_pool(history, seen, lists, pair_items, relevance, attraction, likes, like_rate, limit):
    return {
        user: aggregate([item for item, rating in row.items() if rating == 1],
                        seen[user], lists, pair_items, relevance, attraction, likes, like_rate, limit)
        for user, row in history.items()
    }


def user_examples(pools, outcomes, users):
    features, labels = [], []
    for user in users:
        ids, matrix = pools[user]
        truth = outcomes[user]
        used = [(i, truth[item]) for i, item in enumerate(ids) if item in truth]
        if used:
            indices, ratings = zip(*used)
            features.append(matrix[list(indices)])
            labels.extend(ratings)
    return np.concatenate(features), np.array(labels, dtype=np.int8)


def top_items(ids, scores, k):
    return ids[np.lexsort((ids, -scores))[:k]]


def boost_rank(pools, model, k):
    # Один вызов predict на все непустые пулы вместо отдельного для каждого пользователя.
    users = list(pools)
    sizes = [len(pools[u][0]) for u in users]
    matrix = np.concatenate([pools[u][1] for u in users])
    scores = model.predict_proba(matrix)[:, 1]
    chunks = np.split(scores, np.cumsum(sizes)[:-1])
    return {u: top_items(pools[u][0], score, k) for u, score in zip(users, chunks)}
