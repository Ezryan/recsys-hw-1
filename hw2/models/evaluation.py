"""Макрооценка и учёт исключений."""
from collections import Counter

import numpy as np


def targets(outcomes, known, anchors, item_index):
    stats = Counter()
    truth = {}
    for user, ratings in outcomes.items():
        wanted = {item for item, rating in ratings.items() if rating == 1}
        stats["пользователей"] += 1
        stats["пользователей с оценками"] += bool(ratings)
        stats["исходных целей"] += len(wanted)
        seen = wanted & known[user].keys()
        unseen = wanted - seen
        allowed = {item for item in unseen if item in item_index}
        stats["целей уже в истории"] += len(seen)
        stats["целей вне каталога"] += len(unseen) - len(allowed)
        stats["пользователей без опоры"] += not any(
            rating == 1 and item in item_index for item, rating in anchors[user].items()
        )
        if allowed:
            truth[user] = frozenset(item_index[i] for i in allowed)
        else:
            stats["пользователей без допустимых целей"] += 1
    stats["допустимых целей"] = sum(map(len, truth.values()))
    stats["допустимых пользователей"] = len(truth)
    return truth, dict(stats)


def recall(pools, truth):
    values = [len(goals.intersection(pools[user][0])) / len(goals) for user, goals in truth.items()]
    return float(np.mean(values))


def per_user(recommendations, truth, k):
    discount = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.r_[0, np.cumsum(discount)]
    result = []
    for user, goals in truth.items():
        ranked = recommendations[user][:k]
        hit = np.fromiter((item in goals for item in ranked), dtype=bool)
        result.append((hit @ discount[:len(hit)] / ideal[min(len(goals), k)],
                       hit.sum() / len(goals)))
    return np.asarray(result)


def group_ndcg(rows, ratings, groups, pair_items, score_a, score_b, k=10):
    discount = 1 / np.log2(np.arange(2, k + 2))
    ideal = np.r_[0, np.cumsum(discount)]
    values = []
    mixed = 0
    start = 0
    for length in groups:
        end = start + length
        labels = ratings[start:end]
        ids = rows[start:end]
        start = end
        positives = labels.sum()
        if positives == 0:
            continue
        mixed += positives < length
        scores = []
        for score in (score_a, score_b):
            ix = np.lexsort((pair_items[ids], -score[ids]))[:k]
            scores.append(labels[ix] @ discount[:len(ix)] / ideal[min(positives, k)])
        values.append(scores)
    return np.asarray(values), int(mixed)


def paired_interval(diff, seed, repetitions=1000):
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(len(diff), size=len(diff))].mean(axis=0)
             for _ in range(repetitions)]
    return np.quantile(means, [0.025, 0.975], axis=0)
