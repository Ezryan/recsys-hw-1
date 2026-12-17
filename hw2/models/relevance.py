"""Разбиение по неориентированным парам и фильтр связи."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score


def pair_split(pairs, seed):
    a = np.minimum(pairs.anchor, pairs.item).astype(np.uint64)
    b = np.maximum(pairs.anchor, pairs.item).astype(np.uint64)
    key = ((a << 32) | b) ^ np.uint64(seed)
    # Перемешивание 64 бит. Пары (a, b) и (b, a) всегда в одной части.
    key = (key ^ (key >> 30)) * np.uint64(0xbf58476d1ce4e5b9)
    key = (key ^ (key >> 27)) * np.uint64(0x94d049bb133111eb)
    return (key ^ (key >> 31)) % 10


def fit_relevance(pairs, labels, seed, positive_retention):
    folds = pair_split(pairs, seed)
    train = (folds < 6) & (labels >= 0)
    validation_positive = (folds >= 6) & (folds < 8) & (labels == 1)
    holdout = (folds >= 8) & (labels >= 0)
    model = HistGradientBoostingClassifier(
        max_iter=110, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=40,
        l2_regularization=1, early_stopping=False, random_state=seed,
    ).fit(pairs.features[train], labels[train])
    scores = model.predict_proba(pairs.features)[:, 1].astype(np.float32)
    threshold = np.quantile(scores[validation_positive], 1 - positive_retention, method="lower")
    keep = scores >= threshold
    details = {
        "train": int(train.sum()),
        "validation": int(((folds >= 6) & (folds < 8) & (labels >= 0)).sum()),
        "holdout": int(holdout.sum()),
        "holdout ROC AUC": roc_auc_score(labels[holdout], scores[holdout]),
        "holdout AP": average_precision_score(labels[holdout], scores[holdout]),
        "threshold": float(threshold),
    }
    return scores, keep, holdout, details


def filter_summary(pairs, labels, holdout, keep):
    linked = labels == 1
    summary = []
    for mask in (np.ones(len(keep), dtype=bool), keep):
        judged = holdout & mask
        summary.append({
            "пар в списках": int(mask.sum()),
            "средняя длина i2i": mask.sum() / (len(pairs.indptr) - 1),
            "пар с меткой на контроле": int(judged.sum()),
            "доля связанных на контроле": float(linked[judged].mean()),
            "доля сохранённых связанных": (judged & linked).sum() / (holdout & linked).sum(),
        })
    return summary
