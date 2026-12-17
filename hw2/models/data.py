"""Чтение архива и разбиение оценок."""
import csv
import gzip
import hashlib
import heapq
import json
import shutil
import sys
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np


ARCHIVE_URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
FILES = ("user_ratings.gz", "item_meta.gz")
csv.field_size_limit(sys.maxsize)


def prepare_data(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    if all((directory / f).is_file() for f in FILES):
        return
    archive = directory / "zen_dataset.tar.gz"
    if not archive.exists():
        temp = archive.with_suffix(".part")
        urlretrieve(ARCHIVE_URL, temp)
        temp.replace(archive)
    with tarfile.open(archive, "r|gz") as tar:
        for member in tar:
            name = Path(member.name).name
            if name in FILES and member.isfile():
                temp = directory / (name + ".part")
                with tar.extractfile(member) as source, temp.open("wb") as target:
                    shutil.copyfileobj(source, target)
                temp.replace(directory / name)
    if not all((directory / f).is_file() for f in FILES):
        raise ValueError(f"В архиве отсутствуют файлы: {FILES}")


def parse_ratings(value):
    # В CSV словари записаны с одинарными кавычками вокруг ID.
    result = json.loads(value.replace("'", '"'))
    if any(v not in (0, 1) for v in result.values()):
        raise ValueError("Ожидались бинарные оценки 0 и 1")
    return {int(i): int(v) for i, v in result.items()}


def user_hash(user, seed):
    digest = hashlib.blake2b(f"{seed}:{user}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def read_train(path, sample_size, seed, min_likes, min_dislikes):
    heap = []
    items = set()
    counts = Counter()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            user = int(row["userId"])
            ratings = parse_ratings(row["trainRatings"])
            positives = sum(ratings.values())
            negatives = len(ratings) - positives
            items.update(ratings)
            counts.update({"users": 1, "interactions": len(ratings), "likes": positives})
            if positives < min_likes or negatives < min_dislikes:
                continue
            counts["eligible_users"] += 1
            key = (-user_hash(user, seed), -user)
            if len(heap) < sample_size:
                heapq.heappush(heap, (*key, ratings))
            elif key > heap[0][:2]:
                heapq.heapreplace(heap, (*key, ratings))
    counts["items"] = len(items)
    return dict(sorted((-neg_user, ratings) for _, neg_user, ratings in heap)), dict(counts)


def read_test(path, selected):
    chosen = {}
    counts = Counter()
    items = set()
    for_sample = Counter()
    sample_items = set()
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            user = int(row["userId"])
            ratings = parse_ratings(row["testRatings"])
            stats = {"users": bool(ratings), "interactions": len(ratings), "likes": sum(ratings.values())}
            counts.update(stats)
            items.update(ratings)
            if user in selected:
                chosen[user] = ratings
                for_sample.update(stats)
                sample_items.update(ratings)
    counts["items"] = len(items)
    for_sample["items"] = len(sample_items)
    return chosen, dict(counts), dict(for_sample)


def split_train(train, seed):
    history, attraction, validation = {}, {}, {}
    for user, ratings in train.items():
        rng = np.random.default_rng(user_hash(user, seed))
        parts = [{}, {}, {}]
        for label in (0, 1):
            ids = rng.permutation(sorted(item for item, value in ratings.items() if value == label))
            n_hold = max(1, len(ids) // 5)
            for part, values in zip(parts, np.split(ids, [-2 * n_hold, -n_hold])):
                part.update(dict.fromkeys(map(int, values), label))
        history[user], attraction[user], validation[user] = parts
    return history, attraction, validation


def summarize(ratings):
    return {
        "users": sum(bool(row) for row in ratings.values()),
        "items": len({item for row in ratings.values() for item in row}),
        "interactions": sum(map(len, ratings.values())),
        "likes": sum(sum(row.values()) for row in ratings.values()),
    }


def catalog_from_history(history, max_items, min_likes):
    likes = Counter(item for row in history.values() for item, rating in row.items() if rating)
    eligible = sorted((i for i in likes if likes[i] >= min_likes), key=lambda i: (-likes[i], i))
    return np.array(sorted(eligible[:max_items]), dtype=np.int64)


def encode_ratings(ratings, item_index):
    return {
        user: {item_index[i]: r for i, r in row.items() if i in item_index}
        for user, row in ratings.items()
    }


def read_metadata(path, item_index):
    """Читает метаданные только для объектов доступного каталога."""
    with gzip.open(path, "rt", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        rows = {}
        for row in reader:
            item = int(row["itemId"])
            if item in item_index:
                rows[item] = row
    return rows


def article_texts(catalog, metadata):
    titles, texts = [], []
    for item in catalog:
        row = metadata.get(item, {})
        title = " ".join(row.get("title", "").split())
        lead = " ".join(row.get("content", "").split())[:500]
        titles.append(title)
        texts.append(" ".join(part for part in (title, lead) if part))
    return titles, texts
