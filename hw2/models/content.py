"""Признаки текста и автоматическая разметка тематической связи."""
import json
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from torch.nn import functional as F
from transformers import AutoModel, AutoTokenizer


MODEL = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MODEL_FILES = ("config.json", "model.safetensors", "tokenizer_config.json", "special_tokens_map.json", "vocab.txt")
PAIR_FEATURES = ("graph_cos", "char_cos", "common_likes", "co_like_cos",
                 "anchor_likes", "item_likes", "anchor_like_rate", "item_like_rate")


def text_embeddings(texts, model_dir, cache_dir, batch_size, max_length):
    import hashlib

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps([MODEL, REVISION, max_length, batch_size, torch.__version__, texts],
                         ensure_ascii=False).encode()
    cache = cache_dir / (hashlib.sha256(payload).hexdigest() + ".npy")
    if cache.exists():
        return np.load(cache, allow_pickle=False)

    for name in MODEL_FILES:
        path = model_dir / name
        if not path.exists():
            temp = path.with_suffix(path.suffix + ".part")
            urlretrieve(f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}", temp)
            temp.replace(path)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModel.from_pretrained(model_dir, local_files_only=True).eval()
    result = []
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            tokens = tokenizer(texts[start:start + batch_size], return_tensors="pt",
                               truncation=True, max_length=max_length, padding=True)
            vectors = model(**tokens).last_hidden_state[:, 0]
            result.append(F.normalize(vectors, dim=1).numpy())
    vectors = np.concatenate(result)
    vectors[np.fromiter((not t.strip() for t in texts), dtype=bool)] = 0
    temp = cache.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.save(file, vectors, allow_pickle=False)
    temp.replace(cache)
    return vectors


def tfidf(texts):
    char = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), max_features=80_000,
                           min_df=2, sublinear_tf=True, dtype=np.float32)
    word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=80_000,
                           sublinear_tf=True, dtype=np.float32)
    return char.fit_transform(texts).tocsr(), word.fit_transform(texts).tocsr()


def pair_labels(word_cos, text_cos, has_text, *, word_high, word_low, text_high, text_low):
    """1 и 0 для уверенных меток, -1 для серой зоны."""
    labels = np.full(len(word_cos), -1, dtype=np.int8)
    labels[has_text & (word_cos <= word_low) & (text_cos <= text_low)] = 0
    labels[has_text & ((word_cos >= word_high) | (text_cos >= text_high))] = 1
    return labels
