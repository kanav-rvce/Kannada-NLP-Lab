
"""Read Phase 1 sentences and create repeatable, article-disjoint splits."""

import csv
import json
import random
import unicodedata
from collections import Counter
from pathlib import Path

import regex

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "experiments" / "output"
MODELS = OUTPUT / "models"
SEED = 42
# Same Kannada letter and mark rule used in analysis/analyze.py.
WORD = regex.compile(r"(?V1)[\p{Kannada}&&\p{L}][\p{Kannada}&&[\p{L}\p{M}]]*")
UNK, EOS = 0, 1
VOCAB_SIZE = 4096


def tokenize(text):
    text = unicodedata.normalize("NFC", text).replace("\u200c", "").replace("\u200d", "")
    return WORD.findall(text)


def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    temporary.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf8"))


def corpus():
    lines = (ROOT / "analysis" / "sentences.txt").read_text(encoding="utf8").splitlines()
    with (ROOT / "analysis" / "sources.csv").open(encoding="utf8", newline="") as file:
        articles = [r for r in csv.DictReader(file) if int(r["sentences"])]
    manifest = {}
    cursor = 0
    for row in articles:
        if int(row["first_sentence_line"]) != cursor + 1 or row["article_id"] in manifest:
            raise ValueError("Phase 1 source ranges must be contiguous and article IDs unique")
        stop = cursor + int(row["sentences"])
        manifest[row["article_id"]] = lines[cursor:stop]
        cursor = stop
    if cursor != len(lines):
        raise ValueError("Phase 1 corpus and source index disagree")

    ids = list(manifest)
    random.Random(SEED).shuffle(ids)
    train_end = 8 * len(ids) // 10
    development_end = 9 * len(ids) // 10
    partitions = {
        "train": ids[:train_end],
        "validation": ids[train_end:development_end],
        "test": ids[development_end:],
    }

    sentences, summary = {}, {}
    prior = set()
    for split, article_ids in partitions.items():
        tokenized, overlap = [], 0
        for article_id in article_ids:
            for line in manifest[article_id]:
                tokens = tuple(tokenize(line))
                if not tokens:
                    continue
                if tokens in prior:
                    overlap += 1
                    continue
                tokenized.append(tokens)
        prior.update(tokenized)
        sentences[split] = tokenized
        summary[split] = {
            "article_ids": article_ids,
            "sentences": len(tokenized),
            "word_tokens": sum(map(len, tokenized)),
            "excluded_cross_split_duplicates": overlap,
        }
    return sentences, summary


def language_data(splits):
    counts = Counter(word for sentence in splits["train"] for word in sentence)
    words = sorted(counts, key=lambda word: (-counts[word], word))
    vocab = ["<UNK>", "<EOS>"] + words[:VOCAB_SIZE - 2]
    ids = {word: index for index, word in enumerate(vocab)}
    encoded = {
        split: [[ids.get(word, UNK) for word in sentence] for sentence in sentences]
        for split, sentences in splits.items()
    }
    return vocab, encoded
