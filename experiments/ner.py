
"""Train a linear-chain CRF for Kannada person, organization and location spans."""

import random
import unicodedata
from collections import Counter, defaultdict

import joblib
import pyarrow as pa
import pyarrow.parquet as pq
import regex
from sklearn_crfsuite import CRF

from .benchmarks import DATA
from .corpus import MODELS, OUTPUT, SEED, save_json

LABELS = ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")
KINDS = ("PER", "ORG", "LOC")
TRAIN_SAMPLES = 15000
TOKEN = regex.compile(r"\p{L}[\p{L}\p{M}\u200c\u200d]*|\p{N}+(?:[.,]\p{N}+)*|[^\s]")


def normal(word):
    return unicodedata.normalize("NFC", word).replace("\u200c", "").replace("\u200d", "").casefold()


def features(tokens):
    words = [normal(w) for w in tokens]
    result = []
    for index, word in enumerate(words):
        values = {"bias": 1.0, "word": word, "all_digits": word.isdigit(),
                  "has_digit": any(c.isdigit() for c in word), "length": min(len(word), 20)}
        for length in (2, 3, 4):
            values[f"prefix{length}"] = word[:length]
            values[f"suffix{length}"] = word[-length:]
        for step in (-2, -1, 1, 2):
            neighbor = index + step
            key = f"neighbor{step}"
            if 0 <= neighbor < len(words):
                values[key] = words[neighbor]
                values[key + "_suffix"] = words[neighbor][-3:]
            else:
                values[key] = "<BND>"
        result.append(values)
    return result


def spans(tags):
    result = set()
    start, active = 0, None
    for end, tag in enumerate([*tags, "O"]):
        position, _, kind = tag.partition("-")
        if position == "I" and kind == active:
            continue
        if active is not None:
            result.add((active, start, end))
        start, active = end, kind or None
    return result


def evaluate(gold, predicted):
    annotated, detected, correct = Counter(), Counter(), Counter()
    token_correct = tokens = 0
    for truth, guess in zip(gold, predicted, strict=True):
        a, b = spans(truth), spans(guess)
        annotated.update(kind for kind, _, _ in a)
        detected.update(kind for kind, _, _ in b)
        correct.update(kind for kind, _, _ in a & b)
        token_correct += sum(x == y for x, y in zip(truth, guess, strict=True))
        tokens += len(truth)

    def record(tp, actual, offered):
        precision = tp / offered if offered else 0.
        recall = tp / actual if actual else 0.
        return {"precision": precision, "recall": recall,
                "f1": 2 * tp / (actual + offered) if actual + offered else 0.,
                "gold": actual, "predicted": offered, "matched": tp}

    return {"micro": record(correct.total(), annotated.total(), detected.total()),
            "by_entity": {kind: record(correct[kind], annotated[kind], detected[kind]) for kind in KINDS},
            "token_accuracy": token_correct / tokens, "tokens": tokens}


def key(row):
    return tuple(normal(token) for token in row["tokens"])


def read_train(excluded):
    source = pq.ParquetFile(DATA / "ner_train.parquet")
    indices = sorted(random.Random(SEED).sample(range(source.metadata.num_rows), 2 * TRAIN_SAMPLES))
    seen = set(excluded)
    selected, offset = [], 0
    remaining = iter(indices)
    current = next(remaining, None)
    for batch in source.iter_batches(batch_size=8192, columns=["tokens", "ner_tags"]):
        local = []
        stop = offset + batch.num_rows
        while current is not None and current < stop:
            local.append(current - offset)
            current = next(remaining, None)
        if local:
            for row in batch.take(pa.array(local)).to_pylist():
                signature = key(row)
                if signature not in seen:
                    seen.add(signature)
                    selected.append(row)
        offset = stop
    if len(selected) < TRAIN_SAMPLES:
        raise ValueError("Too few distinct benchmark examples to train")
    return random.Random(SEED).sample(selected, TRAIN_SAMPLES)


def encoded(rows):
    return [[LABELS[i] for i in row["ner_tags"]] for row in rows]


def predict_text(model, text):
    matches = list(TOKEN.finditer(text))
    if not matches:
        return []
    words = [match.group() for match in matches]
    tags = model.predict_single(features(words))
    return [
        {"type": kind, "text": text[matches[start].start():matches[end - 1].end()],
         "start": matches[start].start(), "end": matches[end - 1].end()}
        for kind, start, end in sorted(spans(tags), key=lambda span: span[1])
    ]


def train():
    heldout = {split: pq.read_table(DATA / f"ner_{split}.parquet").to_pylist()
               for split in ("validation", "test")}
    training = read_train({key(r) for rows in heldout.values() for r in rows})
    gold = encoded(training)
    word_tags = defaultdict(Counter)
    for row, tags in zip(training, gold, strict=True):
        for word, tag in zip(key(row), tags, strict=True):
            word_tags[word][tag] += 1
    lookup = {word: counts.most_common(1)[0][0] for word, counts in word_tags.items()}
    model = CRF(algorithm="lbfgs", c1=0.1, c2=0.1, max_iterations=50,
                all_possible_transitions=True)
    print(f"Training the CRF on {len(training)} Kannada sentences", flush=True)
    model.fit([features(row["tokens"]) for row in training], gold)
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS / "ner.joblib", compress=3)
    report = {"train_sentences": len(training), "splits": {}}
    for split, examples in heldout.items():
        labels = encoded(examples)
        baseline = [[lookup.get(word, "O") for word in key(row)] for row in examples]
        predicted = model.predict([features(row["tokens"]) for row in examples])
        report["splits"][split] = {
            "sentences": len(examples), "lexicon": evaluate(labels, baseline),
            "crf": evaluate(labels, predicted),
        }
    save_json(OUTPUT / "ner.json", report)
    print("NER test", report["splits"]["test"]["crf"]["micro"], flush=True)


if __name__ == "__main__":
    train()
