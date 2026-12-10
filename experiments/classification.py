
"""Evaluate Kannada news article classification on IndicNLP's MTEB subset."""

from collections import Counter

import joblib
import pyarrow.parquet as pq
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.svm import LinearSVC

from .benchmarks import DATA
from .corpus import MODELS, OUTPUT, SEED, save_json, tokenize

LABELS = {"0": "Entertainment", "1": "Lifestyle", "2": "Sports"}
BOILERPLATE = ("watch live tv", "posted in:", "first published", "read also",
               "share this", "last updated")


def clean(text):
    lines = (line for line in text.splitlines()
             if not any(marker in line.casefold() for marker in BOILERPLATE))
    return " ".join(tokenize("\n".join(lines)))


def read(split):
    rows = pq.read_table(DATA / f"news_{split}.parquet").to_pylist()
    return [(clean(row["text"]), str(row["label"])) for row in rows]


def evaluate(gold, predicted):
    ids = list(LABELS)
    return {"accuracy": accuracy_score(gold, predicted),
            "scores": classification_report(gold, predicted, labels=ids,
                                            target_names=list(LABELS.values()),
                                            zero_division=0, output_dict=True),
            "labels": list(LABELS.values()),
            "confusion_matrix": confusion_matrix(gold, predicted, labels=ids).tolist()}


def train():
    test = read("test")
    excluded = {text for text, _ in test}
    training, seen, discarded = [], set(), Counter()
    for text, label in read("train"):
        if not text:
            discarded["empty"] += 1
        elif text in excluded:
            discarded["test_overlap"] += 1
        elif text in seen:
            discarded["duplicate_train"] += 1
        else:
            seen.add(text)
            training.append((text, label))
    train_text, train_y = zip(*training)
    test_text, test_y = zip(*test)
    model = make_pipeline(FeatureUnion([
        ("word", TfidfVectorizer(analyzer="word", token_pattern=r"\S+", ngram_range=(1, 2),
                                 min_df=2, max_features=70000, sublinear_tf=True)),
        ("character", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3,
                                      max_features=90000, sublinear_tf=True)),
    ]), LinearSVC(random_state=SEED))
    model.fit(train_text, train_y)
    baseline = DummyClassifier(strategy="most_frequent").fit(train_text, train_y)
    result = {
        "train_articles": len(training), "test_articles": len(test),
        "train_discarded": dict(discarded), "train_distribution": dict(Counter(train_y)),
        "test_distribution": dict(Counter(test_y)),
        "test_empty_after_cleaning": sum(not text for text in test_text),
        "majority_accuracy": accuracy_score(test_y, baseline.predict(test_text)),
        "tfidf_svm": evaluate(test_y, model.predict(test_text)),
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODELS / "classification.joblib", compress=3)
    save_json(OUTPUT / "classification.json", result)
    print("Classification test accuracy", result["tfidf_svm"]["accuracy"], flush=True)


if __name__ == "__main__":
    train()
