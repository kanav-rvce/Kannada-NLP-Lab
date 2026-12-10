
"""Train and evaluate smoothed unigram, bigram and trigram models."""

import math
from collections import Counter, defaultdict
from functools import lru_cache

import joblib
import numpy as np

from .corpus import EOS, MODELS, OUTPUT, UNK, corpus, language_data, save_json


def fit(train, size):
    bos = size
    bigrams, trigrams = defaultdict(Counter), defaultdict(Counter)
    for sentence in train:
        words = [bos, bos, *sentence, EOS]
        for first, second, target in zip(words, words[1:], words[2:]):
            bigrams[second][target] += 1
            trigrams[first, second][target] += 1
    unigram = Counter(w for sentence in train for w in sentence)
    unigram[EOS] = len(train)
    return {"size": size, "unigram": unigram, "bigram": dict(bigrams), "trigram": dict(trigrams)}


class NGram:
    def __init__(self, counts, order, strength=(5., 5.)):
        self.order = order
        self.strength2, self.strength3 = strength
        self.size = counts["size"]
        self.bos = self.size
        distribution = counts["unigram"]
        total = distribution.total() + .5 * self.size
        self.base = [(distribution[i] + .5) / total for i in range(self.size)]
        self.bigram = counts["bigram"]
        self.trigram = counts["trigram"]
        self.totals2 = {key: value.total() for key, value in self.bigram.items()}
        self.totals3 = {key: value.total() for key, value in self.trigram.items()}
        self.best1 = max(range(self.size), key=self.base.__getitem__)
        self.best_word = max(range(2, self.size), key=self.base.__getitem__)
        self.argmax = lru_cache(maxsize=200_000)(self._argmax)

    def probability(self, first, second, target):
        lower = self.base[target]
        if self.order >= 2 and second in self.bigram:
            lower = (self.bigram[second][target] + self.strength2 * lower) / (self.totals2[second] + self.strength2)
        if self.order >= 3 and (first, second) in self.trigram:
            key = (first, second)
            lower = (self.trigram[key][target] + self.strength3 * lower) / (self.totals3[key] + self.strength3)
        return lower

    def _argmax(self, first, second, words_only=False):
        candidates = {self.best_word if words_only else self.best1}
        if self.order >= 2:
            candidates.update(self.bigram.get(second, ()))
        if self.order >= 3:
            candidates.update(self.trigram.get((first, second), ()))
        if words_only:
            candidates.difference_update((UNK, EOS))
        return max(candidates, key=lambda target: (self.probability(first, second, target), -target))

    def score(self, sentences):
        total = correct = unknown = known_words = known_correct = lexical_correct = 0
        logprob = 0.
        for sentence in sentences:
            words = [self.bos, self.bos, *sentence, EOS]
            for first, second, target in zip(words, words[1:], words[2:]):
                # All unseen histories of the same order share a lower-order distribution.
                first = first if self.order == 3 and (first, second) in self.trigram else -1
                second = second if self.order >= 2 and second in self.bigram else -1
                logprob += math.log(self.probability(first, second, target))
                hit = self.argmax(first, second) == target
                correct += hit
                if target not in (UNK, EOS):
                    known_words += 1
                    known_correct += hit
                    lexical_correct += self.argmax(first, second, True) == target
                unknown += target == UNK
                total += 1
        return {"cross_entropy": -logprob / total, "perplexity": math.exp(-logprob / total),
                "top1_accuracy": correct / total, "targets": total, "unknown_targets": unknown,
                "known_word_targets": known_words, "known_word_top1": known_correct / known_words,
                "lexical_top1": lexical_correct / known_words}


def tune(counts, development):
    reference = NGram(counts, 3)
    events = []
    for sentence in development:
        padded = [reference.bos, reference.bos, *sentence, EOS]
        for first, second, target in zip(padded, padded[1:], padded[2:]):
            key = (first, second)
            events.append((
                reference.base[target],
                reference.bigram.get(second, {}).get(target, 0),
                reference.totals2.get(second, 0),
                reference.trigram.get(key, {}).get(target, 0),
                reference.totals3.get(key, 0),
            ))
    base, hit2, total2, hit3, total3 = np.array(events).T
    grid = (2., 5., 15., 50., 150., 500., 1500.)
    best_bigram = best_trigram = (float("inf"), ())
    for strength2 in grid:
        p2 = (hit2 + strength2 * base) / (total2 + strength2)
        best_bigram = min(best_bigram, (-np.log(p2).mean(), (strength2,)))
        for strength3 in grid:
            p3 = (hit3 + strength3 * p2) / (total3 + strength3)
            best_trigram = min(best_trigram, (-np.log(p3).mean(), (strength2, strength3)))
    return {1: (5., 5.), 2: (*best_bigram[1], 5.), 3: best_trigram[1]}


def train():
    splits, summary = corpus()
    vocab, encoded = language_data(splits)
    counts = fit(encoded["train"], len(vocab))
    MODELS.mkdir(parents=True, exist_ok=True)
    strengths = tune(counts, encoded["validation"])
    joblib.dump({"counts": counts, "vocab": vocab, "strengths": strengths},
                MODELS / "ngrams.joblib", compress=3)
    results = {}
    for order in (1, 2, 3):
        model = NGram(counts, order, strengths[order])
        results[str(order)] = {split: model.score(encoded[split]) for split in ("validation", "test")}
        results[str(order)]["smoothing_strengths"] = strengths[order][:order - 1]
        print(order, results[str(order)]["test"], flush=True)
    save_json(OUTPUT / "split.json", summary)
    save_json(OUTPUT / "ngrams.json", {"vocabulary": len(vocab), "models": results})


if __name__ == "__main__":
    train()
