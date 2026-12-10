
"""Train Word2Vec CBOW and Skip-gram with matched settings."""

from itertools import combinations
from statistics import mean

from gensim.models import Word2Vec

from .corpus import MODELS, OUTPUT, SEED, corpus, save_json

GROUPS = {
    "cities": "ಬೆಂಗಳೂರು ಮೈಸೂರು ಮಂಗಳೂರು ಹುಬ್ಬಳ್ಳಿ ಬೆಳಗಾವಿ ಶಿವಮೊಗ್ಗ".split(),
    "months": "ಜನವರಿ ಫೆಬ್ರವರಿ ಮಾರ್ಚ್ ಏಪ್ರಿಲ್ ಜೂನ್ ಜುಲೈ ಆಗಸ್ಟ್ ಸೆಪ್ಟೆಂಬರ್ ಅಕ್ಟೋಬರ್ ನವೆಂಬರ್ ಡಿಸೆಂಬರ್".split(),
    "sports": "ಕ್ರಿಕೆಟ್ ಹಾಕಿ ಟೆನ್ನಿಸ್ ಫುಟ್ಬಾಲ್ ಕಬಡ್ಡಿ ಬ್ಯಾಡ್ಮಿಂಟನ್".split(),
    "rivers": "ಕಾವೇರಿ ಕೃಷ್ಣಾ ತುಂಗಭದ್ರಾ ಗೋದಾವರಿ ನೇತ್ರಾವತಿ ಗಂಗಾ".split(),
    "arts": "ಸಂಗೀತ ನೃತ್ಯ ಸಾಹಿತ್ಯ ನಾಟಕ ಚಿತ್ರಕಲೆ".split(),
}
PROBES = ("ಬೆಂಗಳೂರು", "ಜನವರಿ", "ಕ್ರಿಕೆಟ್", "ಕಾವೇರಿ", "ಸಂಗೀತ")


def comparisons(vectors):
    covered = {name: [w for w in words if w in vectors] for name, words in GROUPS.items()}
    within = [float(vectors.similarity(a, b)) for group in covered.values()
              for a, b in combinations(group, 2)]
    between = [float(vectors.similarity(a, b)) for g1, g2 in combinations(covered.values(), 2)
               for a in g1 for b in g2]
    return {
        "groups_in_vocab": covered,
        "groups_missing": {name: [w for w in words if w not in vectors]
                           for name, words in GROUPS.items()},
        "within_group_cosine": mean(within),
        "between_group_cosine": mean(between),
        "within_pairs": len(within),
        "between_pairs": len(between),
        "neighbors": {w: vectors.most_similar(w, topn=5) for w in PROBES if w in vectors},
    }


def train():
    sentences, summary = corpus()
    MODELS.mkdir(parents=True, exist_ok=True)
    params = dict(vector_size=80, window=5, min_count=5, negative=10, epochs=15, workers=1)
    metrics = {"training": {k: v for k, v in summary["train"].items() if k != "article_ids"},
               "parameters": params, "models": {}}
    for name, architecture in (("cbow", 0), ("skipgram", 1)):
        model = Word2Vec(sentences=sentences["train"], seed=SEED, sg=architecture, **params)
        model.wv.save(str(MODELS / (name + ".kv")))
        metrics["models"][name] = {"vocabulary": len(model.wv), **comparisons(model.wv)}
        print(name, len(model.wv), metrics["models"][name]["within_group_cosine"], flush=True)
    save_json(OUTPUT / "embeddings.json", metrics)


if __name__ == "__main__":
    train()
