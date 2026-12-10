
# Phase 2 · Kannada Word2Vec embeddings

Both Word2Vec models learned 80-dimensional vectors for **17,025** Kannada word forms. On five hand-selected groups, CBOW gave higher mean cosine similarity among related words, and both models retrieved cricket terms for `ಕ್ರಿಕೆಟ್`. The comparison describes these probes and this training run. [Complete embedding results](experiments/output/embeddings.json)

## Data and training

We reused the standard Kannada Wikipedia text from Phase 1. With seed 42, we split the 1,532 contributing articles into training, validation, and test groups before fitting models. When a normalized word sequence in validation or test already occurred in an earlier split, we excluded the later occurrence. Training used **51,208 sentences and 594,064 Kannada word tokens** from **1,225 articles**. [Phase 1 corpus](phase1.md) · [Article and sentence counts by split](experiments/output/split.json)

We trained the models from scratch with Gensim 4.4.0. CBOW uses the surrounding words to predict the center word. Skip-gram uses the center word to predict surrounding words. Both used a maximum context window of five words on either side, ten negative samples, a minimum word count of five, and 15 epochs. Negative sampling trains the model to distinguish observed pairs from pairs drawn from a noise distribution. [Word2Vec paper](https://arxiv.org/abs/1301.3781) · [Negative sampling paper](https://arxiv.org/abs/1310.4546) · [Training code](experiments/embeddings.py)

## Semantic relationships

Cosine similarity is the dot product between unit-normalized vectors. We computed it for pairs of words from five hand-selected groups: cities, months, sports, rivers, and the arts. Both models covered 31 of the 34 probes, giving 96 within-group pairs and 369 between-group pairs. The out-of-vocabulary probes were `ಟೆನ್ನಿಸ್`, `ಕಬಡ್ಡಿ`, and `ಗೋದಾವರಿ`.

| Model | Mean similarity within groups | Mean similarity across groups |
|---|---:|---:|
| CBOW | 0.856 | 0.316 |
| Skip-gram | 0.686 | 0.329 |

| Probe | Closest three in CBOW | Closest three in Skip-gram |
|---|---|---|
| ಬೆಂಗಳೂರು | ಮಂಗಳೂರು, ಪುಣೆ, ಮುಂಬಯಿ | ಮಹಾನಗರ, ಪಾಲಿಕೆಯ, ತುಮಕೂರು |
| ಜನವರಿ | ಫೆಬ್ರವರಿ, ಡಿಸೆಂಬರ್, ಸೆಪ್ಟೆಂಬರ್ | ಇಪ್ಪತ್ತ, ಫೆಬ್ರವರಿ, ತಿಂಗಳಿನ |
| ಕ್ರಿಕೆಟ್ | ಏಕದಿನ, ವಿಶ್ವಕಪ್, ತಂಡ | ವಿಶ್ವಕಪ್, ಏಕದಿನ, ಟ್ವೆಂಟಿ |

CBOW grouped Bangalore with other cities. Skip-gram retrieved both a city and words associated with Bengaluru’s municipal context. Both patterns reflect shared contexts. The deliberately small probe list and a single training run limit conclusions about either architecture’s overall semantic quality. [All five neighbor lists](experiments/output/embeddings.json) · [Commands for training and word lookup](experiments/README.md)
