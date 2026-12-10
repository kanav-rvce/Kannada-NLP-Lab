
# Phase 3 · Kannada n-gram language modelling

The bigram had the lowest validation and test perplexity of the three count-based models. The trigram correctly ranked slightly more test targets first, but it assigned slightly lower probability to the test sequence overall. [Complete results](experiments/output/ngrams.json)

## Data and probability model

We used the Phase 2 article split and counted only words from the training articles to build the vocabulary. It contains the 4,094 most frequent Kannada word forms, an unknown-word symbol, and an end-of-sentence symbol. The start symbol supplies context and is never a prediction target. Every sentence begins with fresh context, and the evaluation counts one end-of-sentence target per sentence. [Split and corpus counts](experiments/output/split.json) · [Vocabulary and model implementation](experiments/ngrams.py)

The unigram estimates a word from its overall count, with 0.5 added to each target count. The bigram uses the previous word as context. The trigram uses the previous two words. For a given context, the model computes the probability of a target as the sum of its observed count and a weighted lower-order probability, divided by the total context count plus that same weight. An unseen context backs off to the lower-order distribution. We chose the weights by minimizing validation cross-entropy over a fixed grid. The bigram’s selected weight was 150. The trigram used weights of 150 for its bigram component and 1,500 for its trigram component.

## Evaluation

**Perplexity** equals the exponential of the mean negative log probability of the correct target. Lower is better. **All-target top-1** includes unknown and end-of-sentence targets. **Known-word top-1** evaluates only known word targets and ranks only known words. The second accuracy measures vocabulary-word prediction when the task already tells us a known word must be next.

| Model | Validation perplexity | Test perplexity | All-target top-1 | Known-word top-1 |
|---|---:|---:|---:|---:|
| Unigram | 68.74 | 81.38 | 44.71% | 4.46% |
| Bigram | 52.56 | 61.16 | 45.93% | 8.31% |
| Trigram | 52.58 | 61.18 | 46.02% | 8.43% |

The test set has **91,973 targets**, including 41,122 unknown words and 7,012 end-of-sentence markers. An always-unknown prediction would therefore score 44.71% on all targets. The bigram’s known-word result gives a better view of what the preceding word contributes. The trigram required stronger smoothing and only marginally changed the results, consistent with many two-word histories being sparse in this corpus. The comparison applies to this vocabulary and split.

## Next-word prediction

The demo ranks known Kannada words for a given prefix and returns their original model probabilities. It omits the unknown and end-of-sentence symbols from the displayed suggestions. Try the CLI with `python -m experiments.demo next 'ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ' --order 2`. For this prefix, the bigram ranked ಮತ್ತು first at 8.87% and ನಗರ third at 1.63%. It uses only ರಾಜಧಾನಿ as context, so its highest-ranked continuation can be generic. The saved examples use the model selected by validation perplexity. [Training and demo commands](experiments/README.md)
