
# Phase 4 · Neural next-word prediction

We trained four word-level language models from scratch on the Kannada Wikipedia training articles. They use the same vocabulary, held-out articles, and prediction targets as the n-gram models in Phase 3. [Phase 3 comparison](phase3.md) · [Neural training code](experiments/neural.py)

## Model architectures

| Model | How it uses earlier tokens |
|---|---|
| RNN | Updates a single recurrent hidden state at each token. |
| LSTM | Uses input, forget, and output gates and a separate cell state. |
| GRU | Uses update and reset gates within the recurrent state. |
| Causal Transformer | Uses self-attention with a mask that blocks access to future tokens. Learned position embeddings supply token order. |

Each model learns 64-dimensional input embeddings and maps its sequence representation to the 4,096 prediction targets. The recurrent models each use one layer. The Transformer uses two layers, four attention heads, and a feed-forward width of 128. It has a 128-position limit, which accommodates the longest sentence in the corpus, including the start symbol. [PyTorch sequence layers](https://docs.pytorch.org/docs/main/nn.html) · [Transformer paper](https://arxiv.org/abs/1706.03762)

## Training and evaluation

The input starts with a sentence-start symbol. The target sequence shifts the sentence one position to predict its first word, every following word, and its end. Sequences are batched by similar length and right-padded. Padding contributes no loss. We trained each model for four epochs with AdamW at a learning rate of 0.003. Embeddings and hidden outputs use 0.10 dropout, and gradients are clipped to a norm of 1. The checkpoint with the lowest validation perplexity is used for the held-out test.

The test reports perplexity over all 91,973 targets, top-1 accuracy over all targets, and top-1 accuracy restricted to known Kannada words on known-word targets. Using both accuracy measures matters because the 41,122 unknown-word targets greatly affect the all-target score. [Article split](experiments/output/split.json)

## Held-out results

| Architecture | Parameters | Best epoch | Validation perplexity | Test perplexity | All-target top-1 | Known-word top-1 |
|---|---:|---:|---:|---:|---:|---:|
| RNN | 536,768 | 4 | 52.23 | 61.06 | 44.76% | 7.26% |
| LSTM | 561,728 | 4 | 54.25 | 63.70 | 46.69% | 6.34% |
| GRU | 553,408 | 4 | 52.07 | 60.97 | 46.73% | 6.92% |
| Transformer | 603,584 | 4 | 60.87 | 71.79 | 44.71% | 5.62% |

The GRU achieved the lowest validation and test perplexity among the trained neural models. Its test perplexity of 60.97 was close to the bigram's 61.16. The trigram scored 8.43% on known-word top-1, ahead of all four neural models on that measure. The Transformer had the highest test perplexity under this four-epoch CPU training setup. These results compare the specific configurations trained here.

We also changed tokens after a fixed prefix and verified that the outputs at earlier positions were unchanged for all four architectures. Phase 5 uses the GRU because it had the lowest validation perplexity. [RNN results](experiments/output/rnn.json) · [LSTM results](experiments/output/lstm.json) · [GRU results](experiments/output/gru.json) · [Transformer results](experiments/output/transformer.json)
