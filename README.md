# Kannada NLP Lab

**An end-to-end NLP pipeline for Kannada: corpus building, embeddings, seven language models and three applications, served through a local web demo.**

![Python](https://img.shields.io/badge/Python-3.12%20%7C%203.13-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.9-EE4C2C?logo=pytorch&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![Gensim](https://img.shields.io/badge/Gensim-4.4-1F6FEB)

Most NLP tooling is built around English. Kannada has less readily usable data, and a single root appears in many written forms (ಬೆಂಗಳೂರು, ಬೆಂಗಳೂರಿನಲ್ಲಿ, ಬೆಂಗಳೂರಿನಿಂದ). This project builds a Kannada pipeline from raw text to a working demo, and compares every language model on **the same held-out articles**.

**Contents:** [Highlights](#highlights) · [Demo](#demo) · [Architecture](#architecture) · [Results](#results) · [Setup](#getting-started) · [Structure](#project-structure) · [Limitations](#scope-and-limitations)

![News classification in the Kannada NLP Lab](docs/screenshots/01-classification.png)

## Highlights

- **Own corpus.** 1,600 Kannada Wikipedia articles cleaned into **772,045 tokens**, 164,668 distinct forms and 66,008 sentences, with Unicode normalisation and deduplication.
- **Fair comparison.** Unigram, bigram, trigram, RNN, LSTM, GRU and causal Transformer models share one article-level train/validation/test split and one 4,096-symbol vocabulary.
- **Three applications.** Named entity recognition (**67.47% F1**), news classification (**97.31% accuracy**) and prompted text generation.
- **Reproducible.** Fixed seeds, pinned dependencies, pinned dataset revisions with SHA-256 checks, and saved metrics for every model.
- **Local web demo.** Five tools behind a standard-library Python server bound to `127.0.0.1`.

### By the numbers

| Area | Details |
|---|---|
| Corpus | 772,045 tokens · 164,668 types · 66,008 sentences |
| Embeddings | CBOW and Skip-gram, 80 dimensions, 17,025 words |
| Language models | 3 n-gram and 4 neural |
| Language model split | 1,225 train · 153 validation · 154 test articles |
| Demo tools | Classification, word neighbours, next word, generation, named entities |

## Demo

### Word neighbours
Nearest words by cosine similarity. For ಕ್ರಿಕೆಟ್ (cricket), the top results include World Cup and one-day.

![Word neighbours](docs/screenshots/02-word-neighbors.png)

### Next-word prediction
Ranked predictions with probabilities from a smoothed n-gram model.

![Next-word prediction](docs/screenshots/03-next-word.png)

### Text generation
The GRU continues a Kannada prompt using top-k sampling.

![Text generation](docs/screenshots/04-generation.png)

### Named entity recognition
People, organisations and places highlighted by a CRF. This example also shows a real limitation: the organisation is missed.

![Named entity recognition](docs/screenshots/05-named-entities.png)

## Architecture

```mermaid
flowchart LR
    W[Kannada Wikipedia] --> C[Cleaning and segmentation]
    C --> E[Word2Vec embeddings]
    C --> N[n-gram models]
    C --> D[RNN · LSTM · GRU · Transformer]
    P[Naamapadam] --> R[CRF entity model]
    I[IndicNLP News] --> S[TF-IDF + linear SVM]
    E --> UI[Local web demo]
    N --> UI
    D --> UI
    R --> UI
    S --> UI
```

## Results

### Language models

Perplexity measures how uncertain a model is about the next word. Lower is better. Known-word top-1 is the share of known target words ranked first.

| Model | Validation perplexity | Test perplexity | Known-word top-1 |
|---|---:|---:|---:|
| Unigram | 68.74 | 81.38 | 4.46% |
| Bigram | 52.56 | 61.16 | 8.31% |
| Trigram | 52.58 | 61.18 | **8.43%** |
| RNN | 52.23 | 61.06 | 7.26% |
| LSTM | 54.25 | 63.70 | 6.34% |
| **GRU** | **52.07** | **60.97** | 6.92% |
| Transformer | 60.87 | 71.79 | 5.62% |

What the numbers say:

- One word of context cuts test perplexity from 81.38 to 61.16. A second word adds almost nothing, consistent with sparse two-word histories.
- The GRU is only 0.19 better than the bigram. At this data size, counting is a strong baseline.
- The small Transformer, trained for four epochs on CPU, did worst. This reflects this configuration, not the architecture in general.

A rerun on macOS with Python 3.13 reproduced the GRU, LSTM, entity and classification results. RNN and Transformer perplexity differed (61.16 and 70.42) without changing which model came first or last.

### Embeddings

Mean cosine similarity on five hand-picked word groups.

| Model | Within group | Across groups |
|---|---:|---:|
| CBOW | 0.856 | 0.316 |
| Skip-gram | 0.686 | 0.329 |

### Applications

| Task | Model | Test result | Baseline |
|---|---|---|---|
| Named entities | Linear-chain CRF | 67.47% exact-span F1 (precision 76.50%, recall 60.34%) | 50.22% F1, word lookup |
| News category | Word and character TF-IDF + linear SVM | 97.31% accuracy, 97.30% macro-F1 | 34.86% accuracy, majority class |

![Sentence length distribution](analysis/sentence_lengths.png)

![Word length distribution](analysis/word_lengths.png)

## Getting started

**Prerequisites:** Python 3.12 or 3.13. Training runs on CPU and downloads the benchmark files on first use. The trained models are not stored in the repository, so train before opening the demo.

macOS and Linux:

```bash
git clone https://github.com/kanav-rvce/Kannada-NLP-Lab.git
cd Kannada-NLP-Lab
python3 -m venv .venv && source .venv/bin/activate
pip install -r experiments/requirements.txt
python -m experiments.run        # downloads data, trains and evaluates everything
python -m experiments.demo_ui    # opens http://127.0.0.1:8765
```

On Windows, install the requirements, run `python -m experiments.run`, then launch `start.bat`. Use `stop.bat` to close it.

If a python.org install on macOS reports `CERTIFICATE_VERIFY_FAILED`, run training as `SSL_CERT_FILE=/etc/ssl/cert.pem python -m experiments.run`.

Training overwrites the metric files in `experiments/output/`. See the [experiment guide](experiments/README.md) for single-stage and command-line usage.

## Tech stack

| Layer | Technologies |
|---|---|
| Data | Python, `regex`, `unicodedata`, PyArrow, Matplotlib |
| Embeddings | Gensim Word2Vec |
| Neural models | PyTorch |
| Classical ML | scikit-learn, sklearn-crfsuite |
| Demo | Python `http.server`, HTML, CSS, JavaScript |

## Project structure

```
analysis/       Phase 1: collection and cleaning scripts, corpus, tables, graphs
experiments/    Phases 2–5: training code, metrics, web demo
docs/           Screenshots
phase1–5.md     Method and results for each phase
*.pptx, *.docx  Presentation and project reports
```

## Documentation

[Corpus preparation](phase1.md) · [Word embeddings](phase2.md) · [n-gram models](phase3.md) · [Neural models](phase4.md) · [Applications](phase5.md)

## Scope and limitations

This is an academic project, not a production system.

- The corpus is encyclopedia prose, so it does not represent speech or dialects.
- The word-level vocabulary is small. Almost half of the held-out words are unknown to the language models.
- Generated text can lose the topic or read awkwardly, and is not factual.
- The entity model misses more names than it wrongly adds.
- The classifier covers three categories only.

## Future work

Subword tokenisation, more data and longer training, pretrained Indic models, and a proposed question-answering system for the Havyaka dialect (not yet built).

## Team

Built as an NLP Experiential Learning project at RV College of Engineering by Chinmai Kiran Shetti, Kanav Bansal and N Pavan, guided by Prof. K Narayana Murthy.

## Data and licences

- Article text: Kannada Wikipedia contributors, [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), via [Wikimedia's dataset](https://huggingface.co/datasets/wikimedia/wikipedia).
- Entities: [AI4Bharat Naamapadam](https://huggingface.co/datasets/ai4bharat/naamapadam), CC0 1.0.
- News: [IndicNLP News Classification](https://huggingface.co/datasets/mteb/IndicNLPNewsClassification), CC BY-NC 4.0.
- Fonts: DM Sans and Noto Sans Kannada, SIL Open Font License.
