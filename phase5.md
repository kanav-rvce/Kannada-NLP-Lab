
# Phase 5 · Kannada NLP applications

We built three applications with Kannada inputs. The named entity model finds people, organizations, and places. The classifier assigns a news category. The generator continues a short prompt using the neural language model selected on validation data. [Commands and model locations](experiments/README.md)

## Named entity recognition

We used the Kannada split of AI4Bharat’s Naamapadam dataset. The training set contains automatically projected annotations, and the Kannada test set was manually annotated. We trained on a seeded sample of 15,000 distinct sentences, excluding normalized token sequences present in validation or test. We evaluated all 2,381 validation and 1,019 test sentences with the dataset’s token boundaries. The dataset card lists CC0 1.0. The benchmark script pins the dataset revision and verifies the downloaded files. [Dataset](https://huggingface.co/datasets/ai4bharat/naamapadam) · [Naamapadam paper](https://aclanthology.org/2023.acl-long.582/) · [Download script](experiments/benchmarks.py)

The word-lookup baseline assigns a word its most frequent training tag. The linear-chain conditional random field (CRF) uses the word, its prefixes and suffixes, nearby tokens, and tag transitions. The BIO tags encode whether a token begins an entity, continues it, or falls outside it. A predicted entity counts as correct only if the type and both boundaries match the annotated span. Precision divides matches by predicted spans. Recall divides matches by annotated spans. F1 is the harmonic mean of precision and recall.

| Test result | Precision | Recall | F1 |
|---|---:|---:|---:|
| Word-lookup baseline, micro | 52.10% | 48.47% | 50.22% |
| CRF, micro | 76.50% | 60.34% | 67.47% |
| CRF, person | 82.97% | 68.13% | 74.82% |
| CRF, organization | 65.45% | 54.95% | 59.74% |
| CRF, location | 74.55% | 52.26% | 61.45% |

The CRF matched 788 of the 1,306 gold test spans. Its higher precision than recall indicates that it missed entities more often than it produced false matches. In the demo sentence, it finds `ರಾಮಚಂದ್ರ` as a person and `ಬೆಂಗಳೂರಿನಲ್ಲಿ` as a location, but misses the organization mention. The CLI returns offsets into the original string. Its tokenizer can differ from the benchmark’s supplied tokenization. [NER model code](experiments/ner.py) · [Validation and test metrics](experiments/output/ner.json)

## News classification

We trained on the Kannada subset of the IndicNLP news benchmark packaged by MTEB. The categories are entertainment, lifestyle, and sports. We removed common page metadata lines, retained Kannada word forms, and discarded 25 training rows whose normalized text appeared in test and two duplicate training rows. That left 2,021 training articles. The official test subset contains 2,048 articles. The MTEB dataset card lists CC BY-NC 4.0. [AI4Bharat source](https://github.com/AI4Bharat/indicnlp_corpus#indicnlp-news-article-classification-dataset) · [MTEB dataset](https://huggingface.co/datasets/mteb/IndicNLPNewsClassification)

We fit word and character TF-IDF features and a linear support-vector classifier. The majority-class baseline scored **34.86% accuracy**. The classifier scored **97.31% accuracy** and **97.30% macro-F1** on the held-out articles. Macro-F1 averages the category F1 values with equal weight per category. The confusion matrix gives 55 errors, including 27 confusions between entertainment and sports. The results apply to these categories and this benchmark. Near-duplicate articles and publisher phrasing may still influence the scores. [Classifier code](experiments/classification.py) · [Per-category scores and confusion matrix](experiments/output/classification.json)

## Prompted text generation

The generator starts from a Kannada prompt and samples the next token from the model’s 15 highest-scoring candidates at temperature 0.85. It excludes the unknown-word symbol and allows the end-of-sentence symbol after five new words. The demo caps each continuation at 20 words. It uses a fixed seed for each of three prompts and saves the generated text, output vocabulary diversity, and an exact training-sentence match check. Distinct-1 and distinct-2 divide the number of unique words or adjacent word pairs by their respective totals in the continuations. [Generation code](experiments/demo.py)

The GRU produced these continuations when selected by validation perplexity.

| Prompt | Generated continuation |
|---|---|
| ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ | ಮತ್ತು ಭಾರತೀಯ ರಾಜಧಾನಿ ಎಂದು ಕರೆಯಲಾಗುತ್ತದೆ |
| ಭಾರತದ ಇತಿಹಾಸದಲ್ಲಿ | ಅನೇಕ ಹೆಸರು ಒಂದು ಮತ್ತು ಒಂದು |
| ಕನ್ನಡ ಸಾಹಿತ್ಯದಲ್ಲಿ | ರಲ್ಲಿ ನಡೆದ ಕನ್ನಡ ಜಿಲ್ಲೆಯ ಪ್ರಮುಖ ಮೊದಲ ಬಾರಿಗೆ ಕನ್ನಡ |

The three continuations contain 18 new words in total, with distinct-1 of 0.833 and distinct-2 of 1.000. Each stopped at the end-of-sentence symbol. None of the complete prompt-and-continuation strings exactly matched a normalized training sentence. The examples contain awkward wording and sometimes lose the topic. Diversity and exact matching measure repetition, so they cannot establish fluency or factual accuracy. [Saved demo outputs](experiments/output/examples.json)
