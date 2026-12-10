# NLP Experiential Learning Project · Phase 1 Kannada Corpus Analysis

We collected **1,600 Kannada Wikipedia articles** and analyzed a cleaned corpus of **772,045 Kannada word tokens**, **164,668 distinct written forms**, and **66,008 automatically segmented sentences**. The most frequent 3,249 forms account for at least half of the cleaned corpus. The results apply to standard written Kannada encyclopedia prose in this sample. [Phase 1 results report](analysis/report.md)

## Assignment checklist

| Requirement | What to show |
|---|---|
| 1. Select an Indian language | Standard written Kannada. See §§1–2 for the source and the original Havyaka preference. |
| 2. Form a team of four | The team is already formed. Use the team’s own roster if the instructor requests names or USNs. |
| 3. Collect and prepare a large text corpus | 1,600 source articles and 17,927 retained paragraphs. See §§2 and 4 for sampling, encoding, and file checks. |
| 4. Count tokens, types, and frequencies | Baseline and cleaned counts, with frequency rankings in descending order. See §§3 and 5. |
| 5. Calculate vocabulary coverage | Minimum types for 10%, 25%, 50%, 90%, and 95% at both stages. See §6. |
| 6. Record observations and draw inferences | §9 connects the measurements to what they indicate about the sample. |
| 7. Clean the text and repeat the analyses | §§4–6 document the cleaning decisions and the two sets of results. |
| 8. Segment paragraphs into sentences | One sentence per line, with examples of how decimals, initials, and abbreviations were handled. See §7. |
| 9. Analyze and plot sentence and word lengths | §8 gives the units, summary statistics, graphs, and source tables. |
| 10. Prepare a detailed report | This walkthrough documents the methods and results. The companion report presents the findings and attribution. |

## 1. Language choice

Havyaka Kannada was the first choice. Requests for article text from Havyaka Vishwa and Oppanna returned HTTP 406 during collection, so we used the agreed fallback, standard written Kannada. The corpus contains Kannada Wikipedia articles. Its script filter identifies Kannada letters and marks, and the data carries no Havyaka dialect labels. The download failure establishes what we could retrieve from those sources during collection. The Havyaka Vishwa archive listed 18 installments in its story series when we checked, but the amount of usable text remained unknown. [Havyaka Vishwa archive](https://havyakavishwa.com/category/ankana/)

## 2. Exact source and sampling

The articles were originally published on Kannada Wikipedia. Hugging Face hosts Wikimedia’s processed Wikipedia dataset. Under **Subset**, choose `20231101.kn` for the **November 1, 2023 Kannada snapshot**. The collection script queried the dataset server’s `rows` endpoint against the `train` split. The first request returned 100 article records as JSON, with an ID, URL, title, and body text for each article. The URLs in the saved records lead back to the original articles. [Kannada Wikipedia website](https://kn.wikipedia.org/) · [Wikimedia dataset page](https://huggingface.co/datasets/wikimedia/wikipedia) · [Exact API request for the first 100 articles](https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config=20231101.kn&split=train&offset=0&length=100)

The snapshot contained **31,437 articles**. We used Python 3.12 and `requests` to download 16 batches of 100, at offsets 0, 2,000, 4,000, and so on through 30,000. That gives rows 0–99, 2,000–2,099, and the corresponding ranges through 30,000–30,099. This systematic sample makes the selection reproducible. The original row order can group related topics, so a spread of offsets alone does not establish representativeness. The script checked batch sizes, the server’s truncation flags, and uniqueness of all 1,600 article IDs. It saved the source records as UTF-8 JSON Lines, one object per line. [Collection script](analysis/collect.py) · [Saved source articles](analysis/articles.jsonl)

The article index gives the source URL and the location of each article’s sentences. For example, article ID `802`, **ಶಿವಮೊಗ್ಗ**, contributed 31 sentences starting at line 1 of the exported sentence file. A zero count and blank starting line mean the article contributed no sentences under the prose-selection rules. Of the 1,600 articles, 1,532 contributed to the final corpus. The cleaned paragraph file is 17.31 MiB. The assignment leaves the minimum corpus size open, so the report gives the article, paragraph, sentence, and token totals. [Article index](analysis/sources.csv) · [Example source article](https://kn.wikipedia.org/wiki/%E0%B2%B6%E0%B2%BF%E0%B2%B5%E0%B2%AE%E0%B3%8A%E0%B2%97%E0%B3%8D%E0%B2%97)

## 3. Baseline type–token experiment

A **token** is one occurrence under the chosen tokenization rule. A **type** is one distinct form. In `ಈ ಮನೆ ಈ ಊರು`, there are four tokens and three types because `ಈ` occurs twice. For the baseline, Python’s `str.split()` divided each downloaded article body at whitespace. `collections.Counter` counted each field, and the sum of the counts gave **947,596 tokens**. There were **247,870 unique fields**. The standalone hyphen appeared 2,634 times. A trailing comma also created a separate type whenever both the punctuated and unpunctuated versions occurred. The baseline measures these effects before applying the Kannada word rule. [Initial frequency table](analysis/initial_frequency.csv)

## 4. Cleaning, text format, and verification

The dataset supplied article bodies as text inside JSON, so Python could extract the `text` field directly. We applied these rules to the resulting source lines.

1. Use `unicodedata.normalize("NFC", ...)` to put canonically equivalent Unicode sequences in a consistent form. Remove zero-width joiners and non-joiners for counting consistency.
2. Use `regex` to remove URL patterns, short tag-like fragments, and bracketed numeric citations. Collapse repeated whitespace. Stop processing an article when a line matches a known reference or external-links heading such as `ಉಲ್ಲೇಖಗಳು`.
3. Retain a source line if it contains at least three Kannada word matches and ends in recognized sentence punctuation, with an optional closing quote or bracket. This filters many headings, category labels, and list fragments. A short or unpunctuated prose line can be lost, and a punctuated list entry can pass.
4. Deduplicate by exact equality after normalization and cleanup. This removed **1,417 repeated paragraphs**. The first occurrence was retained, and **17,927 paragraphs** remained. Near-duplicate wording can still occur.

Python wrote both text exports directly as **UTF-8 with LF line endings**. That satisfied the conversion purpose of `iconv` and `dos2unix` at write time. Strict UTF-8 decoding succeeded, and the byte check found zero carriage returns or NUL bytes. Libmagic reported `UTF-8 Unicode text, with very long lines` for both files. The Unix `file` executable was unavailable in the original environment, so that classification came from the libmagic Python binding. On a Unix/Linux machine with the utility installed, the equivalent assignment check is `file analysis/corpus.txt analysis/sentences.txt`. [Clean paragraph text](analysis/corpus.txt) · [Segmented text](analysis/sentences.txt) · [Analysis script](analysis/analyze.py)

## 5. Repeat the count with a Kannada tokenizer

The clean tokenizer matches a Kannada-script letter followed by consecutive Kannada letters or Kannada combining marks. Including the marks keeps dependent vowel signs with their words. For instance, `ಮತ್ತು,` contributes the type `ಮತ್ತು`. A space, digit, punctuation mark, or Latin letter ends a match. These characters may remain in the text export when useful for reading and segmentation, but the counts contain only matching Kannada-script forms. A suffix attached to a number can count separately, such as `ರಲ್ಲಿ` in `೨೦೨೩ರಲ್ಲಿ`.

We kept observed inflections, Kannada-script loanwords, and possible spelling variants as separate written forms. We applied Unicode normalization and counted spelling as observed because systematic spelling correction would require evidence for the intended form. Script matching alone cannot distinguish loanwords from native vocabulary or automatically identify dialect. We sorted both tables by decreasing frequency and broke ties by Unicode spelling order. [Clean frequency table](analysis/clean_frequency.csv)

| Measure | Initial whitespace count | Clean Kannada count |
|---|---:|---:|
| Token occurrences | 947,596 | 772,045 |
| Distinct written forms | 247,870 | 164,668 |
| Types per 100 tokens | 26.16 | 21.33 |

| Clean rank | Written form | Frequency |
|---:|---|---:|
| 1 | ಮತ್ತು | 17,952 |
| 2 | ಈ | 8,117 |
| 3 | ಒಂದು | 5,160 |
| 4 | ರಲ್ಲಿ | 4,551 |
| 5 | ಎಂದು | 4,119 |

## 6. Vocabulary coverage

Sort the types by frequency and sum the frequencies from the top of the table. Coverage at a given rank equals the cumulative count divided by the total tokens in that stage. We used `itertools.accumulate` to build the cumulative totals and `bisect_left` to find the first rank that reaches the required whole-token count. Each stage uses its own total as the denominator.

| Target share of tokens | Initial minimum types | Initial covered tokens | Clean minimum types | Clean covered tokens |
|---|---:|---:|---:|---:|
| 10% | 34 | 95,164 | 22 | 78,427 |
| 25% | 469 | 236,989 | 308 | 193,032 |
| 50% | 5,136 | 473,807 | 3,249 | 386,050 |
| 90% | 153,111 | 852,837 | 87,464 | 694,841 |
| 95% | 200,491 | 900,217 | 126,066 | 733,443 |

For the clean 50% target, half of 772,045 is 386,022.5, so the cumulative total must reach at least 386,023. The first 3,248 types cover 386,020. Rank 3,249 adds 30 occurrences, reaching 386,050. The two cumulative counts confirm the minimum for this sample. We checked the same cutoff condition for all ten stage-and-target combinations. These figures measure coverage on the corpus used to build the rankings. Coverage of a new article or genre would need a separate measurement. [Coverage table](analysis/coverage.csv)

## 7. Sentence segmentation

The script scans each retained paragraph for runs of `.`, `!`, `?`, `।`, or `॥`, or for a vertical bar preceded by whitespace and followed by whitespace or the end of the line. It keeps attached closing quotes and brackets with the preceding text. A lone period is treated as internal when it lies between digits, follows a known abbreviation or single-grapheme initial with text still to come, or follows a leading number that looks like a list marker. Only segments containing Kannada word matches are emitted. A final fragment with a Kannada word match is also emitted.

Spot checks showed that sentence 1 preserved the decimal `೧೩.೫೬`, sentence 2 preserved `ಕಿ.ಮೀ.`, and sentence 301 preserved `ಟಿ.ಪಿ.ಕೈಲಾಸ್`. Across all paragraphs, the Kannada word sequence before segmentation matched the sequence across the resulting sentences. This validates token preservation. Boundary accuracy remains unmeasured against a fully hand-labeled sample, and ambiguous quotation punctuation or unfamiliar abbreviations can still cause errors. [One sentence per line](analysis/sentences.txt) · [Article-to-sentence index](analysis/sources.csv)

## 8. Sentence and word lengths

Sentence length is the number of Kannada word tokens in a segmented line. Word length is the number of **extended grapheme clusters**, counted with the Unicode-aware `regex` pattern `\X`. For example, `ಮೀ` has two Unicode code points and one extended grapheme cluster. Word-length counts are weighted by token frequency. A form that occurs 100 times contributes 100 observations of its length.

| Measurement | Observations | Minimum | Mean | Median | Mode | Maximum |
|---|---:|---:|---:|---:|---:|---:|
| Kannada tokens per sentence | 66,008 | 1 | 11.70 | 10 | 8 | 119 |
| Grapheme clusters per word occurrence | 772,045 | 1 | 4.45 | 4 | 3 | 21 |

Matplotlib plotted each length against its frequency. The horizontal axis gives length in the relevant unit, and the logarithmic vertical axis shows common and rare lengths together. Eight-token sentences occurred 5,187 times. Three-cluster words accounted for 187,570 occurrences. [Sentence length counts](analysis/sentence_lengths.csv) · [Word length counts](analysis/word_lengths.csv)

![Sentence length distribution](analysis/sentence_lengths.png)

![Word length distribution](analysis/word_lengths.png)

## 9. Observations, inferences, and limits

| Observation | What it tells us |
|---|---|
| The cleaned count has 175,551 fewer tokens and 83,202 fewer types. | Prose selection, exact deduplication, and the tokenizer all changed the counts. The comparison measures their combined effect. |
| Half the clean tokens come from 3,249 types, about 1.97% of the observed vocabulary. | A small set of high-frequency written forms accounts for a large share of running text in this sample. |
| There are 108,021 single-occurrence types. Going from 90% to 95% coverage adds 38,602 types. | The vocabulary contains many rare written forms. A small fixed vocabulary would leave many of them outside its list. |
| The mean sentence length is 11.70 words and the median is 10, with observed lengths up to 119. | Longer segmented lines lift the average above the median. Boundary errors can also contribute to the longer tail. |

The findings depend on the Wikipedia sample, the line-level prose filter, and the definition of a word as a Kannada-script match. The counts describe observed written forms, including inflections and possible spelling variants. They are corpus statistics under those rules, and dialect frequencies or cross-genre conclusions would require other samples.

## 10. Reproduce the results and hand off to Phase 2

With Python 3.12, run the following commands from the project root. Once the packages are installed, the analysis uses the saved records and runs offline. It rewrites the derived text, tables, and graphs under `analysis/`.

```powershell
python -m pip install regex==2024.9.11 matplotlib==3.10.8
python analysis/analyze.py
```

To collect the same row ranges again, install `requests` and run `python analysis/collect.py`. The original sample used for these results is already in `analysis/articles.jsonl`. The saved outputs agree on **66,008 sentence lines** and **772,045 Kannada tokens**. Specifically, multiplying each sentence length by its frequency and adding the products gives 772,045, as do the sum of clean word frequencies and the count of word-length observations.

For Phase 2, `sentences.txt` provides segmented text and `sources.csv` provides article boundaries for document-level splits. `clean_frequency.csv` and `coverage.csv` can inform a vocabulary cutoff for embeddings or language models. Named entity recognition would require labels as a separate input. The text exports retain contextual punctuation and numbers that the Kannada word-frequency calculation excluded.

The article text is credited to Kannada Wikipedia contributors. The source index supplies article URLs and the derived text follows the dataset’s Creative Commons Attribution-ShareAlike 3.0 terms. [Dataset and attribution information](https://huggingface.co/datasets/wikimedia/wikipedia) · [Article source index](analysis/sources.csv) · [Detailed results report](analysis/report.md)

## Original assignment

1. Select a Language, preferably your mother tongue, or any other
Indian Language. Avoid English.

2. Form teams of four, based on chosen language. You will be
working throughout on the chosen language.

3. Collect a large text corpus for the selected language. If it
is not plain text, remove html/xml/other tags, remove headers if
any, extract/convert to plain text if it is in some other
format (such as Word Document, pdf, ...). Check with the 'file'
command on unix/linux, it should say "text". If encoding is
in UTF-16, convert it to UTF-8 using the 'iconv' command. If it has
cr-lf line terminators, use the 'dos2unix' command to convert it
to lf only. And so on.

4. Perform a Type-Token Analysis. The total number of Tokens you
got is known as the Size of the corpus. The total number of unique
word forms, called, Types, tells you how many different words you
have in the corpus. Count the frequency of occurrence of each Type.
Sort in decreasing order of frequency.

5. Perform a Coverage Analysis. This will tell you how many word
types are required to get a 10%, 25%, 50%, 90%, or 95% coverage
etc in the corpus.

6. Science involves Experimentation, Observation and Inference.
Avoid the tendency to do only the experiment part and leave the
observation and inference aspects to your teacher or boss! YOU
have to make critical observations YOURSELF, you will have to
draw meaningful and useful inferences YOURSELF. Go through the
output of your programs carefully. Record all the observations
carefully.

7. You may find, for example, that your initial analysis included
punctuation marks, special characters, words from other languages,
spelling errors, numbers and many other such things. Carefully
plan to deal with all such issues and repeat the above steps to get
better, cleaner data.

8. Segment paragraphs into Sentences. Note that the sentence
boundary marker (such as . or |) may also be used for other
purposes. Arrange sentences one per line.

9. Perform sentence length analysis and word length analysis, plot
graphs.

10. Prepare a detailed report of all the above steps.

Note: In the next phase, you will be continuing from here. You will
be developing word embeddings, building Language Models, training
Neural Networks, extracting Named Entities etc. Therefore, doing a
good job here is very important. The larger and cleaner the corpus
you build now, the better will be your results in the next phase.

Good Luck!
