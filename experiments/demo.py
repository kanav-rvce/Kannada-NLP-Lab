
"""Run the trained Kannada models on your own text or generate the report examples."""

import argparse
import json

import joblib
import torch
from gensim.models import KeyedVectors

from .classification import LABELS, clean
from .corpus import EOS, MODELS, OUTPUT, SEED, UNK, corpus, load_json, save_json, tokenize
from .ner import predict_text
from .neural import KINDS, load_model, next_logits
from .ngrams import NGram

PROMPTS = ("ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ", "ಭಾರತದ ಇತಿಹಾಸದಲ್ಲಿ", "ಕನ್ನಡ ಸಾಹಿತ್ಯದಲ್ಲಿ")


def ngram_predictions(prefix, order, limit=5, bundle=None):
    if bundle is None:
        bundle = joblib.load(MODELS / "ngrams.joblib")
    vocab = bundle["vocab"]
    ids = {word: index for index, word in enumerate(vocab)}
    model = NGram(bundle["counts"], order, bundle["strengths"][order])
    first, second = ([model.bos, model.bos] + [ids.get(word, UNK) for word in prefix])[-2:]
    probabilities = [(vocab[i], model.probability(first, second, i)) for i in range(2, len(vocab))]
    return sorted(probabilities, key=lambda row: (-row[1], row[0]))[:limit]


def best_neural():
    def validation_score(kind):
        result = load_json(OUTPUT / f"{kind.lower()}.json")
        return min(row["validation"]["perplexity"] for row in result["history"])
    return min(KINDS, key=validation_score)


def generate(model, vocab, text, steps, seed):
    prompt = tokenize(text)
    ids = {word: index for index, word in enumerate(vocab)}
    prefix = [ids.get(word, UNK) for word in prompt]
    generator = torch.Generator().manual_seed(seed)
    output = []
    for step in range(steps):
        logits = next_logits(model, prefix) / .85
        logits[UNK] = -torch.inf
        if step < min(5, steps):
            logits[EOS] = -torch.inf
        values, indices = logits.topk(15)
        position = torch.multinomial(values.softmax(0), 1, generator=generator).item()
        selected = indices[position].item()
        if selected == EOS:
            break
        prefix.append(selected)
        output.append(vocab[selected])
    return {"prompt": " ".join(prompt), "continuation": " ".join(output),
            "new_words": len(output), "ended_with_eos": len(output) < steps}


def examples():
    neural_kind = best_neural()
    neural, vocab = load_model(neural_kind)
    ngrams = load_json(OUTPUT / "ngrams.json")["models"]
    order = min(map(int, ngrams), key=lambda i: ngrams[str(i)]["validation"]["perplexity"])
    continuations = [generate(neural, vocab, prompt, 20, SEED + index)
                     for index, prompt in enumerate(PROMPTS)]
    corpus_splits, _ = corpus()
    training = set(corpus_splits["train"])
    continuations_as_tokens = [row["continuation"].split() for row in continuations]
    unigram = [word for sentence in continuations_as_tokens for word in sentence]
    bigram = [pair for sentence in continuations_as_tokens for pair in zip(sentence, sentence[1:])]
    for row in continuations:
        row["exact_training_sentence"] = tuple(tokenize(row["prompt"] + " " + row["continuation"])) in training
    ner_text = "ರಾಮಚಂದ್ರ ಅವರು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರತೀಯ ವಿಜ್ಞಾನ ಸಂಸ್ಥೆಗೆ ಭೇಟಿ ನೀಡಿದರು."
    clf_text = "ಭಾರತ ಕ್ರಿಕೆಟ್ ತಂಡವು ಅಂತಿಮ ಪಂದ್ಯದಲ್ಲಿ ಗೆದ್ದು ವಿಶ್ವಕಪ್ ಪ್ರಶಸ್ತಿ ಪಡೆಯಿತು."
    return {
        "selected_neural_model": neural_kind, "ngram_order": order,
        "next_word_examples": [{"prompt": prompt, "predictions": ngram_predictions(tokenize(prompt), order)}
                               for prompt in PROMPTS],
        "generation": continuations, "distinct_1": len(set(unigram)) / len(unigram),
        "distinct_2": len(set(bigram)) / len(bigram),
        "ner_example": {"text": ner_text, "predictions": predict_text(joblib.load(MODELS / "ner.joblib"), ner_text)},
        "classification_example": {"text": clf_text, "prediction":
            LABELS[joblib.load(MODELS / "classification.joblib").predict([clean(clf_text)])[0]]},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    neighbors = commands.add_parser("neighbors")
    neighbors.add_argument("word")
    neighbors.add_argument("--model", choices=("cbow", "skipgram"), default="skipgram")
    nxt = commands.add_parser("next")
    nxt.add_argument("text")
    nxt.add_argument("--order", type=int, choices=(1, 2, 3), default=3)
    gen = commands.add_parser("generate")
    gen.add_argument("text")
    gen.add_argument("--model", choices=KINDS)
    gen.add_argument("--steps", type=int, default=20)
    gen.add_argument("--seed", type=int, default=SEED)
    commands.add_parser("ner").add_argument("text")
    commands.add_parser("classify").add_argument("text")
    commands.add_parser("examples")
    args = parser.parse_args()
    torch.set_num_threads(2)

    if args.task == "neighbors":
        words = tokenize(args.word)
        model = KeyedVectors.load(str(MODELS / f"{args.model}.kv"))
        if len(words) != 1 or words[0] not in model:
            parser.error("provide one Kannada word in the fitted embedding vocabulary")
        result = model.most_similar(words[0], topn=8)
    elif args.task == "next":
        result = ngram_predictions(tokenize(args.text), args.order)
    elif args.task == "generate":
        if not tokenize(args.text) or not 1 <= args.steps <= 100:
            parser.error("provide a Kannada prompt and 1–100 steps")
        kind = args.model or best_neural()
        model, vocab = load_model(kind)
        result = generate(model, vocab, args.text, args.steps, args.seed)
    elif args.task == "ner":
        result = predict_text(joblib.load(MODELS / "ner.joblib"), args.text)
    elif args.task == "classify":
        text = clean(args.text)
        if not text:
            parser.error("provide Kannada text to classify")
        result = LABELS[joblib.load(MODELS / "classification.joblib").predict([text])[0]]
    else:
        result = examples()
        save_json(OUTPUT / "examples.json", result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
