
"""Train CPU word-level RNN, LSTM, GRU and causal Transformer language models."""

import argparse
import math
import time
from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .corpus import EOS, MODELS, OUTPUT, SEED, UNK, corpus, language_data, load_json, save_json

KINDS = ("RNN", "LSTM", "GRU", "Transformer")
WIDTH = 64
MAX_CONTEXT = 128
BATCH = 128
EPOCHS = 4


class LanguageModel(nn.Module):
    def __init__(self, kind, size):
        super().__init__()
        self.kind = kind
        self.size = size
        self.embedding = nn.Embedding(size + 1, WIDTH)
        nn.init.normal_(self.embedding.weight, std=0.08)
        self.dropout = nn.Dropout(0.10)
        self.output = nn.Linear(WIDTH, size)
        if kind == "Transformer":
            self.position = nn.Embedding(MAX_CONTEXT, WIDTH)
            layer = nn.TransformerEncoderLayer(
                WIDTH, 4, dim_feedforward=128, dropout=0.10, batch_first=True
            )
            self.sequence = nn.TransformerEncoder(layer, num_layers=2)
            self.register_buffer(
                "causal", torch.ones(MAX_CONTEXT, MAX_CONTEXT, dtype=torch.bool).triu(1),
                persistent=False,
            )
        else:
            unit = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}[kind]
            self.sequence = unit(WIDTH, WIDTH, batch_first=True)

    def forward(self, inputs, valid=None):
        features = self.dropout(self.embedding(inputs))
        if self.kind == "Transformer":
            length = inputs.size(1)
            positions = torch.arange(length, device=inputs.device)
            features = features + self.position(positions)
            features = self.sequence(features, mask=self.causal[:length, :length], is_causal=True)
        else:
            features, _ = self.sequence(features)
        if valid is not None:
            features = features[valid]
        return self.output(self.dropout(features))


def make_batches(sentences, bos):
    batches = []
    ordered = sorted(sentences, key=len)
    for offset in range(0, len(ordered), BATCH):
        sentences_in_batch = ordered[offset: offset + BATCH]
        length = len(sentences_in_batch[-1]) + 1
        if length > MAX_CONTEXT:
            raise ValueError("Extend MAX_CONTEXT before using longer sentences")
        inputs = torch.full((len(sentences_in_batch), length), bos, dtype=torch.long)
        targets = torch.full_like(inputs, -100)
        for row, sentence in enumerate(sentences_in_batch):
            inputs[row, 1:len(sentence) + 1] = torch.tensor(sentence)
            targets[row, :len(sentence) + 1] = torch.tensor([*sentence, EOS])
        valid = targets != -100
        batches.append((inputs, valid, targets[valid]))
    return batches


def epoch(model, batches, optimizer=None, seed=SEED, lexical=False):
    model.train(optimizer is not None)
    indices = range(len(batches))
    if optimizer is not None:
        indices = torch.randperm(len(batches), generator=torch.Generator().manual_seed(seed)).tolist()
    loss_sum = correct = targets_total = known_words = known_correct = lexical_correct = 0
    with torch.set_grad_enabled(optimizer is not None):
        for index in indices:
            inputs, valid, targets = batches[index]
            predictions = model(inputs, valid)
            loss = F.cross_entropy(predictions, targets)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            count = targets.numel()
            loss_sum += loss.item() * count
            hits = predictions.detach().argmax(dim=1) == targets
            known = (targets != UNK) & (targets != EOS)
            correct += hits.sum().item()
            known_correct += (hits & known).sum().item()
            lexical_correct += ((predictions.detach()[known, 2:].argmax(dim=1) + 2) == targets[known]).sum().item()
            known_words += known.sum().item()
            targets_total += count
    result = {
        "cross_entropy": loss_sum / targets_total,
        "perplexity": math.exp(loss_sum / targets_total),
        "top1_accuracy": correct / targets_total,
        "targets": targets_total,
    }
    if lexical:
        result.update(known_word_targets=known_words, known_word_top1=known_correct / known_words,
                      lexical_top1=lexical_correct / known_words)
    return result


def load_model(kind):
    checkpoint = torch.load(MODELS / f"{kind.lower()}.pt", map_location="cpu", weights_only=True)
    model = LanguageModel(kind, len(checkpoint["vocab"]))
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint["vocab"]


@torch.inference_mode()
def next_logits(model, prefix):
    inputs = [model.size, *prefix] if len(prefix) < MAX_CONTEXT else prefix[-MAX_CONTEXT:]
    return model(torch.tensor([inputs]))[0, -1]


def train(kinds):
    torch.set_num_threads(4)
    splits, _ = corpus()
    vocab, encoded = language_data(splits)
    batches = {split: make_batches(sentences, len(vocab)) for split, sentences in encoded.items()}
    MODELS.mkdir(parents=True, exist_ok=True)
    for kind in kinds:
        torch.manual_seed(SEED)
        model = LanguageModel(kind, len(vocab))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        history, best = [], float("inf")
        start = time.perf_counter()
        for iteration in range(1, EPOCHS + 1):
            training = epoch(model, batches["train"], optimizer, SEED + iteration)
            validation = epoch(model, batches["validation"])
            history.append({"epoch": iteration, "train": training, "validation": validation})
            print(f"{kind} epoch {iteration} validation PPL={validation['perplexity']:.2f}", flush=True)
            if validation["perplexity"] < best:
                best = validation["perplexity"]
                best_epoch = iteration
                best_state = deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        result = {
            "architecture": kind,
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": best_epoch,
            "history": history,
            "test": epoch(model, batches["test"], lexical=True),
            "seconds": round(time.perf_counter() - start, 1),
            "test_unknown_targets": sum(sentence.count(UNK) for sentence in encoded["test"]),
        }
        checkpoint = MODELS / f"{kind.lower()}.pt"
        temporary = checkpoint.with_suffix(".partial")
        torch.save({"state": best_state, "vocab": vocab}, temporary)
        temporary.replace(checkpoint)
        save_json(OUTPUT / f"{kind.lower()}.json", result)
        print(kind, result["test"], flush=True)


def evaluate_saved(kinds):
    torch.set_num_threads(4)
    splits, _ = corpus()
    vocab, encoded = language_data(splits)
    test = make_batches(encoded["test"], len(vocab))
    for kind in kinds:
        path = OUTPUT / (kind.lower() + ".json")
        result = load_json(path)
        model, saved_vocab = load_model(kind)
        if saved_vocab != vocab:
            raise ValueError("The checkpoint vocabulary and Phase 1 corpus differ")
        result["test"] = epoch(model, test, lexical=True)
        save_json(path, result)
        print(kind, result["test"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", nargs="+", choices=KINDS, default=KINDS)
    parser.add_argument("--evaluate-saved", action="store_true")
    args = parser.parse_args()
    (evaluate_saved if args.evaluate_saved else train)(args.kind)
