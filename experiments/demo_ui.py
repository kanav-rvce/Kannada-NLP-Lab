
"""Serve the Kannada model demo on the loopback interface."""

import json
import logging
import sys
import webbrowser
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

from .corpus import MODELS, OUTPUT, load_json, tokenize

STATIC = Path(__file__).resolve().parent / "web"
DEFAULT_PORT = 8765
MAX_BODY = 24000
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/ui.ttf": ("ui.ttf", "font/ttf"),
    "/kannada.ttf": ("kannada.ttf", "font/ttf"),
}
MODEL_LOCK = Lock()


@lru_cache
def load_joblib(filename):
    import joblib
    return joblib.load(MODELS / filename)


@lru_cache
def load_vectors(name):
    from gensim.models import KeyedVectors
    return KeyedVectors.load(str(MODELS / (name + ".kv")))


@lru_cache
def load_generator():
    import torch
    from .demo import best_neural
    from .neural import load_model
    torch.set_num_threads(2)
    kind = best_neural()
    model, vocabulary = load_model(kind)
    return kind, model, vocabulary


def results_file(name):
    path = OUTPUT / (name + ".json")
    return load_json(path) if path.is_file() else {}


def info():
    classification = results_file("classification").get("tfidf_svm", {})
    ner = results_file("ner").get("splits", {}).get("test", {}).get("crf", {}).get("micro", {})
    return {
        "available": (MODELS / "classification.joblib").is_file(),
        "testAccuracy": classification.get("accuracy"),
        "entityF1": ner.get("f1"),
        "corpusTokens": 772045,
        "corpusSentences": 66008,
    }


def predict(payload):
    if not isinstance(payload, dict):
        raise ValueError("Send a demonstration and Kannada text.")
    task, text = payload.get("task"), payload.get("text")
    if not isinstance(text, str) or not 1 <= len(text) <= 2000:
        raise ValueError("Enter between 1 and 2,000 characters.")
    words = tokenize(text)
    if not words:
        raise ValueError("Enter some Kannada text and try again.")

    if task == "classify":
        from .classification import LABELS, clean
        cleaned = clean(text)
        if not cleaned:
            raise ValueError("Enter Kannada article text after removing page headers.")
        prediction = load_joblib("classification.joblib").predict([cleaned])[0]
        return {"label": LABELS[prediction], "labels": list(LABELS.values())}

    if task == "neighbors":
        choice = payload.get("model", "skipgram")
        if choice not in ("cbow", "skipgram") or len(words) != 1:
            raise ValueError("Enter one Kannada word and choose CBOW or Skip-gram.")
        vectors = load_vectors(choice)
        if words[0] not in vectors:
            raise ValueError("That word is outside the trained vocabulary. Try one of the examples.")
        return {"items": vectors.most_similar(words[0], topn=8)}

    if task == "next":
        from .demo import ngram_predictions
        order = payload.get("model", "2")
        if order not in ("1", "2", "3"):
            raise ValueError("Choose a unigram, bigram, or trigram model.")
        return {"items": ngram_predictions(words, int(order), bundle=load_joblib("ngrams.joblib"))}

    if task == "ner":
        from .ner import predict_text
        return {"text": text, "entities": predict_text(load_joblib("ner.joblib"), text)}

    if task == "generate":
        from .demo import generate
        kind, model, vocabulary = load_generator()
        result = generate(model, vocabulary, text, steps=20, seed=42)
        return {**result, "model": kind}

    raise ValueError("Choose a demonstration from the menu.")


class DemoHandler(BaseHTTPRequestHandler):
    def reply(self, status, content, kind):
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy",
                         "default-src 'self'; base-uri 'none'; frame-ancestors 'none'; form-action 'self'")
        self.end_headers()
        self.wfile.write(content)

    def json(self, status, payload):
        self.reply(status, json.dumps(payload, ensure_ascii=False).encode("utf8"),
                   "application/json; charset=utf-8")

    def local_request(self):
        authority = f"127.0.0.1:{self.server.server_port}"
        host = self.headers.get("Host")
        origin = self.headers.get("Origin")
        return host == authority and origin in (None, "http://" + authority)

    def do_GET(self):
        if not self.local_request():
            self.json(403, {"error": "Open the local address printed by start.bat."})
            return
        path = urlsplit(self.path).path
        if path == "/api/info":
            self.json(200, info())
        elif path == "/favicon.ico":
            self.reply(204, b"", "image/x-icon")
        elif path in STATIC_FILES:
            name, kind = STATIC_FILES[path]
            self.reply(200, (STATIC / name).read_bytes(), kind)
        else:
            self.json(404, {"error": "Page not found."})

    def do_POST(self):
        if not self.local_request():
            self.json(403, {"error": "Open the local address printed by start.bat."})
            return
        if self.path != "/api/run":
            self.json(404, {"error": "Page not found."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= MAX_BODY:
                raise ValueError("Send up to 2,000 characters of Kannada text.")
            payload = json.loads(self.rfile.read(length))
            with MODEL_LOCK:
                output = predict(payload)
        except FileNotFoundError:
            self.json(503, {"error": "The saved model is missing. Run python -m experiments.run first."})
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.json(400, {"error": "Could not read the input. Try submitting it again."})
        except ValueError as error:
            self.json(400, {"error": str(error)})
        except Exception:
            logging.exception("Model inference failed")
            self.json(500, {"error": "The model could not run. Check the start.bat window for details."})
        else:
            self.json(200, output)


def serve(open_browser=True):
    try:
        server = ThreadingHTTPServer(("127.0.0.1", DEFAULT_PORT), DemoHandler)
    except OSError as error:
        if getattr(error, "winerror", None) != 10048:
            raise
        server = ThreadingHTTPServer(("127.0.0.1", 0), DemoHandler)
    with server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"Kannada NLP Lab is running at {url}", flush=True)
        if open_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    serve(open_browser="--no-browser" not in sys.argv[1:])
