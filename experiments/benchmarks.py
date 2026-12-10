
"""Fetch the exact Kannada benchmark files used by the Phase 5 models."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import file_digest, sha256
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

DATA = Path(__file__).resolve().parent / "data"
NER_SOURCE = "https://huggingface.co/datasets/ai4bharat/naamapadam/resolve/f0d94815774194296f7e6174d3c1ea66a497801f/kn"
NEWS_SOURCE = "https://huggingface.co/datasets/mteb/IndicNLPNewsClassification/resolve/0cc95e539767c385d0b7432ea6e4a71bc347159d/kn"
FILES = {
    "ner_train": (NER_SOURCE + "/train/0000.parquet", "85455ba85de633a723c7d8646f6e6c6880f73f34c015920290973986bdc6de10"),
    "ner_validation": (NER_SOURCE + "/validation/0000.parquet", "217f74d27af337925ef972a920fa3438b1004b5e8701fe30aef62caf7d002930"),
    "ner_test": (NER_SOURCE + "/test/0000.parquet", "f08e6bd6bba49336ee2ef0863891b49ebdf7bceaadff6f0d4963f6dd87de23aa"),
    "news_train": (NEWS_SOURCE + "/train-00000-of-00001.parquet", "8e6882999c1a212b0bce1d6c2ed1493d19466b8a33f9b195a1ae2e1fa82f8a53"),
    "news_test": (NEWS_SOURCE + "/test-00000-of-00001.parquet", "32c9a0cc95e34e4bb6ff42f7c39138c23727d8b5a2b2e093412f0309909b46ca"),
}


def digest(path):
    with path.open("rb") as file:
        return file_digest(file, sha256).hexdigest()


def fetch(name):
    url, expected = FILES[name]
    DATA.mkdir(exist_ok=True)
    path = DATA / (name + ".parquet")
    if path.exists() and digest(path) == expected:
        return path
    temporary = path.with_suffix(".partial")
    with urlopen(url, timeout=90) as source, temporary.open("wb") as destination:
        copyfileobj(source, destination)
    if digest(temporary) != expected:
        raise ValueError(f"Checksum mismatch for {name}")
    temporary.replace(path)
    return path


if __name__ == "__main__":
    with ThreadPoolExecutor(max_workers=5) as executor:
        for path in executor.map(fetch, FILES):
            print(path.name, path.stat().st_size, flush=True)
