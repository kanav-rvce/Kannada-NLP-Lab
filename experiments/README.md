
# Kannada NLP experiments

These experiments reuse the standard Kannada Wikipedia corpus prepared in Phase 1. The original assignment and each phase report are linked below.

| Phase | Evidence |
|---|---|
| 1. Corpus preparation | [Corpus walkthrough](../phase1.md) |
| 2. Word embeddings | [CBOW and Skip-gram](../phase2.md) |
| 3. Language modelling | [Unigram, bigram, and trigram models](../phase3.md) |
| 4. Neural networks | [RNN, LSTM, GRU, and causal Transformer](../phase4.md) |
| 5. Applications | [Named entities, classification, and generation](../phase5.md) |

## Reproduce the experiments

Use Python 3.12. Run the commands from the project root. The run uses the saved Phase 1 sentence and article files. Its first step downloads and checks the Kannada benchmark files for Phase 5. Subsequent runs reuse the verified cache. Neural training runs on a CPU and can take several minutes per architecture. The generated files are in `experiments/output/`, with loadable checkpoints in `experiments/output/models/`.

```powershell
python -m pip install -r experiments/requirements.txt
python -m experiments.run
```

To run one stage, use `python -m experiments.embeddings`, `python -m experiments.ngrams`, `python -m experiments.neural`, `python -m experiments.ner`, or `python -m experiments.classification`. Before training the supervised models by themselves, run `python -m experiments.benchmarks`. For reproducible standalone Word2Vec runs, set `$env:PYTHONHASHSEED = '42'` before launching Python.

## Try the trained models

On Windows, open [start.bat](../start.bat) to launch the browser demo. Choose a tool and click an example or enter your own Kannada text. The UI runs on this computer and uses the saved checkpoints. Run [stop.bat](../stop.bat) to stop the session. For the original terminal prompt, run `.\start.bat --terminal` and type `exit` when you finish.

```powershell
$env:PYTHONIOENCODING = 'utf-8'
python -m experiments.demo neighbors 'ಕ್ರಿಕೆಟ್' --model skipgram
python -m experiments.demo next 'ಕರ್ನಾಟಕದ ರಾಜಧಾನಿ' --order 2
python -m experiments.demo ner 'ರಾಮಚಂದ್ರ ಅವರು ಬೆಂಗಳೂರಿನಲ್ಲಿ ಭಾರತೀಯ ವಿಜ್ಞಾನ ಸಂಸ್ಥೆಗೆ ಭೇಟಿ ನೀಡಿದರು.'
python -m experiments.demo classify 'ಭಾರತ ಕ್ರಿಕೆಟ್ ತಂಡವು ಅಂತಿಮ ಪಂದ್ಯದಲ್ಲಿ ಗೆದ್ದು ವಿಶ್ವಕಪ್ ಪ್ರಶಸ್ತಿ ಪಡೆಯಿತು.'
python -m experiments.demo generate 'ಕನ್ನಡ ಸಾಹಿತ್ಯದಲ್ಲಿ' --steps 20 --seed 42
python -m experiments.demo examples
```

`examples` writes the documented predictions and continuations to `experiments/output/examples.json`. The Phase 2–4 experiments use fixed article splits listed in `experiments/output/split.json`. The Phase 5 download script records the dataset revisions and SHA-256 checksums. The benchmark cache and local model files are excluded from Git. The training code and results are kept with the project. [Benchmark download script](benchmarks.py) · [Article split](output/split.json)
