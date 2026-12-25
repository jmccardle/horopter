# Horopter

<p align="center"><img src="https://raw.githubusercontent.com/jmccardle/horopter/main/assets/thesaurus_opticus_1572_titlepage.jpg" width="420" alt="Title page of Opticae thesaurus (Basel, 1572)"></p>

> *Horopter*: the set of points that both eyes see as one.

Code: MIT (`LICENSE`). Weights, data recipe and docs: CC BY-NC-SA 4.0 (research, non-commercial). Weights: [horopter-0.4B](https://huggingface.co/jmccardle/horopter-0.4B), [horopter-1B](https://huggingface.co/jmccardle/horopter-1B) (beta-3, 2026-11-04).

Horopter is an encoder-only *decision model*. Give it a **state** (a document, a record or a JSON object) and typed **questions** about it (yes/no, choose one, score on a scale). It answers them in one pass, and for every answer it also returns:

- **evidence:** whole-word spans in the state that support or refute each option;
- **relation:** whether the state bears on the question at all, and with what stance (support / refute / undetermined);
- **abstention:** a calibrated probability that the answer is wrong, with a reason (`unrelated`, `model_uncertainty`).

The state is encoded once, without seeing any question, and cached. Each question reads that cached state, so:
- adding a question never changes the answers to the others;
- asking many questions about one state costs about one encoding.

Built on [Ettin](https://huggingface.co/jhu-clsp/ettin-encoder-1b) encoders (400M and 1B), from Fight Fire with Fire Robotics.

## Quick start

```bash
pip install "horopter[torch]"
```

```python
import horopter
from horopter import Noul, Choice, Score

h = horopter.local("jmccardle/horopter-0.4B")      # the model in this process (first use downloads ~0.8 GB)
decisions = h.decide("The capital of France is Paris", questions=[
    Noul("is the given answer correct?"),
    Choice("what subject teaches this?", ["History class", "Science class", "Math class"]),
    Score("What grade level is this?", ["elementary", "primary", "secondary"])])
decisions
# [
# <NoulAnswer "is the given answer correct?", yes: 0.82, support: 0.95, refute: 0.04, undetermined: 0.01>
# <ChoiceAnswer "what subject teaches this?", "History class", confidence: 0.87>
# <ScoreAnswer "What grade level is this?", "elementary": 0.22, "primary": 0.42, "secondary": 0.36>
# ]
```

`Noul` is a yes/no question, `Choice` picks one label, and `Score` places the state on an ordered scale, lowest first. The answers come back in the same order:

```python
yes_no, subject, grade = decisions
yes_no.noul                  # 0.82: the probability of yes
subject.choice               # "History class"
grade.probabilities          # {"elementary": 0.22, "primary": 0.42, "secondary": 0.36}
for a in decisions:
    a.p_wrong, a.relation    # the probability that the answer is wrong; how the state bears on each option
```

Name the questions to look answers up by name, and pass `{label: description}` when a label needs explaining:

```python
d = h.decide("Refunds within 30 days. The lamp was bought 12 days ago.", {
    "refund": Noul("Is a refund allowed?"),
    "team": Choice("Which team handles this?", {"billing": "payments and refunds", "shipping": "delivery and tracking"})})
d["refund"].noul, d["team"].choice                 # (0.92, "billing")
```

To use a model on another machine, replace `horopter.local(...)` with `horopter.connect("http://127.0.0.1:8420")`; the rest of the code stays the same. `help(horopter.NoulAnswer)` and the other classes explain every value. Fields, evidence spans and the JSON format: [docs/API.md](docs/API.md#from-python); end-to-end patterns (grounded verification, field extraction, extract-then-compute, calibrated cascades, decomposed rule checks): [docs/USE_CASES.md](docs/USE_CASES.md).

### Install options

| install | what you get |
|---|---|
| `pip install horopter` | the HTTP client (`horopter.connect`), standard library only: no model, no torch |
| `pip install "horopter[client]"` | the client with httpx (connection pooling) |
| `pip install "horopter[torch]"` | the model in your process (`horopter.local`, `horopter.load`) |
| `pip install "horopter[server]"` | the model plus the HTTP server (`python -m horopter.server`) |

### Server and speed

Server: `python -m horopter.server --model jmccardle/horopter-0.4B --port 8420` (add `--device cpu` on a machine without a GPU). That serves the trunk alone. Add adapters by name, `--adapters evidence,extract`, or route between your own (`--router`); only the adapters named are downloaded. The bundled router and its six family adapters (`--router router`) are a worked example. Train adapters and a router for your own tasks: [docs/ADAPTERS.md](docs/ADAPTERS.md). It speaks Jev's System One format (`/v1/systemone`: typed questions) and Cloudflare's Clairic format (`/v1/clairic`: typed field extraction), with both in one request at `/v1/horopter`. Walkthrough: [docs/API.md](docs/API.md); spec: [docs/openapi.json](docs/openapi.json).

The library and the server pick the fastest path the machine supports: 3–19× faster than the plain path on a GPU, and on a CPU a state asked about again costs only its question tokens. `fast=True` / `--fast` insists on it, `fast=False` / `--no-fast` turns it off. If the state is known before the question, `h.put_state(state)` encodes it ahead of time. `python -m horopter.bench` measures latency, memory and answers on your machine. Measurements, settings and memory are in [docs/FAST_PATH.md](docs/FAST_PATH.md).

## Status

Beta-3, **2026-11-04**: [horopter-0.4B](https://huggingface.co/jmccardle/horopter-0.4B) (`horopter-0.4b-20261104`) and [horopter-1B](https://huggingface.co/jmccardle/horopter-1B) (`horopter-1b-20261104`). Router + adapters, one pass:

| | Horopter 1B | Horopter 0.4B | horopter-1b-20261020 (first release) | best 4–9B decoder we tested |
|---|---|---|---|---|
| grounding (LLM-AggreFact balanced accuracy) | 75.2 | 75.0 | 75.7 | 77.2 |
| 4-way relation (macro-F1) | 78.9 | 77.0 | 78.6 | 75.3 |
| multi-step policy decisions (JevBench hard) | 40.5 | 39.6 | 40.5 | 64.0 |
| real rule text, ShARC 4-way (yes / no / irrelevant / more info) ¹ | 82.3 | 78.6 | 54.3 | 64.8 (Qwen3-30B-A3B) |

¹ Beta-3 trains on ShARC's training split, in this same prompt format. The 82.3 and 78.6 are on its dev split, which shares no rule text with train: held out, but not a new distribution. The first release was not trained on ShARC, and the decoder was used as released, so this row is not a like-for-like comparison.

The full tables and limits are in the model cards.
- Grounding and relation are level with 4–9B decoders.
- Multi-step policy decisions on real text trail them by about 20 points.
- Beta-3 adds rule-application data whose outcome is "more information needed" or "does not apply". The first release almost never gave those answers on real rule text.
- The model repos also bundle an `extract` adapter for `fields` requests.

The first release (2026-10-20) stays available as the HF revisions `horopter-0.4b-20261020` and `horopter-1b-20261020`, e.g. `horopter.load("jmccardle/horopter-1B@horopter-1b-20261020")`. Recipes: [beta-2](training/recipes/beta2.md), [beta-3](training/recipes/beta3.md); data for the next version: [prod4](training/recipes/prod4.md).

## Layout

```
horopter/     model, packing, losses, runtime (adapters), evidence, abstention, fields (typed extraction), api + server (wire format)
horopter/fast/  fast path: state cache, CUDA graphs, block-sparse state attention, all adapters in one pass
training/     joint trainer, adapter / evidence trainers, abstention head fit, data builders, recipes/beta2.md and beta3.md
eval/         benchmark scorers (E37 bench, E40 rule evals) and the HTTP client
scripts/      export_hf.py: training checkpoint -> HF layout
tests/        parity against the research code; fast path against the release path
docs/         release plan, porting notes (docs/PORTING.md), fast path (docs/FAST_PATH.md)
assets/       theme art (public domain)
```

## Credits

Title page of *Opticae thesaurus* (Friedrich Risner ed., Basel 1572), Bayerische Staatsbibliothek; public domain (Wikimedia Commons, `Thesaurus_opticus_Titelblatt.jpg`).
