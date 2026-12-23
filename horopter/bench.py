# SPDX-License-Identifier: MIT
"""The same requests on any machine: latency, memory, and answers against a reference.

    python -m horopter.bench --model jmccardle/horopter-0.4B --adapters clause,nli --no-fast --device cpu --out ref.json
    python -m horopter.bench --model jmccardle/horopter-0.4B --adapters clause,nli --ref ref.json --out orin.json
    python -m horopter.bench --url http://host:8420 --ref ref.json                       # a running server

Times are wall ms around decide(), median of --reps: cached = the state was sent before; new = never seen; ahead = the
question after put_state() has already encoded a new state. The first requests of each size are not timed (warm-up).
The reference for answers is the plain path on a CPU in full precision (first command)."""
import argparse
import json
import platform
import statistics
import sys
import time

TEXTS = [
    "Refunds are allowed within 30 days of purchase if the item is unopened. The lamp was bought 12 days ago and the box is "
    "still sealed. The customer has no receipt but paid by card.",
    "The bridge opened in 1932 after eight years of work. It carries two rail lines and eight lanes of traffic. A toll is "
    "charged only for southbound cars.",
    "Patient reports mild headache since Monday. No fever, no nausea. Takes ibuprofen when needed. Allergic to penicillin.",
    "Robot 7 stopped at the loading dock at 14:05. Its battery was at 11 percent. The left gripper reported a fault and "
    "the crate was left on the belt.",
]
STATEMENTS = ["The item may be returned.", "The box has been opened.", "Northbound cars pay a toll.", "The bridge is older than "
              "50 years.", "The patient has a fever.", "The patient can take penicillin.", "The battery was low.",
              "The crate was delivered.", "The text is about a legal case."]
QUESTIONS = {
    "paid": {"type": "noul", "instructions": "Is a payment mentioned?"},
    "topic": {"type": "choice", "instructions": "What is the text about?",
              "criteria": {"shop": "A purchase or a shop policy.", "health": "A patient or a treatment.",
                           "machine": "A machine or a robot.", "place": "A building or a place."}},
    "fault": {"type": "noul", "instructions": "Does the text report that something went wrong?"},
    "number": {"type": "noul", "instructions": "Does the text give a number of days?"},
}


def answer_set():
    """[(state, questions)]: short texts and one long state."""
    out = []
    for t in TEXTS + [" ".join(TEXTS)]:
        qs = {f"s{i}": {"type": "noul", "instructions": f"According to the text, is this true? {s}"}
              for i, s in enumerate(STATEMENTS)}
        out.append((t, {**qs, **QUESTIONS}))
    return out


def probs(ans):
    return [ans["noul"], 1 - ans["noul"]] if "noul" in ans else list(ans["probabilities"].values())


def state_of(h, n, k):
    """A state of about n tokens; k makes it one the cache has not seen."""
    unit = " ".join(TEXTS)
    per = state_of.per = getattr(state_of, "per", None) or h.tokenize(unit)["state_tokens"]
    words = (unit + " ").split(" ")
    text = (" ".join(words) * (n // per + 1)).split(" ")
    return f"Record {k}. " + " ".join(text[: int(len(text) * (n - 6) / (per * (n // per + 1)))])


def memory():
    """Resident memory of this process now and at its peak, and the GPU memory torch holds, in GB."""
    out = {}
    try:
        for line in open("/proc/self/status"):
            if line.startswith(("VmRSS", "VmHWM")):
                out[{"VmRSS": "rss_gb", "VmHWM": "peak_rss_gb"}[line[:5]]] = round(int(line.split()[1]) / 2 ** 20, 2)
    except OSError:
        pass
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available() and torch.cuda.is_initialized():
        out["gpu_reserved_gb"] = round(torch.cuda.max_memory_reserved() / 2 ** 30, 2)
    return out


def device_name(health):
    if "cuda" in health.get("device", "") and "torch" in sys.modules:
        return sys.modules["torch"].cuda.get_device_name()
    try:
        return next(x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo") if x.startswith("model name"))
    except (OSError, StopIteration):
        return platform.processor() or platform.machine()


def run(h, lengths, reps, adapters):
    q = list(QUESTIONS.items())
    work = [("2 questions", dict(q[:2]), None)] + [(f"4 questions, {a}", dict(q), a) for a in adapters[:1]]
    cells, k = {}, 0
    can_put = h.health().get("fast") is not None
    for n in lengths:
        for name, qs, ad in work:
            model = f"horopter-{ad}" if ad else None
            t = {"cached": [], "new": [], **({"ahead": []} if can_put else {})}
            for mode in t:
                for i in range(reps + 2):               # two untimed
                    k += 1 if mode != "cached" or i == 0 else 0
                    s = state_of(h, n, k)
                    if mode == "ahead":
                        h.put_state(s)
                    t0 = time.perf_counter()
                    h.decide(s, questions=qs, model=model)
                    if i >= 2:
                        t[mode].append((time.perf_counter() - t0) * 1000)
            cells[f"{name} | {n}"] = {m: round(statistics.median(v), 1) for m, v in t.items()}
            print(f"  {name:28s} {n:5d} tokens  " + "  ".join(f"{m} {v}" for m, v in cells[f'{name} | {n}'].items()), flush=True)
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="jmccardle/horopter-0.4B")
    ap.add_argument("--url", default=None, help="measure a running server instead of loading a model")
    ap.add_argument("--device", default=None, choices=["cuda", "cpu"])
    ap.add_argument("--fast", action=argparse.BooleanOptionalAction, default=None, help="as for the server")
    ap.add_argument("--slots", type=int, default=3)
    ap.add_argument("--threads", type=int, default=None, help="CPU threads")
    ap.add_argument("--adapters", default="", help="comma list; the first is timed, all are checked against --ref")
    ap.add_argument("--lengths", default="150,500,2000", help="state lengths in tokens; '' = answers only")
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--ref", default=None, help="a result of an earlier run: compare the answers")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    ads = [x for x in a.adapters.split(",") if x]
    import horopter
    t0 = time.perf_counter()
    if a.url:
        h = horopter.connect(a.url)
    else:
        import torch
        if a.threads:
            torch.set_num_threads(a.threads)
        h = horopter.local(a.model, device=a.device, fast=a.fast, slots=a.slots, adapters=ads or None)
    hl = h.health()
    res = {"version": horopter.__version__, "model": hl["p"] or hl["trunk"], "where": a.url or device_name(hl), "device": hl["device"],
           "fast": hl["fast"], "load_s": round(time.perf_counter() - t0, 1)}
    print(json.dumps(res), flush=True)
    res["answers"] = {f"{ad or 'default'}/{i}/{q}": [round(x, 4) for x in probs(v)]
                      for ad in [None] + ads for i, (s, qs) in enumerate(answer_set())
                      for q, v in h.decide(s, questions=qs, model=ad and f"horopter-{ad}")["answers"].items()}
    res["ms"] = run(h, [int(x) for x in a.lengths.split(",") if x], a.reps, ads)
    if not a.url:
        res["memory"] = memory()
        print("memory", json.dumps(res["memory"]))
    if a.ref:
        ref = json.load(open(a.ref))
        both = [k for k in res["answers"] if k in ref["answers"]]
        if ref["model"] != res["model"]:
            print(f"warning: the reference is another model ({ref['model']})")
        top = lambda p: max(range(len(p)), key=p.__getitem__)  # noqa: E731
        flips = [k for k in both if top(res["answers"][k]) != top(ref["answers"][k])]
        dp = max(abs(x - y) for k in both for x, y in zip(res["answers"][k], ref["answers"][k]))
        margin = lambda k: round(sorted(ref["answers"][k])[-1] - sorted(ref["answers"][k])[-2], 4)  # noqa: E731
        res["against_ref"] = {"answers": len(both), "changed": {k: margin(k) for k in flips}, "max_dp": round(dp, 4)}
        print(f"answers changed: {len(flips)} of {len(both)} (their margin in the reference: {[margin(k) for k in flips]}); "
              f"largest probability difference {dp:.4f}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
