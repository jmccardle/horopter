# SPDX-License-Identifier: MIT
"""E43 data: LFM2.5-24B-A2B (Q8_0, llama-server on the Xaviers) writes short documents that contain one value of a
category; programmatic checks split them into high / low quality; then a sample of good rows is corrupted slightly.

    python gen.py gen --n 300            -> data/raw.jsonl (every generation, with its quality verdict)
    python gen.py corrupt --n 50         -> data/corrupt_raw.jsonl
    python gen.py decoy --n 60           -> data/decoy_raw.jsonl (two same-type values in different roles)
    python gen.py build                  -> data/high.jsonl, data/low.jsonl (one row per question, Horopter-ready)

Endpoints: E43_LLM (comma list of llama-server base URLs; required), E43_SLOTS slots each (default 4).
"""
import argparse
import json
import os
import random
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cats import CATS, DATA, clean, valid  # noqa: E402

URLS = [u for u in os.environ.get("E43_LLM", "").split(",") if u]
SLOTS = int(os.environ.get("E43_SLOTS", "4"))

GENRES = ["customer support email", "invoice", "shipping notification", "chat message thread", "web form submission",
          "server log excerpt", "contract clause", "meeting notes", "receipt", "IT helpdesk ticket", "CRM record",
          "hotel booking confirmation", "bank notice", "job application", "warranty registration", "SMS message",
          "network configuration note", "press release", "event invitation", "insurance claim"]
REGIONS = ["United States", "United Kingdom", "Germany", "France", "India", "Japan", "Brazil", "Nigeria", "Canada",
           "Australia", "Mexico", "Spain", "Italy", "Netherlands", "Poland", "South Korea", "Kenya", "Sweden",
           "Turkey", "Philippines", "Egypt", "Vietnam", "Argentina", "Ireland", "Switzerland"]

GEN_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}, "value": {"type": "string"},
                                               "cue": {"type": "string"}},
              "required": ["text", "value", "cue"]}
COR_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"}, "value_as_written": {"type": "string"},
                                               "change": {"type": "string"}},
              "required": ["text", "value_as_written", "change"]}
CORRUPTIONS = ["omit one symbol inside the value (for example a dash, dot, '@', ':' or '+')",
               "insert one stray space inside the value",
               "break or misspell the label that introduces the value (for example 'Phone:' -> 'Phnoe' or remove "
               "the colon)", "remove the label that introduces the value, leaving the value bare",
               "join the value to the neighbouring word with no space",
               "replace one separator in the value with a different one"]

_lock = threading.Lock()
_rr = [0]


def chat(messages, schema, temperature=0.9, max_tokens=700):
    with _lock:
        url = URLS[_rr[0] % len(URLS)]
        _rr[0] += 1
    for attempt in range(12):                     # a crashed server restarts in ~1 min (lfm_serve.sh)
        try:
            r = requests.post(f"{url}/v1/chat/completions", timeout=300, json={
                "model": "lfm", "messages": messages, "temperature": temperature, "max_tokens": max_tokens,
                "response_format": {"type": "json_schema", "json_schema": {"name": "out", "schema": schema}}})
            r.raise_for_status()
            return json.loads(r.json()["choices"][0]["message"]["content"]), url
        except Exception as e:  # noqa: BLE001
            err = e
            time.sleep(15)
    return {"_error": str(err)}, url


def gen_prompt(cat, rnd):
    desc = CATS[cat][0]
    others = rnd.sample([c for c in CATS if c != cat], 2)
    return (f"Write, in English, a realistic {rnd.choice(GENRES)} from {rnd.choice(REGIONS)} (use that country's "
            f"formats for numbers, addresses and dates), 40 to 140 words. It must contain "
            f"exactly one {desc}, introduced naturally (with or without a label). Also include, where natural, "
            f"other details such as {CATS[others[0]][0]} or {CATS[others[1]][0]}, but no second {desc}. "
            f"Invent all details; do not use placeholders like [Name] or XXX.\n"
            f"Return JSON: text = the document; value = the {desc} exactly as it appears in the text, character for "
            f"character; cue = the word or label just before the value in the text, or empty if none.")


def check(cat, o):
    """-> list of quality problems (empty = high quality)."""
    if "_error" in o:
        return ["llm_error"]
    t, v = clean(o.get("text", "")), clean(o.get("value") or "").strip()
    probs = []
    if not v:
        probs.append("empty_value")
    elif v not in t:
        probs.append("value_not_verbatim")
    if v and not valid(cat, v):
        probs.append("value_fails_format")
    n = len(t.split())
    if n < 25 or n > 220:
        probs.append(f"length_{n}")
    if re.search(r"\[[A-Z][a-z ]+\]|X{3,}|lorem ipsum|<[a-z_]+>", t):
        probs.append("placeholder")
    if cat == "given_name" and v and " " in v:
        probs.append("given_name_has_space")
    return probs


def cmd_gen(a):
    DATA.mkdir(parents=True, exist_ok=True)
    out = DATA / "raw.jsonl"
    done = {}
    if a.redo and out.exists():   # drop these categories' rows (kept in raw_replaced.jsonl) and generate them again
        keep, gone = [], []
        for line in open(out):
            (gone if json.loads(line)["cat"] in a.redo else keep).append(line)
        with open(DATA / "raw_replaced.jsonl", "a") as f:
            f.writelines(gone)
        with open(out, "w") as f:
            f.writelines(keep)
        print(f"redo {a.redo}: moved {len(gone)} rows to raw_replaced.jsonl", flush=True)
    if out.exists():
        for r in map(json.loads, open(out)):
            done[r["cat"]] = done.get(r["cat"], 0) + 1
    jobs = [(c, i) for c in (a.cats or CATS) for i in range(done.get(c, 0), a.n)]
    random.Random(0).shuffle(jobs)
    print(f"{len(jobs)} generations to run on {len(URLS)} endpoints x {SLOTS} slots", flush=True)
    f = open(out, "a")
    seen = set()
    t0 = time.time()

    def one(job):
        cat, i = job
        rnd = random.Random(f"{cat}-{i}")
        o, url = chat([{"role": "user", "content": gen_prompt(cat, rnd)}], GEN_SCHEMA)
        probs = check(cat, o)
        with _lock:
            key = o.get("text", "")[:200]
            if key in seen and "llm_error" not in probs:
                probs.append("duplicate")
            seen.add(key)
            f.write(json.dumps({"id": f"{cat}-{i:04d}", "cat": cat, "text": clean(o.get("text") or "") or None,
                                "value": clean(o.get("value") or "").strip() or None,
                                "cue": o.get("cue"), "problems": probs, "llm": url}) + "\n")
            f.flush()

    with ThreadPoolExecutor(len(URLS) * SLOTS) as ex:
        for k, _ in enumerate(ex.map(one, jobs)):
            if k % 200 == 0:
                print(f"{k}/{len(jobs)} {time.time() - t0:.0f}s", flush=True)
    print("GEN_DONE", flush=True)


def cmd_corrupt(a):
    rows = [r for r in map(json.loads, open(DATA / "raw.jsonl")) if not r["problems"]]
    out = DATA / "corrupt_raw.jsonl"
    have = {r["src"] for r in map(json.loads, open(out))} if out.exists() else set()
    rnd = random.Random(1)
    jobs = []
    for c in CATS:
        rc = [r for r in rows if r["cat"] == c]
        jobs += [r for r in rnd.sample(rc, min(a.n, len(rc))) if r["id"] not in have]
    f = open(out, "a")

    def one(r):
        how = random.Random(r["id"]).choice(CORRUPTIONS)
        msg = (f"Here is a document:\n\n{r['text']}\n\nIt contains this {CATS[r['cat']][0]}: {r['value']}\n"
               f"Make one small formatting corruption: {how}. Change nothing else in the document.\n"
               f"Return JSON: text = the corrupted document; value_as_written = the value exactly as it now appears "
               f"in the corrupted text; change = a short description of what you changed.")
        o, url = chat([{"role": "user", "content": msg}], COR_SCHEMA, temperature=0.4, max_tokens=900)
        with _lock:
            f.write(json.dumps({"id": f"{r['id']}-c", "src": r["id"], "cat": r["cat"], "corruption": how,
                                "text": clean(o.get("text") or "") or None,
                                "value": clean(o.get("value_as_written") or "").strip() or None, "orig_value": r["value"],
                                "change": o.get("change"), "error": o.get("_error"), "llm": url}) + "\n")
            f.flush()

    with ThreadPoolExecutor(len(URLS) * SLOTS) as ex:
        list(ex.map(one, jobs))
    print("CORRUPT_DONE", flush=True)


DEC_SCHEMA = {"type": "object", "properties": {"text": {"type": "string"},
              "value_a": {"type": "string"}, "role_a": {"type": "string"},
              "value_b": {"type": "string"}, "role_b": {"type": "string"}},
              "required": ["text", "value_a", "role_a", "value_b", "role_b"]}


def cmd_decoy(a):
    """Two values of one category in different roles (e.g. issue date vs due date), each asked by its role."""
    out = DATA / "decoy_raw.jsonl"
    have = {r["id"] for r in map(json.loads, open(out))} if out.exists() else set()
    jobs = [(c, i) for c in CATS if c != "url_protocol" for i in range(a.n) if f"{c}-d{i:03d}" not in have]
    f = open(out, "a")

    def one(job):
        cat, i = job
        rnd = random.Random(f"decoy-{cat}-{i}")
        msg = (f"Write, in English, a realistic {rnd.choice(GENRES)} from {rnd.choice(REGIONS)} (use that country's "
               f"formats), 50 to 150 words, that contains exactly two different values of this kind: {CATS[cat][0]}. "
               f"They must play different roles (for example sender and recipient, billing and shipping, issue and "
               f"due, home and work, old and new), and the text must make clear which is which.\n"
               f"Return JSON: text; value_a and value_b = the two values exactly as they appear; role_a and role_b = "
               f"short noun phrases naming each value's role, e.g. 'recipient's email address', 'due date'.")
        o, url = chat([{"role": "user", "content": msg}], DEC_SCHEMA)
        with _lock:
            f.write(json.dumps({"id": f"{cat}-d{i:03d}", "cat": cat, **{k: clean(o.get(k) or "") for k in
                                ("text", "value_a", "role_a", "value_b", "role_b")}, "error": o.get("_error"),
                                "llm": url}) + "\n")
            f.flush()

    with ThreadPoolExecutor(len(URLS) * SLOTS) as ex:
        list(ex.map(one, jobs))
    print("DECOY_DONE", flush=True)


def decoy_rows(r):
    """-> (rows for high, rows for low): one question per role; low if a value is missing, invalid or equal."""
    t, va, vb = r["text"], r["value_a"].strip(), r["value_b"].strip()
    probs = []
    for v in (va, vb):
        if not v or v not in t:
            probs.append("value_not_verbatim")
        elif not valid(r["cat"], v):
            probs.append("value_fails_format")
    if va == vb or (va and vb and (va in vb or vb in va)):
        probs.append("values_overlap")
    if not r["role_a"] or not r["role_b"] or r["role_a"].lower() == r["role_b"].lower():
        probs.append("roles_unclear")
    rows = []
    for k, (v, role) in enumerate(((va, r["role_a"]), (vb, r["role_b"]))):
        rows.append({"id": f"{r['id']}-{'ab'[k]}", "cat": r["cat"], "state": t, "value": v, "present": True,
                     "decoy": vb if k == 0 else va, "role": role,
                     "question": {"type": "noul", "instructions": f"Does the text give the {role.strip().rstrip('?.')}?"},
                     "problems": sorted(set(probs)), "kind": "decoy"})
    return (rows, []) if not probs else ([], rows)


def question(cat):
    return {"type": "noul", "instructions": CATS[cat][1]}


GROUPS = [{"invoice_number", "tracking_number", "serial_number"}, {"url", "domain_name", "url_protocol", "email"},
          {"postal_address", "postal_code"}, {"full_name", "given_name", "family_name"}, {"date", "time"}]
LOOSE = {"tracking_number": r"\b(?=[A-Z0-9-]*\d)[A-Z0-9][A-Z0-9-]{5,}\b", "serial_number": r"\b(?=[A-Za-z0-9-]*\d)[A-Za-z0-9-]{5,}\b",
         "invoice_number": r"\b(?=[A-Za-z0-9/_-]*\d)[A-Za-z0-9/_-]{3,}\b", "postal_code": r"\b\d{3,}\b|\b[A-Z]\d"}


def absent_cat(row_id, text, cat, rnd):
    """A category with no value in the text: not the row's category or its group, not one of the categories the
    generation prompt suggested, and its (loose) extractor pattern finds nothing. Pattern-less categories (names,
    addresses, dates) are never used: they appear incidentally too often to call absent."""
    i = int(row_id.rsplit("-", 1)[1])
    suggested = set(random.Random(f"{cat}-{i}").sample([c for c in CATS if c != cat], 2))   # as gen_prompt drew them
    group = set().union(*[g for g in GROUPS if cat in g]) | {cat}
    cands = [c for c in CATS if c not in group and c not in suggested and CATS[c][3]
             and not re.search(CATS[c][3], text) and not (c in LOOSE and re.search(LOOSE[c], text))]
    return rnd.choice(cands) if cands else None


def cmd_build(a):
    raw = list(map(json.loads, open(DATA / "raw.jsonl")))
    cor = list(map(json.loads, open(DATA / "corrupt_raw.jsonl"))) if (DATA / "corrupt_raw.jsonl").exists() else []
    hi, lo = [], []
    for r in raw:
        if "llm_error" in r["problems"] or not r.get("text"):
            continue
        r["problems"] = [p for p in r["problems"] if p in ("duplicate",)] + check(r["cat"], r)   # re-check: validators improve
        rnd = random.Random(r["id"])
        row = {"id": r["id"], "cat": r["cat"], "state": r["text"], "value": r["value"], "present": True,
               "question": question(r["cat"]), "problems": r["problems"], "kind": "generated"}
        (lo if r["problems"] else hi).append(row)
        if not r["problems"]:
            ab = absent_cat(r["id"], r["text"], r["cat"], rnd)
            if ab:
                hi.append({"id": r["id"] + "-absent", "cat": ab, "state": r["text"], "value": None, "present": False,
                           "question": question(ab), "problems": [], "kind": "absent", "src_cat": r["cat"]})
    for r in cor:
        if r.get("error") or not r.get("text"):
            continue
        v = (r.get("value") or "").strip()
        probs = ["corrupted"] + ([] if v and v in r["text"] else ["value_not_verbatim"])
        if r["text"].strip() == "" or r["text"] == next((x["text"] for x in raw if x["id"] == r["src"]), None):
            probs.append("unchanged")
        lo.append({"id": r["id"], "cat": r["cat"], "state": r["text"], "value": v or None, "present": True,
                   "orig_value": r["orig_value"], "question": question(r["cat"]), "problems": probs,
                   "kind": "corrupted", "corruption": r["corruption"], "change": r.get("change")})
    if (DATA / "decoy_raw.jsonl").exists():
        for r in map(json.loads, open(DATA / "decoy_raw.jsonl")):
            if r.get("error") or not r.get("text"):
                continue
            h, l = decoy_rows(r)
            hi += h
            lo += l
    for name, rows in (("high", hi), ("low", lo)):
        with open(DATA / f"{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
        print(name, len(rows))
    from collections import Counter
    print("high by cat (present):", dict(Counter(r["cat"] for r in hi if r["present"])))
    print("low problems:", Counter(p for r in lo for p in r["problems"]).most_common(12))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "corrupt", "decoy", "build"])
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--cats", nargs="*", default=None, help="gen: only these categories")
    ap.add_argument("--redo", nargs="*", default=None, help="gen: replace these categories' rows")
    a = ap.parse_args()
    {"gen": cmd_gen, "corrupt": cmd_corrupt, "decoy": cmd_decoy, "build": cmd_build}[a.cmd](a)
