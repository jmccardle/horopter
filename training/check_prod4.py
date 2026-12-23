# SPDX-License-Identifier: MIT
"""Label checks on a prod4 build, and the trainer's mismatch draws over it (CPU, no model).

    python training/check_prod4.py --prod $HOROPTER_DATA/data/v3/prod4 [--draws 20000]

Draws mismatched packs for the new streams with train_joint.mismatched_rows and counts the ones that ask a topic question
of a donor with the same topic (a wrong "unrelated" label). Must be 0; without the topics (--ignore_topics 1, the beta-3
behaviour) it is not. Exit status 1 on any failure."""
import argparse
import gzip
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_joint as TJ  # noqa: E402


def load(prod, pool="e64"):
    prod = Path(prod).resolve()
    man, root = json.load(open(prod / "manifest.json")), prod.parents[2]
    rows = {r["id"]: r for r in map(json.loads, open(root / man["pools"][pool]))}
    ln = json.load(gzip.open(prod / "lengths" / f"{pool}.json.gz", "rt"))
    ln = {i: (s, q) for i, s, q in zip(ln["ids"], ln["s"], ln["q"])}
    out = []
    for d in map(json.loads, gzip.open(prod / "targets" / f"{pool}.jsonl.gz", "rt")):
        r = rows[d["id"]]
        r["group"], r["topic"], r["_len"] = d["g"], d.get("tp"), ln[r["id"]]
        out.append((r, [{"qid": k, "src": r["source"], "q": r["questions"][k], "generic": bool(t.get("gq")), "t": t["t"],
                         "topic": d.get("tp") if t.get("tq") else None, "no_rel": bool(t.get("nr"))} for k, t in d["q"].items()]))
    return out


def draws(rows, n, ignore, seed=0):
    TJ.MM_GROUP = TJ.MM_GENERIC = True
    by, topic = defaultdict(list), {}
    for r, _ in rows:
        by[r["source"]].append(r)
        topic[r["state"]] = r["topic"]
    use = [(r, [{**it, "_tq": it["topic"], "topic": None if ignore else it["topic"]} for it in its]) for r, its in rows]
    rng, c = random.Random(seed), Counter()
    for _ in range(n):
        row = use[rng.randrange(len(use))]
        for state, its in TJ.mismatched_rows(use, rng, 1, by, 1.05 * TJ.state_len(row[0]), [row]):
            for it in its:
                c[it["src"], "all"] += 1
                c[it["src"], "wrong"] += bool(it["_tq"]) and it["_tq"] == topic[state]
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod", required=True)
    ap.add_argument("--draws", type=int, default=20000)
    ap.add_argument("--ignore_topics", type=int, default=0)
    a = ap.parse_args()
    rows = load(a.prod)
    bad = 0
    for r, its in rows:
        for it in its:
            bad += len(it["t"]) != (2 if it["q"]["type"] == "noul" else len(it["q"]["criteria"])) or abs(sum(it["t"]) - 1) > 0.01
    c = draws(rows, a.draws, bool(a.ignore_topics))
    print(f"{len(rows)} rows, malformed targets {bad}, questions without a relevance label "
          f"{sum(it['no_rel'] for _, its in rows for it in its)}")
    for s in sorted({k[0] for k in c}):
        print(f"{s}: {c[s, 'all']} mismatched questions drawn, {c[s, 'wrong']} with a wrong 'unrelated' label")
    sys.exit(1 if bad or (not a.ignore_topics and any(v for k, v in c.items() if k[1] == "wrong")) else 0)


if __name__ == "__main__":
    main()
