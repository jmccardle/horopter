# SPDX-License-Identifier: MIT
"""E56b (ROADMAP C1 + C8): hard-absent training and eval rows for the extract adapter.

A hard-absent question asks for a role that is missing while a value of the same type is present in another role
(e.g. "the recipient's phone number" when only the sender's is given). E56's extract_punct never saw one in training
and its served null rate on them fell 70 -> 43 (1B). Two sources:

  1. E56 free-text kinds: the E56 generator (gen_punct.build) re-run with hard-absent rows emitted for train and dev
     too, drawn from a SEPARATE random stream so every original row is reproduced byte-identically (asserted against
     data/punct_{train,dev}.jsonl). Only the new rows are written: data/ha_punct_{train,dev}.jsonl.
  2. E43 typed kinds (phone, date, amount, ...): each E43 decoy pair (doc-a / doc-b ask the two roles) becomes a
     hard-absent row by deleting the sentence that holds the asked value, when the other value sits in a different
     sentence and the asked value appears nowhere else. Split = the E43 split of the source row (doc hash; holdout
     types -> test_unseen). data/ha_e43.jsonl (all splits, `split` field).

    python training/extract/gen_ha.py
"""
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE.parent))
import gen_punct as G  # noqa: E402
import train_extract as TX  # noqa: E402
from cats import DATA  # noqa: E402

HOLD = {"iban", "mac_address", "postal_code"}


def build(split, n_docs, seed):
    """gen_punct.build, plus hard-absent rows on train/dev from an independent stream `rh` (main stream untouched)."""
    r, rh = random.Random(seed), random.Random(seed + 1000)
    pool = "B" if split == "test" else "A"
    p = G.POOL[pool]
    rows, extra, kinds = [], [], list(G.ROLES)
    for d in range(n_docs):
        kind = kinds[d % len(kinds)]
        roles = list(G.ROLES[kind])
        role, other = (roles if r.random() < 0.5 else roles[::-1])
        mode = r.choices(["present", "decoy"], [0.75, 0.25])[0]
        v = G.VALUE[kind](p, r)
        parts, vals = [], {"v": v}
        s, i = G.render_value_sentence(r.choice(G.frames(kind, role, pool)), v, r)
        parts.append((s, v, i))
        if mode == "decoy":
            dv = G.VALUE[kind](p, r)
            while dv == v or dv in v or v in dv:
                dv = G.VALUE[kind](p, r)
            s2, i2 = G.render_value_sentence(r.choice(G.frames(kind, other, pool)), dv, r)
            parts.append((s2, dv, i2))
            vals["d"] = dv
        for ok in r.sample([k for k in kinds if k != kind], r.choice([0, 1, 1, 2])):
            ov = G.VALUE[ok](p, r)
            if v in ov or ov in v:
                continue
            orole = r.choice(list(G.ROLES[ok]))
            s3, i3 = G.render_value_sentence(r.choice(G.frames(ok, orole, pool)), ov, r)
            parts.append((s3, ov, i3))
            vals.setdefault("others", []).append((ok, ov))
        text, pos = G.make_doc(parts, r, pool)
        if text.count(v) != 1:
            continue
        doc = f"punct-{split}-{d:05d}"
        q, field = G.question_for(kind, role, pool, r, generic_ok=(mode == "present"))
        rows.append({"id": doc, "cat": f"ft_{kind}", "state": text, "value": v, "present": True, "question": q,
                     "field": field, "kind": "decoy" if mode == "decoy" else "generated", "group": mode,
                     "decoy": vals.get("d"), "problems": [], "split": split})
        absent_kinds = [k for k in kinds if k != kind and k not in {o for o, _ in vals.get("others", [])}]
        if absent_kinds and r.random() < 0.35:
            ak = r.choice(absent_kinds)
            q2, f2 = G.question_for(ak, r.choice(list(G.ROLES[ak])), pool, r, generic_ok=True)
            rows.append({"id": doc + "-absent", "cat": f"ft_{ak}", "state": text, "value": None, "present": False,
                         "question": q2, "field": f2, "kind": "absent", "group": "absent", "problems": [], "split": split})
        if split == "test" and mode == "present" and r.random() < 0.3:
            q3, f3 = G.question_for(kind, other, pool, r, generic_ok=False)
            rows.append({"id": doc + "-hardabsent", "cat": f"ft_{kind}", "state": text, "value": None, "present": False,
                         "question": q3, "field": f3, "kind": "absent", "group": "hard_absent", "other_value": v,
                         "problems": [], "split": split})
        elif split != "test" and mode == "present" and rh.random() < 0.3:
            q3, f3 = G.question_for(kind, other, pool, rh, generic_ok=False)
            extra.append({"id": doc + "-hardabsent", "cat": f"ft_{kind}", "state": text, "value": None, "present": False,
                          "question": q3, "field": f3, "kind": "absent", "group": "hard_absent", "other_value": v,
                          "problems": [], "split": split})
    return rows, extra


SENT = re.compile(r"[^.!?\n]*(?:[.!?]+(?=\s|$)|\n|$)")


def sentences(text):
    """(start, end) of sentence-ish chunks: split after . ! ? followed by whitespace, and at line ends."""
    out, i = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        if m.start() > i:
            out.append((i, m.start()))
        i = m.end()
    if i < len(text):
        out.append((i, len(text)))
    return out


def e43_hard_absent():
    rows = [json.loads(l) for l in open(DATA / "high.jsonl")]
    dec = [r for r in rows if r["kind"] == "decoy" and r["present"] and r.get("decoy")]
    out, why = [], Counter()
    for r in dec:
        st, v, dv = r["state"], r["value"], r["decoy"]
        if st.count(v) != 1 or v in dv or dv in v:
            why["value repeated or nested"] += 1
            continue
        i = st.index(v)
        sp = [(a, b) for a, b in sentences(st) if a <= i < b]
        if not sp:
            why["no sentence"] += 1
            continue
        a, b = sp[0]
        if dv in st[a:b] or i + len(v) > b:
            why["both values in one sentence"] += 1
            continue
        new = (st[:a] + st[b:]).replace("  ", " ")
        new = re.sub(r"\n{3,}", "\n\n", new).strip()
        if v in new or dv not in new:
            why["check failed"] += 1
            continue
        why["kept"] += 1
        out.append({"id": r["id"] + "-ha", "cat": r["cat"], "state": new, "value": None, "present": False,
                    "question": r["question"], "role": r.get("role"), "kind": "absent", "group": "hard_absent",
                    "other_value": dv, "problems": [], "split": TX.split_of(r, HOLD), "src_id": r["id"]})
    return out, why


def main():
    DATA.mkdir(parents=True, exist_ok=True)
    for split, n, seed in (("train", 2400, 56), ("dev", 300, 57), ("test", 640, 58)):
        rows, extra = build(split, n, seed)
        ref = [l.rstrip("\n") for l in open(DATA / f"punct_{split}.jsonl")]
        assert [json.dumps(x) for x in rows] == ref, f"{split}: E56 rows not reproduced"
        if split != "test":
            with open(DATA / f"ha_punct_{split}.jsonl", "w") as f:
                for x in extra:
                    f.write(json.dumps(x) + "\n")
        print(split, "E56 rows reproduced:", len(rows), "| new hard-absent:", len(extra))
    ha, why = e43_hard_absent()
    with open(DATA / "ha_e43.jsonl", "w") as f:
        for x in ha:
            f.write(json.dumps(x) + "\n")
    print("E43 hard-absent:", dict(why), "by split:", dict(Counter(x["split"] for x in ha)),
          "by cat:", dict(Counter(x["cat"] for x in ha).most_common(8)))


if __name__ == "__main__":
    main()
