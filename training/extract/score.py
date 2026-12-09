# SPDX-License-Identifier: MIT
"""E43 scoring: do Horopter's evidence spans contain the value, can a regex turn them into the typed value, and can
p_null be emulated from outputs we already serve?

    python score.py --tag 04b_q8 [--adapter evidence|family] -> $HOROPTER_EXTRACT_DATA/results/score_<tag>_<adapter>.md / .json

Definitions (per question):
    span hit       the served spans (horopter.evidence.spans: relative threshold, top 3, whole words) overlap the gold
                   value's characters ("includes the result at all"); span covers = they contain all of it
    extraction     the extracted value equals the gold value after cats.norm. Main extractor: extract_global (every
                   regex match in the text, ranked by the support score over its characters); also reported:
                   extract (regex inside the widened served spans) and regex alone (first match, no model)
    p_null         candidate scores for "the value is not in the text", from outputs the model already serves:
                   1 - p_true (the noul answer), 1 - p_true * relevance, abstain.p, and the peak support score
    end to end     each question gets a value or null (null when p_null > threshold); correct = present and exact
                   match, or absent and null. Reported against coverage when the least confident are abstained on.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))       # the horopter package
sys.path.insert(0, str(HERE.parent))           # training/ (train_evidence)
from cats import CATS, DATA, clean, norm  # noqa: E402
from horopter.evidence import spans as served_spans  # noqa: E402

MONTH = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\.?"
DATE = (rf"\b\d{{1,2}}(?:st|nd|rd|th)?(?:\s+of)?\s+{MONTH},?\s+\d{{2,4}}\b|\b{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+\d{{2,4}}\b"
        r"|\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b"
        rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+{MONTH}\b|\b{MONTH}\s+\d{{1,2}}(?:st|nd|rd|th)?\b")
NAME_TOK = r"[A-Z][a-zA-Z'À-ſ-]+"
NAME_RUN = rf"\b{NAME_TOK}(?:\s+(?:[A-Z]\.|{NAME_TOK}|van|von|de|da|del|der|di|la|le|bin|al)){{0,3}}\b"
STOP = {"The", "This", "Dear", "Hi", "Hello", "Mr", "Mrs", "Ms", "Dr", "Please", "Thank", "Thanks", "Regards", "Best",
        "Invoice", "Order", "Customer", "Phone", "Email", "Address", "From", "To", "Date", "Subject", "Ref", "Our", "We",
        "Your", "I", "Kind", "Sincerely", "Contact", "Name", "Guest", "Team", "Hey", "Ciao", "Bonjour", "Hola"}
PATTERN = {c: v[3] for c, v in CATS.items()}
PATTERN["date"] = DATE
PATTERN["postal_address"] = (r"\b\d{1,5}[A-Za-z]?\s+(?:[A-Z][\w.'-]*\s?){1,5}(?:,\s*[^,\n]{2,40}){1,4}"
                             r"|\b(?:[A-Z][\w.'-]*\s?){1,4}\d{1,5}[A-Za-z]?(?:,\s*[^,\n]{2,40}){1,4}")
for c in ("full_name", "given_name", "family_name"):
    PATTERN[c] = NAME_RUN
ADDR_END = re.compile(r"\.(?:\s|$)|\s(?:and|is|was|are|will|within|after|before|by|dispatched|for|to|which|where|on)\b|\n")


def gold_range(state, value):
    i = state.find(value) if value else -1
    return (i, i + len(value)) if i >= 0 else None


def windows(state, offs, sup, width=40):
    """Character windows around the support peaks: each served-style span widened by `width` chars, strongest first."""
    sp = served_spans(state, offs, np.asarray(sup)[:, None], 0, top=3)
    sp.sort(key=lambda s: -s["weight"])
    return sp, [(max(0, s["start"] - width), min(len(state), s["end"] + width), s) for s in sp]


def token_score(offs, sup, a, b):
    """Max support score of the tokens overlapping chars [a, b)."""
    v = [s for o, s in zip(offs, sup) if o and o[1] > a and o[0] < b]
    return max(v) if v else 0.0


def post(cat, m):
    """Regex match -> typed value (names: drop salutation words; given/family: first/last token)."""
    v = m.strip().rstrip(".,;:)")
    if cat in ("full_name", "given_name", "family_name"):
        toks = [t for t in v.split() if t.strip(".") not in STOP]
        if not toks:
            return None
        if cat == "given_name":
            return toks[0]
        if cat == "family_name":
            return toks[-1] if len(toks) > 1 else toks[0]
        return " ".join(toks) if len(toks) > 1 else None
    if cat == "url_protocol":
        return v.lower()
    if cat == "postal_address":     # the comma-run pattern overruns into the sentence; cut at its end (25 -> 47% exact)
        c = ADDR_END.search(v)
        v = v[:c.start()].rstrip(" ,;:") if c else v
    return v


def extract(cat, state, offs, sup, width=40):
    """Evidence span + regex -> value: regex matches of the category inside the widened windows, best = highest support
    score over its characters (ties: the stronger window). Fallback (no match in any window): None."""
    best, best_sc = None, -1.0
    pat = re.compile(PATTERN[cat])
    for a, b, s in windows(state, offs, sup, width)[1]:
        for m in pat.finditer(state, max(0, a - 60), min(len(state), b + 60)):   # match may start before the window
            if m.end() <= a or m.start() >= b:
                continue
            v = post(cat, m.group(0))
            if not v:
                continue
            sc = token_score(offs, sup, m.start(), m.end()) + 1e-3 * s["weight"]
            if sc > best_sc:
                best, best_sc = v, sc
    return best


def extract_global(cat, state, offs, sup):
    """Regex proposes, evidence disposes: every match of the category's pattern anywhere in the text, scored by the
    max support over its characters; -> (value, score) of the best, or (None, 0)."""
    best, best_sc = None, 0.0
    for m in re.finditer(PATTERN[cat], state):
        v = post(cat, m.group(0))
        if v:
            sc = token_score(offs, sup, m.start(), m.end())
            if sc > best_sc:
                best, best_sc = v, sc
    return best, best_sc


def regex_only(cat, state):
    """Baseline without the model: the first regex match in the whole text."""
    m = re.search(PATTERN[cat], state)
    return post(cat, m.group(0)) if m else None


def auroc(pos, neg):
    if not pos or not neg:
        return None
    s = np.concatenate([pos, neg])
    r = s.argsort().argsort() + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def score(rows, preds, adapter):
    out = []
    for r in rows:
        p = preds.get(r["id"])
        if not p:
            continue
        ev = p["ev"][adapter]
        st = r["state"]
        offs = [tuple(o) if o else None for o in ev["offs"]]
        sup = ev["sup"]
        cat = r["cat"]
        rec = {"id": r["id"], "cat": cat, "present": r["present"], "kind": r["kind"], "p_true": p["p_true"],
               "relevance": p["relevance"], "abstain": p["abstain"]["p"], "reason": p["abstain"].get("reason"),
               "peak": max([s for o, s in zip(offs, sup) if o] or [0])}
        rec["extracted_window"] = wv = extract(cat, st, offs, sup)
        val, rec["ext_support"] = extract_global(cat, st, offs, sup)
        rec["extracted"] = val
        rec["regex_only"] = regex_only(cat, st)
        if r["present"] and r["value"]:
            g = gold_range(st, r["value"])
            sp = served_spans(st, offs, np.asarray(sup)[:, None], 0, top=3)
            rec["span_hit"] = bool(g) and any(s["start"] < g[1] and g[0] < s["end"] for s in sp)
            rec["span_covers"] = bool(g) and any(s["start"] <= g[0] and g[1] <= s["end"] for s in sp)
            rec["span_hit_w40"] = bool(g) and any(a < g[1] and g[0] < b for a, b, _ in windows(st, offs, sup)[1])
            rec["exact"] = val is not None and norm(cat, val) == norm(cat, r["value"])
            rec["window_exact"] = wv is not None and norm(cat, wv) == norm(cat, r["value"])
            rec["regex_only_exact"] = rec["regex_only"] is not None and norm(cat, rec["regex_only"]) == norm(cat, r["value"])
            if r.get("decoy"):
                d = norm(cat, r["decoy"])
                rec["picked_decoy"] = val is not None and norm(cat, val) == d
                rec["regex_only_decoy"] = rec["regex_only"] is not None and norm(cat, rec["regex_only"]) == d
        out.append(rec)
    return out


PNULL = {"1 - p_true": lambda x: 1 - x["p_true"],
         "1 - p_true x relevance": lambda x: 1 - x["p_true"] * x["relevance"],
         "abstain.p": lambda x: x["abstain"],
         "1 - peak support": lambda x: 1 - x["peak"],
         "max(1 - p_true, no regex match)": lambda x: 1.0 if x["extracted"] is None else 1 - x["p_true"]}


def group_of(r):
    """Coarse row group for the kind table: corruptions split by whether the corrupting model changed the text at all
    ('unchanged' rows are a control: same documents, same sampling, no corruption)."""
    p = r["problems"]
    if r["kind"] == "corrupted":
        return "corrupted, text unchanged (control)" if "unchanged" in p else "corrupted, text changed"
    if r["kind"] == "decoy":
        return "decoy" + (f" (failed: {p[0]})" if p else "")
    return "generated" + (f" (failed: {p[0].split('_')[0] if p[0].startswith('length') else p[0]})" if p else "")


def end_to_end(recs, pnull, thr=0.5):
    """-> list of (correct, confidence) per question: answer = extracted value or null."""
    res = []
    for x in recs:
        pn = pnull(x)
        say_null = pn > thr or x["extracted"] is None
        ok = (not x["present"] and say_null) or (x["present"] and not say_null and x.get("exact", False))
        conf = pn if say_null else (1 - pn) * x["ext_support"]   # a value is only as sure as its support
        res.append((ok, conf))
    return res


def coverage_table(res, covs=(1.0, 0.9, 0.8, 0.7, 0.5)):
    res = sorted(res, key=lambda t: -t[1])
    return {c: round(100 * np.mean([ok for ok, _ in res[: max(1, int(round(c * len(res))))]]), 1) for c in covs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--adapter", default="evidence")
    a = ap.parse_args()
    lines, J = [], {}
    for s in ("high", "low"):
        rows = list(map(json.loads, open(DATA / f"{s}.jsonl")))
        pf = DATA / f"results/preds_{a.tag}_{s}.jsonl"
        if not pf.exists():
            continue
        preds = {p["id"]: p for p in map(json.loads, open(pf))}
        recs = score(rows, preds, a.adapter)
        J[s] = recs
        pres = [x for x in recs if x["present"] and "span_hit" in x]     # present with a gold value in the text
        lines += [f"\n## {s} ({len(pres)} present, {len(recs) - len(pres)} absent), evidence from: {a.adapter}\n",
                  "| category | n | span hit | span covers | hit within 40 chars | span window + regex exact | regex matches ranked by support, exact | regex alone (first match) exact | p_true (present) |",
                  "|---|---|---|---|---|---|---|---|---|"]
        by = defaultdict(list)
        for x in pres:
            by[x["cat"]].append(x)
        for c in list(CATS) + ["ALL"]:
            xs = pres if c == "ALL" else by.get(c, [])
            if not xs:
                continue
            m = lambda k: f"{100 * np.mean([x[k] for x in xs]):.1f}"  # noqa: E731
            lines.append(f"| {c} | {len(xs)} | {m('span_hit')} | {m('span_covers')} | {m('span_hit_w40')} | "
                         f"{m('window_exact')} | {m('exact')} | {m('regex_only_exact')} | {np.mean([x['p_true'] for x in xs]):.3f} |")
        rows_by = {r["id"]: r for r in rows}
        lines += ["\nBy row kind (present rows; a decoy row's text holds a second value of the same type in another "
                  "role):\n", "| kind | n | span hit | extracted exact | extracted = the decoy | regex alone exact | "
                  "regex alone = the decoy |", "|---|---|---|---|---|---|---|"]
        gb = defaultdict(list)
        for x in pres:
            gb[group_of(rows_by[x["id"]])].append(x)
        for k, xs in sorted(gb.items(), key=lambda t: -len(t[1])):
            m = lambda key: f"{100 * np.mean([x.get(key, False) for x in xs]):.1f}"  # noqa: E731
            dec = any("picked_decoy" in x for x in xs)
            lines.append(f"| {k} | {len(xs)} | {m('span_hit')} | {m('exact')} | {m('picked_decoy') if dec else '-'} | "
                         f"{m('regex_only_exact')} | {m('regex_only_decoy') if dec else '-'} |")
        if s == "low":
            lines.append("\nBy corruption / problem (present rows):\n")
            lines.append("| kind | n | span hit | extracted exact |")
            lines.append("|---|---|---|---|")
            kb = defaultdict(list)
            rows_by = {r["id"]: r for r in rows}
            for x in pres:
                r = rows_by[x["id"]]
                k = r.get("corruption") if r["kind"] == "corrupted" else ",".join(r["problems"])
                kb[(k or "")[:70]].append(x)
            for k, xs in sorted(kb.items(), key=lambda t: -len(t[1])):
                lines.append(f"| {k} | {len(xs)} | {100 * np.mean([x['span_hit'] for x in xs]):.1f} | "
                             f"{100 * np.mean([x['exact'] for x in xs]):.1f} |")
        absent = [x for x in recs if not x["present"]]
        if absent:
            lines += ["\n**p_null emulation** (AUROC: absent vs present questions; null rate at p_null > 0.5):\n",
                      "| p_null from | AUROC | absent called null | present called null |", "|---|---|---|---|"]
            for name, f in PNULL.items():
                au = auroc([f(x) for x in absent], [f(x) for x in pres])
                lines.append(f"| {name} | {au:.3f} | {100 * np.mean([f(x) > 0.5 for x in absent]):.1f} | "
                             f"{100 * np.mean([f(x) > 0.5 for x in pres]):.1f} |")
            lines += ["\n**End to end** (value or null per question; accuracy % at coverage, least confident abstained "
                      "first; confidence = p_null for a null, (1 - p_null) x support over the value's characters "
                      "for a value):\n",
                      "| p_null from | 100% | 90% | 80% | 70% | 50% |", "|---|---|---|---|---|---|"]
            for name, f in PNULL.items():
                t = coverage_table(end_to_end(recs, f))
                lines.append(f"| {name} | " + " | ".join(str(t[c]) for c in (1.0, 0.9, 0.8, 0.7, 0.5)) + " |")
    md = DATA / f"results/score_{a.tag}_{a.adapter}.md"
    md.write_text("\n".join(lines) + "\n")
    json.dump(J, open(DATA / f"results/score_{a.tag}_{a.adapter}.json", "w"))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
