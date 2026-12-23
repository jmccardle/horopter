# SPDX-License-Identifier: MIT
"""Label fixes for the rule-application streams (build_prod4.py). Beta-2 and beta-3 were trained without them.

mark_topics   The trainer re-asks some questions over another row's state and trains them as "unrelated". Many questions
              of these streams fit every state of their kind ("Which outcome applies to this refund request?", the ShARC
              4-way question), so a donor of the same kind gave a wrong label. Target rows get a topic ("tp") and such
              questions a flag ("tq"): train_joint.py never asks them of a donor with the same topic. Donors of other
              topics are kept as true negatives (the "gq" flag would drop those too). Counterfactual rows inherit "gq"
              from the source row's targets.
              ShARC rule texts that share a (relevant) user question become one document group.
              ShARC rows whose gold is "irrelevant" get "nr" (no relevance label): the trainer would call the question
              related to its own state. They are not labelled "unrelated" either, because abstain.p = max(head,
              p_unrelated) would then tell the caller to discard a correct "irrelevant" answer.
fix_cf        Counterfactual pairs: drops pairs whose edit lost or gained a field label of the text ("Question:",
              "Text 2:"), original sides that are already in the production selection with their softer committee targets,
              and evidence words that carry no content (labels, articles, punctuation; negations are kept).
"""
import gzip
import json
import re
from collections import Counter

LABEL = re.compile(r"(?m)^\s*(Text \d+|Question|Passage|Claim|Evidence|Premise|Hypothesis|Statement|Context|Text)\s*:")
LABEL_WORD = re.compile(r"^(text|\d+|question|passage|claim|evidence|premise|hypothesis|statement|context):?$", re.I)
EMPTY = set("a an the of in on at to for by and or as is are was were be been it its this that with from".split())


def labels(text):
    return Counter(LABEL.findall(text))


def content_words(text, words):
    w = text.split()
    clean = lambda x: re.sub(r"^\W+|\W+$", "", x).lower()  # noqa: E731
    return [i for i in words if clean(w[i]) and clean(w[i]) not in EMPTY and not (LABEL_WORD.match(w[i]) and
                                                                                 (w[i].endswith(":") or w[i].lower() == "text"))]


def prod_targets(src):
    """Production target rows by id, from every pool file of data/v3/prod."""
    out = {}
    for f in sorted((src / "targets").glob("*.jsonl.gz")):
        with gzip.open(f, "rt") as g:
            for line in g:
                d = json.loads(line)
                out[d["id"]] = d
    return out


def fix_cf(cf, cf_ev, src, root, stats):
    want = {r["id"].split("/", 1)[1].rsplit("/", 1)[0] for r, _ in cf}
    prod = {i: d for i, d in prod_targets(src).items() if i in want}
    pair = {}
    for r, _ in cf:
        base, side = r["id"].rsplit("/", 1)
        pair.setdefault(base, {})[side] = r["state"]
    broken = {b for b, s in pair.items() if labels(s["orig"]) != labels(s["edit"])}
    out = []
    for r, t in cf:
        base, side = r["id"].rsplit("/", 1)
        p = prod.get(base.split("/", 1)[1])
        if base in broken:
            stats["cf_dropped_broken_layout"] += 1
        elif side == "orig" and p is not None and p.get("k"):
            stats["cf_dropped_orig_in_prod"] += 1
        else:
            if p is not None:
                for qid in t["q"]:
                    if (p["q"].get(qid) or {}).get("gq"):
                        t["q"][qid]["gq"] = 1
                        stats["cf_generic"] += 1
            out.append((r, t))
    text = {r["id"]: r["state"] for r, _ in out}
    ev = []
    for e in cf_ev:
        if e["id"] not in text:
            continue
        qs = [{**q, "words": content_words(text[e["id"]], q["words"])} for q in e["questions"]]
        qs = [q for q in qs if q["words"]]
        if qs:
            ev.append({**e, "questions": qs})
        else:
            stats["cf_evidence_dropped_no_content"] += 1
    return out, ev


def user_question(state):
    return state.rsplit("User question: ", 1)[1]


def sharc_groups(sh):
    """ShARC asks some user questions of several rule texts that all address them: merge those trees into one document
    group, so the question is not called unrelated to the other rule. -> {tree group: merged group}"""
    root, first = {}, {}

    def find(x):
        while root.setdefault(x, x) != x:
            x = root[x]
        return x
    for r, t in sh:
        find(t["g"])
        if r["kind"] != "irrelevant":
            q = user_question(r["state"])
            a, b = find(t["g"]), find(first.setdefault(q, t["g"]))
            if a != b:
                root[max(a, b)] = min(a, b)
    return {g: find(g) for g in list(root)}


def mark_topics(pol, sh, ck, cf, src, stats):
    from check_v2_data import DOMAINS
    from policy_gen import DOMAINS as PD
    by_default = {v[0]: k for k, v in PD.items()}

    def policy_domain(r):
        hit = [d for out, d in by_default.items() if re.search(rf"\b{out}\b", r["state"])]
        assert len(hit) == 1, (r["id"], hit)
        return hit[0]

    for r, t in pol:
        t["tp"] = "policy|" + policy_domain(r)
        for q in t["q"].values():
            q["tq"] = 1
    for r, t in ck:                       # e39_check2/ck2_0123/0/doc: the domain is the policy number modulo 30
        t["tp"] = "check|" + DOMAINS[int(r["id"].split("/")[1].split("_")[1]) % len(DOMAINS)]
        for q in t["q"].values():
            q["tq"] = 1
    comp = sharc_groups(sh)
    stats["sharc_rule_groups"] = len(set(comp.values()))
    for r, t in sh:                       # the user's own question ("qb") stays a true negative over another rule
        t["tp"] = "sharc"
        t["g"] = comp[t["g"]]
        t["q"]["q"]["tq"] = 1
        if r["kind"] == "irrelevant":
            t["q"]["q"]["nr"] = 1
            stats["sharc_no_relevance_label"] += 1
    stats["topic_questions"] = sum(bool(q.get("tq")) for x in (pol, sh, ck) for _, t in x for q in t["q"].values())
