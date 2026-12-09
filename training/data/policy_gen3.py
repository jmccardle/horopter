# SPDX-License-Identifier: MIT
"""E47: policy generator v3 (ROADMAP §3.1 A1): E38b's generator plus outcomes that do not decide.

E39 found that every beta-2 policy item had a determined answer, and the trained models stopped saying "irrelevant" or
"needs more information" on real rule text (ShARC recall 75 -> 36 and 16 -> 0.5). v3 keeps the v0 rules, rendering and
execution, and adds two non-decisive outcomes:

- more_info: a case value that a check needs is missing (absent, or stated as "unknown"). Execution walks the checks in
  order; reaching a check whose value is missing gives more_info. A missing value AFTER the deciding failed check does
  not matter, and the item keeps its decided answer (the contrast the model has to learn).
- not_applicable: the policy carries a scope clause ("This policy covers in-store purchases only.") and the case is
  outside it. In-scope cases with the clause are decided as usual.

Surface forms vary: each non-decisive outcome has three option phrasings, and only half of the policies state the
missing-information fallback in words. Twins (counterfactual pairs) now include supplying the missing value or moving
the case into scope. Node questions: one per check whose value is present ("does the case satisfy ..."), plus "does the
case state the <field>?" (gold false for the missing one, true for a present one), plus the scope question when there
is a scope clause.

    python training/data/policy_gen3.py --n 600 --seed 0 > $HOROPTER_DATA/data/v3/e47/policy_v3_dev.jsonl
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import policy_gen as G  # noqa: E402

# domain -> (scope field, noun, [scope values])
SCOPE = {
    "retail_refund": ("channel", "purchases", ["in-store", "online", "marketplace"]),
    "hr_leave": ("employment_type", "employees", ["full-time", "part-time", "contract"]),
    "robot_sop": ("site", "robots", ["warehouse A", "warehouse B", "the loading dock"]),
    "insurance_claim": ("policy_type", "claims", ["home", "auto", "renters"]),
}
MORE_INFO = ["needs_more_info", "insufficient information to decide", "ask for the missing details"]
NOT_APPL = ["not_applicable", "outside the scope of this policy", "this policy does not apply"]
UNKNOWN = "unknown"


def present(case, f):
    return f in case and case[f] != UNKNOWN


def execute3(checks, tvals, case, exempt, scope):
    """-> (kind, outcome, index of deciding check or None, depth). kind: decided / default / more_info / not_applicable."""
    depth = 0
    if scope is not None:
        depth += 1
        if case[scope[0]] != scope[1]:
            return "not_applicable", None, None, depth
    for i, (c, t) in enumerate(zip(checks, tvals)):
        depth += 1
        if not present(case, c[0]):
            return "more_info", None, i, depth
        if not G.passes(c, t, case[c[0]]):
            if exempt and exempt[1] == i:
                depth += 1
                if not present(case, exempt[0]):
                    return "more_info", None, i, depth
                if case[exempt[0]]:
                    continue
            return "decided", c[3], i, depth
    return "default", None, None, depth


def render3(dom, checks, tvals, exempt, case, default, scope, fallback):
    """v0 rendering with an optional scope clause first and an optional missing-information fallback last.
    -> (policy, prose state, rule spans, exempt span, scope span)."""
    pol, _, rspans, espan = G.render(dom, checks, tvals, exempt, {}, default)
    pre, scope_span = "", None
    if scope is not None:
        pre = f"This policy covers {scope[1]} {SCOPE[dom][1]} only. "
        scope_span = (0, len(pre) - 1)
        rspans = [(a + len(pre), b + len(pre)) for a, b in rspans]
        espan = (espan[0] + len(pre), espan[1] + len(pre)) if espan else None
    pol = pre + pol
    if fallback:
        pol += f" If the case does not state a value that a check needs, the outcome is {fallback}."
    shown = {k: v for k, v in case.items()}
    case_txt = "Case: " + "; ".join(f"{k.replace('_', ' ')} = {v if isinstance(v, str) else json.dumps(v)}"
                                    for k, v in shown.items()) + "."
    return pol, pol + "\n" + case_txt, rspans, espan, scope_span


def make(rng, idx, p_more=0.3, p_na=0.15, p_scope=0.5):
    dom = rng.choice(sorted(G.DOMAINS))
    default, question, pool = G.DOMAINS[dom]
    k = rng.randint(1, 5)
    checks = rng.sample(pool, k)
    tvals = [None if c[1] == "bool" else rng.randint(*c[4]) for c in checks]
    exempt = (rng.choice(G.EXEMPT)[0], rng.randrange(k)) if k >= 2 and rng.random() < 0.4 else None
    sf, _, svals = SCOPE[dom]
    want = rng.random()
    want = "na" if want < p_na else "more" if want < p_na + p_more else "decide"
    scope = (sf, rng.choice(svals)) if (want == "na" or rng.random() < p_scope) else None

    target = rng.randint(0, k)
    ok = [True] * target + [False] + [rng.random() < 0.5 for _ in range(k - target - 1)] if target < k else [True] * k
    case = G.sample_case(rng, checks, tvals, ok)
    if exempt:
        case[exempt[0]] = rng.random() < 0.5
    if scope is not None:
        case = {sf: scope[1] if want != "na" else rng.choice([v for v in svals if v != scope[1]]), **case}
    if want == "more":
        # Missing value: on or before the deciding check (answer becomes more_info), or, one time in three, after it
        # (the answer stays decided: the missing value does not matter). Only items decided before the last check
        # have an "after"; those take it half the time.
        last = target if target < k else k - 1
        after = [i for i in range(last + 1, k)]
        m = rng.choice(after) if after and rng.random() < 0.5 else rng.randint(0, last)
        if rng.random() < 0.7:
            del case[checks[m][0]]
        else:
            case[checks[m][0]] = UNKNOWN
    elif want == "decide" and target < k - 1 and rng.random() < 0.25:
        # a gap after the deciding check: still decided (the contrast for more_info)
        case.pop(checks[rng.randint(target + 1, k - 1)][0])
    fallback = rng.choice(MORE_INFO) if rng.random() < 0.5 else None
    mi_form = fallback or rng.choice(MORE_INFO)
    na_form = rng.choice(NOT_APPL)

    def answer(cs):
        kind, out, di, dep = execute3(checks, tvals, cs, exempt, scope)
        o = {"decided": out, "default": default, "more_info": mi_form, "not_applicable": na_form}[kind]
        return kind, o, di, dep

    kind, out, _, _ = answer(case)
    # twin: one edit that changes the outcome; non-decisive items prefer the edit that resolves them
    twin, cands = None, []
    missing = [c[0] for c in checks if not present(case, c[0])]
    if kind == "not_applicable":
        cands.append({**case, sf: scope[1]})
    for f in missing:
        c2 = dict(case)
        c2[f] = rng.choice([True, False]) if checks[[c[0] for c in checks].index(f)][1] == "bool" else \
            tvals[[c[0] for c in checks].index(f)] + rng.choice([-3, 3])
        cands.append(c2)
    if kind in ("decided", "default"):
        for f in rng.sample([c[0] for c in checks], k):
            c2 = dict(case)
            if rng.random() < 0.3:
                c2.pop(f, None)
            elif isinstance(c2.get(f), bool):
                c2[f] = not c2[f]
            elif f in c2 and c2[f] != UNKNOWN:
                i = [c[0] for c in checks].index(f)
                c2[f] = next((v for v in (tvals[i] + d for d in (-3, 3, -10, 10)) if v >= 0), c2[f])
            cands.append(c2)
    for c2 in cands:
        if answer(c2)[1] != out:
            twin = c2
            break

    outcomes = sorted({c[3] for c in pool} | {default})
    def options_for(golds):
        distract = [o for o in outcomes if o not in golds]
        rng.shuffle(distract)
        extra = [o for o in (mi_form, na_form) if o not in golds and rng.random() < 0.5]
        opts = list(dict.fromkeys(golds + extra + distract))[:4]
        rng.shuffle(opts)
        return opts
    twin_out = answer(twin)[1] if twin is not None else None
    opts = options_for([out] + ([twin_out] if twin_out else []))
    letters = "ABCD"

    def item(cs, tag):
        kd, o, d_i, dep = answer(cs)
        pol, prose, rspans, espan, sspan = render3(dom, checks, tvals, exempt, cs, default, scope, fallback)
        q = {"q": {"type": "choice", "instructions": question, "criteria": {letters[i]: v for i, v in enumerate(opts)}}}
        gold = letters[opts.index(o)] if o in opts else None
        nodes = []
        for c, t in zip(checks, tvals):
            name = c[0].replace("_", " ")
            if present(cs, c[0]):
                nodes.append({"instructions": f"Does the case satisfy this condition: {G.phrase(c, t)}?",
                              "gold": G.passes(c, t, cs[c[0]]), "field": c[0]})
                if rng.random() < 0.3:
                    nodes.append({"instructions": f"Does the case state the {name}?", "gold": True, "field": c[0]})
            else:
                nodes.append({"instructions": f"Does the case state the {name}?", "gold": False, "field": c[0]})
        if scope is not None:
            nodes.append({"instructions": f"Is this case within the scope of the policy ({scope[1]} {SCOPE[dom][1]})?",
                          "gold": cs[sf] == scope[1], "field": sf})
        span = sspan if kd == "not_applicable" else (rspans[d_i] if d_i is not None else None)
        return {"id": f"p3{idx:05d}{tag}", "pair": f"p3{idx:05d}", "domain": dom, "k": k, "depth": dep, "kind": kd,
                "exempt": exempt is not None,
                "exempt_field": exempt[0] if exempt else None,
                "exempt_who": dict(G.EXEMPT)[exempt[0]] if exempt else None,
                "exempt_check": checks[exempt[1]][0] if exempt else None,
                "fail_outcome": {c[0]: c[3] for c in checks},
                "scope": list(scope) if scope else None, "fallback_stated": fallback is not None,
                "missing": [c[0] for c in checks if not present(cs, c[0])],
                "order": [c[0] for c in checks], "default": default,
                "decided_by": None if d_i is None else checks[d_i][0],
                "json_state": {"policy": pol, "case": cs}, "prose_state": prose, "questions": q,
                "gold": {"q": gold}, "gold_span": span, "nodes": nodes}

    items = [item(case, "a")]
    if twin is not None:
        items.append(item(twin, "b"))
    return [it for it in items if it["gold"]["q"] is not None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    for i in range(a.n):
        for it in make(rng, i):
            sys.stdout.write(json.dumps(it) + "\n")


if __name__ == "__main__":
    main()
