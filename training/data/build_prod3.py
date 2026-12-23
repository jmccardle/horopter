# SPDX-License-Identifier: MIT
"""E47: beta-3 retrain data (ROADMAP §3.1 A1). Same layout as E39's prod2, with pool "e47" in place of "e39".

data/v3/prod3 = the E34 production data (data/v3/prod, linked) plus pool e47 with four exact-label streams:
  policy3  policy_gen3.py (seed 3; robot_sop held out as in E38/E39), both registers. Adds the non-decisive outcomes
           more_info and not_applicable (about a third of rows), "does the case state X?" nodes and scope nodes.
  sharc    ShARC train (21,890 utterances, CC-BY-SA-3.0), in the E40 eval format: the 4-way question (yes / no /
           irrelevant / more_info) and, for yes/no items, the user's question as a noul. ShARC train and dev share no
           rule snippet or tree, so the E40 ShARC dev numbers stay held out (now in-distribution, no longer transfer).
  check2   unchanged from E39.
  cf       unchanged from E39.
ProofWriter stays out of training, so its "unknown" rate remains a transfer measure of the non-decisive outcomes.
Every new state is checked against the E37 bench (13-gram) and against the policy_v0 and policy_v3 dev states.

Inputs (under --data_root, default $HOROPTER_DATA; none of them ship with the repo): everything build_prod2.py reads
(data/v3/prod, data/v3/e38/{check_train_v2,cf2_pairs,cf_rows,cf_edits,cf_scored,policy_v0}.jsonl), plus
  --sharc    sharc1-official/json/sharc_train.json (ShARC train, CC BY-SA 3.0; required)
  --bench    the E37 bench JSONL (eval only, 13-gram decontamination; required)
Outputs: data/v3/prod3/ (manifest, targets/e47, lengths/e47, evidence_prod3, links to the prod files, prod3_stats.json),
data/v3/e47/{pool_e47,policy_v3_dev}.jsonl. Deterministic: the same inputs give the same bytes (training/check_prod3.py).

    python training/data/build_prod3.py --bench bench.jsonl --sharc sharc_train.json
"""
import argparse
import gzip
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "eval"))
import build_prod2 as B2  # noqa: E402
import policy_gen3 as G3  # noqa: E402
from e40_build_sets import SHARC_CRITERIA, SHARC_MAX  # noqa: E402

ROOT = Path(os.environ.get("HOROPTER_DATA", ".")).resolve()     # --data_root
SRC, OUT, D47 = ROOT / "data/v3/prod", ROOT / "data/v3/prod3", ROOT / "data/v3/e47"
SHARC = None   # --sharc


def policy_rows(n, rng, k, held_states):
    rows, ev, i = [], [], 0
    while len(rows) < 2 * n:
        for it in G3.make(rng, 300000 + i):
            if it["domain"] == "robot_sop" or it["prose_state"] in held_states:
                continue
            q = it["questions"]["q"]
            qs, tg = {"q": q}, {}
            tg["q"], gi = B2.target(q, it["gold"]["q"])
            for j, nd in enumerate(it["nodes"]):
                qn = {"type": "noul", "instructions": nd["instructions"]}
                qs[f"n{j}"] = qn
                tg[f"n{j}"] = B2.target(qn, nd["gold"])[0]
            case = it["json_state"]["case"]
            if it["exempt"] and G3.present(case, it["exempt_field"]):
                qe = {"type": "noul", "instructions": f"Is this case one of the {it['exempt_who']}?"}
                qs["ex"] = qe
                tg["ex"] = B2.target(qe, bool(case[it["exempt_field"]]))[0]
            for reg, st in (("prose", it["prose_state"]), ("json", json.dumps(it["json_state"]))):
                rid = f"e47_policy/{it['id']}/{reg}"
                rows.append(({"id": rid, "source": "e47_policy", "permissions": "libre", "state": st, "questions": qs,
                              "kind": it["kind"]},
                             {"id": rid, "q": tg, "k": k, "g": f"e47_policy|{it['pair']}"}))
                if reg == "prose" and it["gold_span"]:
                    lab = [0 if j == gi else -1 for j in range(len(B2.options(q)))]
                    ev.append({"id": rid, "source": "e47_policy",
                               "questions": [{"qid": "q", "lab": lab, "words": B2.word_ids(st, [it["gold_span"]])}]})
        i += 1
    return rows, ev


def sharc_rows(k):
    """ShARC train in the E40 build_sets.sharc() format (same state text and questions as the dev eval)."""
    rows = []
    for x in json.load(open(SHARC)):
        lines = [x["snippet"].strip(), "", "Scenario: " + (x["scenario"].strip() or "(none given)")]
        for h in x["history"]:
            lines.append(f"Q: {h['follow_up_question'].strip()} A: {h['follow_up_answer'].strip()}")
        lines.append("User question: " + x["question"].strip())
        state = "\n".join(lines)
        if len(state) > SHARC_MAX:
            continue
        gold = {"Yes": "yes", "No": "no", "Irrelevant": "irrelevant"}.get(x["answer"], "more_info")
        qs = {"q": {"type": "choice",
                    "instructions": "Given the rule and what the user has said, what is the answer to the user's question?",
                    "criteria": SHARC_CRITERIA}}
        tg = {"q": B2.target(qs["q"], gold)[0]}
        if gold in ("yes", "no"):
            qs["qb"] = {"type": "noul", "instructions": x["question"].strip()}
            tg["qb"] = B2.target(qs["qb"], gold == "yes")[0]
        rid = f"e47_sharc/{x['utterance_id']}"
        rows.append(({"id": rid, "source": "e47_sharc", "permissions": "restricted", "state": state, "questions": qs,
                      "kind": gold}, {"id": rid, "q": tg, "k": k, "g": f"e47_sharc|{x['tree_id']}"}))
    return rows


def main(audit=False):
    """audit: the prod4 build (build_prod4.py): same streams, label fixes from audit_fixes.py, other output names."""
    global ROOT, SRC, OUT, D47, SHARC
    name, pk = ("prod4", "e64") if audit else ("prod3", "e47")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_policy", type=int, default=6000)
    ap.add_argument("--n_policy_ev", type=int, default=3000, help="cap on policy evidence entries")
    ap.add_argument("--k_policy", type=int, default=3)
    ap.add_argument("--k_sharc", type=int, default=2, help="ShARC is the only real rule text; x2 makes it about a quarter of the new decisions")
    ap.add_argument("--k_check", type=int, default=3)
    ap.add_argument("--k_cf", type=int, default=4)
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--bench", required=True, help="E37 bench JSONL (13-gram decontamination; eval only, not shipped)")
    ap.add_argument("--sharc", required=True, help="sharc_train.json (ShARC train, CC BY-SA 3.0; not shipped)")
    ap.add_argument("--policy_eval", default=None, help="policy_v0 eval set (default data/v3/e38/policy_v0.jsonl)")
    ap.add_argument("--data_root", default=None, help="default $HOROPTER_DATA or the current directory")
    ap.add_argument("--tokenizer", default="jhu-clsp/ettin-encoder-1b", help="length counts (the Ettin sizes share it)")
    ap.add_argument("--check_tag", default="v3s" if audit else "v2", help="check_v2_data.py assemble --tag")
    a = ap.parse_args()
    if a.data_root:
        ROOT = Path(a.data_root).resolve()
    SRC, OUT, D47 = ROOT / "data/v3/prod", ROOT / f"data/v3/{name}", ROOT / f"data/v3/{pk}"
    B2.ROOT, B2.D38 = ROOT, ROOT / "data/v3/e38"       # check2_rows / cf_rows read E39's inputs through its globals
    SHARC = Path(a.sharc)
    policy_eval = Path(a.policy_eval) if a.policy_eval else B2.D38 / "policy_v0.jsonl"
    if not policy_eval.exists():
        ap.error(f"{policy_eval} not found: make it with policy_gen.py --n 600 --seed 0 (its states are kept out)")
    rng = random.Random(a.seed)

    # held-out generated evals: E38b policy_v0 and the new policy_v3 dev set (seed 0, 600 policies)
    D47.mkdir(parents=True, exist_ok=True)
    dev3 = D47 / "policy_v3_dev.jsonl"
    with open(dev3, "w") as f:
        r0 = random.Random(0)
        for i in range(600):
            for it in G3.make(r0, i):
                f.write(json.dumps(it) + "\n")
    held = {json.loads(l)["prose_state"] for l in open(policy_eval)}
    held |= {json.loads(l)["prose_state"] for l in open(dev3)}

    pol, pol_ev = policy_rows(a.n_policy, rng, a.k_policy, held)
    rng.shuffle(pol_ev)
    sh = sharc_rows(a.k_sharc)
    check_file = B2.D38 / f"check_train_{a.check_tag}.jsonl"
    if audit and not check_file.exists():
        ap.error(f"{check_file} not found: check_v2_data.py assemble --split stratified --tag {a.check_tag}")
    ck = B2.check2_rows(a.k_check, check_file)
    cf, cf_ev = B2.cf_rows(a.k_cf)
    bench = set()
    for r in map(json.loads, open(a.bench)):
        bench |= B2.ngrams(r["state"] if isinstance(r["state"], str) else json.dumps(r["state"]))
    stats, keep = Counter(), []
    if audit:
        import audit_fixes as AF
        cf, cf_ev = AF.fix_cf(cf, cf_ev, SRC, ROOT, stats)
        AF.mark_topics(pol, sh, ck, cf, SRC, stats)
    for row, tg in pol + sh + ck + cf:
        if B2.ngrams(row["state"]) & bench:
            stats[f"dropped_13gram_{row['source']}"] += 1
            continue
        keep.append((row, tg))
        stats[f"rows_{row['source']}"] += 1
        stats[f"decisions_{row['source']}"] += len(tg["q"]) * tg["k"]
        if "kind" in row:
            stats[f"kind_{row['source']}_{row['kind']}"] += 1
    ids = {r["id"] for r, _ in keep}
    ev_new = [e for e in pol_ev[:a.n_policy_ev] + cf_ev if e["id"] in ids]
    stats["evidence_entries_new"] = len(ev_new)

    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("targets", "lengths"):                 # the E34 pools: links, not copies
        (OUT / sub).mkdir(exist_ok=True)
        for f in (SRC / sub).iterdir():
            dst = OUT / sub / f.name
            if not dst.exists():
                os.symlink(f.resolve(), dst)
    pool = D47 / f"pool_{pk}.jsonl"
    with open(pool, "w") as f:
        for r, _ in keep:
            f.write(json.dumps({k: v for k, v in r.items() if k != "kind"}) + "\n")
    with gzip.open(OUT / f"targets/{pk}.jsonl.gz", "wt") as f:
        for _, t in keep:
            f.write(json.dumps(t) + "\n")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    s_len = [len(tok(r["state"], add_special_tokens=False)["input_ids"]) for r, _ in keep]
    q_len = [sum(len(tok(q["instructions"], add_special_tokens=False)["input_ids"]) + 4 * (1 + len(B2.options(q)))
                 for q in r["questions"].values()) for r, _ in keep]
    json.dump({"ids": [r["id"] for r, _ in keep], "s": s_len, "q": q_len}, gzip.open(OUT / f"lengths/{pk}.json.gz", "wt"))
    stats["over_window_2048"] = sum(s > 2048 for s in s_len)
    with gzip.open(OUT / f"evidence_{name}.jsonl.gz", "wt") as f:
        for line in gzip.open(SRC / "evidence_a25.jsonl.gz", "rt"):
            f.write(line)
        for e in ev_new:
            f.write(json.dumps(e) + "\n")
    man = json.load(open(SRC / "manifest.json"))
    man["pools"][pk] = str(pool.relative_to(ROOT))
    man["evidence"] = str((OUT / f"evidence_{name}.jsonl.gz").relative_to(ROOT))
    args = {k: v for k, v in vars(a).items() if k in ("n_policy", "n_policy_ev", "k_policy", "k_sharc", "k_check", "k_cf", "seed")}
    man[f"built_{pk}"] = {"by": f"training/data/build_{name}.py", "args": args, "stats": dict(stats)}
    for f in ("eval_a25_dev.jsonl", "eval_a25_test.jsonl", "eval_a25_split.json"):
        dst = OUT / f
        if not dst.exists():
            os.symlink((SRC / f).resolve(), dst)
    json.dump(man, open(OUT / "manifest.json", "w"), indent=1)
    json.dump(dict(stats), open(OUT / f"{name}_stats.json", "w"), indent=1)
    print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main()
