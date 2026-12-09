# SPDX-License-Identifier: MIT
"""E43: an "extract" adapter. Question-side LoRA + heads trained so that, for "Does the text give <a value>?", the
SUPPORT channel of option "true" marks exactly the value's tokens (and nothing when it is absent), and the noul answer is
present / absent. The output is still an ordinary served support span; score.extract's regex turns it into a typed
value (score.extract_global: regex candidates ranked by support), and checkpoints are selected on that end-to-end
exact-match rate (the regex is in the loop).

    python training/extract/train_extract.py --trunk <exported horopter dir> --quant w8 --out <adapter dir>
Data: $HOROPTER_EXTRACT_DATA (default $HOROPTER_DATA/data/v3/extract) holds high.jsonl / low.jsonl (gen.py)
Splits (data/high.jsonl): categories in --holdout_cats are test only (unseen value types); other rows are split by
source document, sha1 % 5: 0 = test, 1 = dev (selection), else train. data/low.jsonl is test only.
"""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))       # the horopter package
sys.path.insert(0, str(HERE.parent))           # training/ (train_evidence)
import train_evidence as TE  # noqa: E402
from horopter import runtime  # noqa: E402
from horopter.model import SUP  # noqa: E402

import score as S  # noqa: E402
from cats import DATA, norm  # noqa: E402


def doc_of(row_id):
    return row_id.split("-absent")[0].split("-c")[0].rsplit("-", 1)[0] if "-d" in row_id else \
        row_id.split("-absent")[0].split("-c")[0]


def split_of(row, holdout):
    if row["cat"] in holdout or row.get("src_cat") in holdout:
        return "test_unseen"
    h = int(hashlib.sha1(doc_of(row["id"]).encode()).hexdigest(), 16) % 5
    return "test" if h == 0 else "dev" if h == 1 else "train"


def item(row):
    st = row["state"]
    if row["present"]:
        v, sp, i = row["value"], [], st.find(row["value"])
        while i >= 0:
            sp.append((i, i + len(v)))
            i = st.find(v, i + 1)
        tgt, gold = {0: (sp, None)}, 0
        d = []
        if row.get("decoy"):
            j = st.find(row["decoy"])
            d = [(j, j + len(row["decoy"]))] if j >= 0 else []
    else:
        tgt, gold, d = {0: ([], None)}, 1, []       # absent: no support anywhere, answer false
    return {"state": st, "qs": [(row["question"], gold, tgt)], "src": row["cat"], "label": "present" if row["present"]
            else "absent", "D": d, "row": row}


@torch.no_grad()
def regex_eval(st, rows, bs=8):
    """End-to-end on rows: SUPPORT scores of option true -> score.extract_global (regex candidates ranked by support)
    -> exact; p_true > 0.5 decides present / absent."""
    st.model.eval()
    ok, pres_ok, abs_ok, n_p, n_a = [], 0, 0, 0, 0
    for i in range(0, len(rows), bs):
        batch = rows[i:i + bs]
        for (z, rel, es, gold, tgt, offs, q, r) in TE.forward(st, batch):
            row = r["row"]
            p_true = float(z.float().softmax(-1)[0])
            L = min(len(offs), es.shape[1])
            sup = es[0, :L, SUP].float().sigmoid().cpu().numpy().tolist()
            val, _ = S.extract_global(row["cat"], row["state"], offs[:L], sup)
            if row["present"]:
                n_p += 1
                hit = p_true > 0.5 and val is not None and norm(row["cat"], val) == norm(row["cat"], row["value"])
                pres_ok += hit
                ok.append(hit)
            else:
                n_a += 1
                hit = p_true <= 0.5 or val is None
                abs_ok += hit
                ok.append(hit)
    st.model.train()
    return {"end_to_end": round(float(np.mean(ok)), 4), "present_exact": round(pres_ok / max(n_p, 1), 4),
            "absent_null": round(abs_ok / max(n_a, 1), 4), "n": len(ok)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--quant", default="w8")
    ap.add_argument("--init", default="evidence", help="adapter to start from ('' = trunk)")
    ap.add_argument("--holdout_cats", nargs="*", default=["iban", "mac_address", "postal_code"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head_lr", type=float, default=3e-4)
    ap.add_argument("--ev_weight", type=float, default=2.0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--max_state", type=int, default=512)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    st = runtime.load(a.trunk, abstain_head=False, max_state=a.max_state, quant=a.quant or None)
    if a.init:
        st.use(a.init)
    rows = list(map(json.loads, open(DATA / "high.jsonl")))
    sp = {"train": [], "dev": [], "test": [], "test_unseen": []}
    for r in rows:
        sp[split_of(r, set(a.holdout_cats))].append(r)
    sp["low"] = list(map(json.loads, open(DATA / "low.jsonl")))
    built = {k: TE.build(st, [item(r) for r in v if r.get("value") or not r["present"]], rng) for k, v in sp.items()}
    for k, v in built.items():
        for b, r in zip(v, [r for r in sp[k] if r.get("value") or not r["present"]]):
            b["row"] = r
    print({k: len(v) for k, v in built.items()}, flush=True)
    res = {"args": vars(a), "sizes": {k: len(v) for k, v in built.items()}}
    res["before"] = {k: regex_eval(st, built[k]) for k in ("dev", "test", "test_unseen")}
    print("before", res["before"], flush=True)
    lora, heads = st.trainable()
    groups = [{"params": heads, "lr": a.head_lr}, {"params": lora, "lr": a.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    warm = max(1, int(0.06 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (a.steps - s) / (a.steps - warm))))
    train, order, run, curve, t0 = built["train"], [], [], [], time.time()
    best, best_sd = -1, None
    st.model.train()
    for step in range(1, a.steps + 1):
        if not order:
            order = list(range(len(train)))
            rng.shuffle(order)
        batch = [train[order.pop()] for _ in range(min(a.bs, len(order)))]
        loss, lce, lev = TE.losses(TE.forward(st, batch), a.ev_weight)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run.append((lce, lev))
        if step % a.eval_every == 0 or step == a.steps:
            dev = regex_eval(st, built["dev"])
            m = np.mean(run, 0)
            run = []
            curve.append({"step": step, "ce": round(float(m[0]), 4), "ev": round(float(m[1]), 4), "dev": dev,
                          "sec": round(time.time() - t0)})
            print(curve[-1], flush=True)
            if dev["end_to_end"] > best:
                best, best_sd = dev["end_to_end"], {k: v.float().cpu().clone() for k, v in st.adapter_state().items()}
    st.load_adapter({k: v.to(st.device) for k, v in best_sd.items()}, "extract")
    res["after"] = {k: regex_eval(st, built[k]) for k in ("dev", "test", "test_unseen", "low")}
    res["curve"], res["train_sec"] = curve, round(time.time() - t0)
    print("after (best dev checkpoint)", res["after"], flush=True)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in best_sd.items()}, str(out / "adapter.safetensors"))
    json.dump({"name": "extract", "trunk": Path(a.trunk).name, "quant": a.quant, "kind": "loraq+heads (E43 extract)",
               "r": st.r, "steps": a.steps, "init": a.init, "holdout_cats": a.holdout_cats, "eval": res["after"],
               "train_sec": res["train_sec"]}, open(out / "adapter.json", "w"), indent=1)
    json.dump(res, open(out / "eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
