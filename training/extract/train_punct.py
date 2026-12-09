# SPDX-License-Identifier: MIT
"""E56 (ROADMAP C8): the E43 extract adapter retrained so spans keep inner punctuation.

Same recipe as E43 beta-3 (train_extract.py: init = the trunk's evidence adapter, question-side LoRA + heads, 1,500 steps,
batch 8, lr 3e-4, ev_weight 2, same E43 split and holdout types). The treatment:
  --punct_data       add the E56 free-text rows (data/punct_train.jsonl: file names, versions, handles, URLs, emails,
                     paths, host names, package names), questions in the served field form;
  --oversample K     E43 train rows whose value has an inner '.' or ',' appear K times (K = 1: as E43);
  --punct_w W        evidence-loss weight of a positive punctuation-only token inside a value (W = 1: as E43);
  --boundary_w B     weight of the punctuation token right after a value (a negative: the sentence-final dot), so
                     the boundary stays crisp while inner dots are pushed up.
Checkpoint choice: mean of E43 dev end-to-end exact (train_extract.regex_eval, as E43) and the E56 punct dev score
(present: top served span text == value; absent: no span / p_true <= 0.5).

    python training/extract/train_punct.py --trunk <exported horopter dir> --out <adapter dir>
E56b (hard absent): add --extra_train $D/ha_punct_train.jsonl $D/ha_e43.jsonl --extra_pdev $D/ha_punct_dev.jsonl $D/ha_e43.jsonl
(D = $HOROPTER_EXTRACT_DATA; rows from gen_ha.py)
"""
import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as Fn
from safetensors.torch import save_file

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1]))       # the horopter package
sys.path.insert(0, str(HERE.parent))           # training/ (train_evidence)
import train_evidence as TE  # noqa: E402
import train_extract as TX  # noqa: E402
from cats import DATA  # noqa: E402
from horopter import runtime  # noqa: E402
from horopter.evidence import spans as served_spans  # noqa: E402
from horopter.model import REF, SUP, UNREL  # noqa: E402

PUNCT = re.compile(r"^[^\w\s]+$")
INNER = re.compile(r"\w[.,]\w")


def top_span_text(state, offs, sup):
    """E43 extractors.py 'top span text': the strongest served span, verbatim, trimmed of punctuation."""
    sp = served_spans(state, offs, np.asarray(sup)[:, None], 0, top=3)
    if not sp:
        return None
    t = max(sp, key=lambda s: s["weight"])
    return state[t["start"]:t["end"]].strip().strip(".,;:()\"'") or None


def tok_weights(offs, state, spans, wp, wb):
    w = np.ones(len(offs), np.float32)
    if (wp == 1 and wb == 1) or not spans:
        return w
    for t, o in enumerate(offs):
        if o is None or o[1] <= o[0] or not PUNCT.match(state[o[0]:o[1]].strip() or "x"):
            continue
        if any(o[0] < e and o[1] > s for s, e in spans):
            w[t] = wp
        elif any(e <= o[0] <= e + 1 for s, e in spans):
            w[t] = wb
    return w


def losses(res, ev_weight, wp, wb):
    """train_evidence.losses with per-token weights on the SUPPORT channel (normalised by the token count, as there)."""
    ce, ev = [], []
    for z, rel, es, gold, tgt, offs, q, r in res:
        k = z.shape[0]
        t = torch.zeros(k, device=z.device)
        t[gold] = 1
        ce.append(-(t * Fn.log_softmax(z.float(), -1)).sum())
        stance_t = torch.stack([t, 1 - t, torch.zeros_like(t)], -1)
        ce[-1] = ce[-1] + -(stance_t * Fn.log_softmax(rel[:, :UNREL].float(), -1)).sum(-1).mean()
        L = min(len(offs), es.shape[1])
        for j, (sup, ref) in tgt.items():
            for ch, spans in ((SUP, sup), (REF, ref)):
                if spans is None:
                    continue
                y = torch.from_numpy(TE.token_mask(offs[:L], spans)).to(es.device)
                m = torch.tensor([0.0 if o is None or o[1] <= o[0] else 1.0 for o in offs[:L]], device=es.device)
                w = torch.from_numpy(tok_weights(offs[:L], r["state"], spans, wp, wb)).to(es.device) if ch == SUP else 1.0
                l = Fn.binary_cross_entropy_with_logits(es[j, :L, ch].float(), y, reduction="none")
                ev.append((l * m * w).sum() / m.sum().clamp(min=1))
    lce = torch.stack(ce).mean()
    lev = torch.stack(ev).mean() if ev else torch.zeros((), device=lce.device)
    return lce + ev_weight * lev, lce.item(), lev.item()


@torch.no_grad()
def punct_eval(st, rows, bs=8):
    """Free-text rows: present -> top span text == value and p_true > 0.5; absent -> p_true <= 0.5 or no span."""
    st.model.eval()
    pres, absn = [], []
    for i in range(0, len(rows), bs):
        for (z, rel, es, gold, tgt, offs, q, r) in TE.forward(st, rows[i:i + bs]):
            row = r["row"]
            p_true = float(z.float().softmax(-1)[0])
            L = min(len(offs), es.shape[1])
            sup = es[0, :L, SUP].float().sigmoid().cpu().numpy().tolist()
            txt = top_span_text(row["state"], offs[:L], sup)
            if row["present"]:
                pres.append(p_true > 0.5 and txt == row["value"])
            else:
                absn.append(p_true <= 0.5 or max(sup[1:-1] or [0]) < 0.5)
    st.model.train()
    allr = pres + absn
    return {"score": round(float(np.mean(allr)), 4), "present_span_exact": round(float(np.mean(pres)), 4) if pres else None,
            "absent_null": round(float(np.mean(absn)), 4) if absn else None, "n": len(allr)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", required=True)
    ap.add_argument("--quant", default="")
    ap.add_argument("--init", default="evidence")
    ap.add_argument("--holdout_cats", nargs="*", default=["iban", "mac_address", "postal_code"])
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--head_lr", type=float, default=3e-4)
    ap.add_argument("--ev_weight", type=float, default=2.0)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--max_state", type=int, default=512)
    ap.add_argument("--punct_data", type=int, default=1)
    ap.add_argument("--oversample", type=int, default=2)
    ap.add_argument("--punct_w", type=float, default=4.0)
    ap.add_argument("--boundary_w", type=float, default=2.0)
    ap.add_argument("--extra_train", nargs="*", default=[], help="E56b: extra jsonl rows for training (rows with a "
                    "`split` field keep only split == train)")
    ap.add_argument("--extra_pdev", nargs="*", default=[], help="E56b: extra jsonl rows for the punct dev score "
                    "(rows with a `split` field keep only split == dev)")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap every split at this many rows")
    ap.add_argument("--out", required=True)
    ap.add_argument("--name", default="extract")
    ap.add_argument("--seed", type=int, default=13)
    a = ap.parse_args()
    out = Path(a.out)
    if (out / "adapter.safetensors").exists():
        sys.exit(f"refusing to overwrite {out}/adapter.safetensors")
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    st = runtime.load(a.trunk, abstain_head=False, max_state=a.max_state, quant=a.quant or None)
    if a.init:
        st.use(a.init)
    rows = list(map(json.loads, open(DATA / "high.jsonl")))
    sp = {"train": [], "dev": [], "test": [], "test_unseen": []}
    for r in rows:
        sp[TX.split_of(r, set(a.holdout_cats))].append(r)
    keep = lambda v: [r for r in v if r.get("value") or not r["present"]]  # noqa: E731
    sp = {k: keep(v) for k, v in sp.items()}
    n_inner = sum(1 for r in sp["train"] if r["present"] and INNER.search(r["value"]))
    train_rows = list(sp["train"])
    for _ in range(a.oversample - 1):
        train_rows += [r for r in sp["train"] if r["present"] and INNER.search(r["value"])]
    pdev = []
    if a.punct_data:
        train_rows += [json.loads(l) for l in open(DATA / "punct_train.jsonl")]
    pdev = [json.loads(l) for l in open(DATA / "punct_dev.jsonl")]
    for f in a.extra_train:
        train_rows += [x for x in map(json.loads, open(f)) if x.get("split", "train") == "train"]
    for f in a.extra_pdev:
        pdev += [x for x in map(json.loads, open(f)) if x.get("split", "dev") == "dev"]
    if a.limit:
        rng.shuffle(train_rows)
        train_rows, sp["dev"], pdev = train_rows[:a.limit], sp["dev"][:a.limit], pdev[:a.limit]
    sets = {"train": train_rows, "dev": sp["dev"], "pdev": pdev}

    def build(v):
        b = TE.build(st, [TX.item(r) for r in v], rng)
        for x, r in zip(b, v):
            x["row"] = r
        return b
    built = {k: build(v) for k, v in sets.items()}
    sizes = {k: len(v) for k, v in built.items()}
    print(sizes, "E43 train rows with inner . or , :", n_inner, flush=True)
    res = {"args": vars(a), "sizes": sizes, "e43_train_inner_rows": n_inner}
    res["before"] = {"dev": TX.regex_eval(st, built["dev"]), "pdev": punct_eval(st, built["pdev"])}
    print("before", res["before"], flush=True)
    lora, heads = st.trainable()
    groups = [{"params": heads, "lr": a.head_lr}, {"params": lora, "lr": a.lr}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    warm = max(1, int(0.06 * a.steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warm, max(0.0, (a.steps - s) / max(1, a.steps - warm))))
    train, order, run, curve, t0 = built["train"], [], [], [], time.time()
    best, best_sd = -1, None
    st.model.train()
    for step in range(1, a.steps + 1):
        if not order:
            order = list(range(len(train)))
            rng.shuffle(order)
        batch = [train[order.pop()] for _ in range(min(a.bs, len(order)))]
        loss, lce, lev = losses(TE.forward(st, batch), a.ev_weight, a.punct_w, a.boundary_w)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g["params"]], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        run.append((lce, lev))
        if step % a.eval_every == 0 or step == a.steps:
            dev, pdv = TX.regex_eval(st, built["dev"]), punct_eval(st, built["pdev"])
            sel = (dev["end_to_end"] + pdv["score"]) / 2
            m = np.mean(run, 0)
            run = []
            curve.append({"step": step, "ce": round(float(m[0]), 4), "ev": round(float(m[1]), 4), "dev": dev,
                          "pdev": pdv, "select": round(sel, 4), "sec": round(time.time() - t0),
                          "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0})
            print(curve[-1], flush=True)
            if sel > best:
                best, best_sd = sel, {k: v.float().cpu().clone() for k, v in st.adapter_state().items()}
    st.load_adapter({k: v.to(st.device) for k, v in best_sd.items()}, a.name)
    res["after"] = {"dev": TX.regex_eval(st, built["dev"]), "pdev": punct_eval(st, built["pdev"])}
    res["curve"], res["train_sec"] = curve, round(time.time() - t0)
    print("after (best checkpoint)", res["after"], flush=True)
    out.mkdir(parents=True, exist_ok=True)
    save_file({k: v.contiguous() for k, v in best_sd.items()}, str(out / "adapter.safetensors"))
    cfg = json.load(open(Path(a.trunk) / "config.json"))
    json.dump({"name": a.name, "trunk": Path(a.trunk).name, "p": cfg.get("run"), "quant": a.quant,
               "kind": "loraq+heads (E56 extract, inner punctuation)", "r": st.r, "steps": a.steps, "init": a.init,
               "holdout_cats": a.holdout_cats, "punct_data": a.punct_data, "oversample": a.oversample,
               "punct_w": a.punct_w, "boundary_w": a.boundary_w,
               "extra_train": [Path(f).name for f in a.extra_train], "extra_pdev": [Path(f).name for f in a.extra_pdev], "eval": res["after"], "train_sec": res["train_sec"],
               "description": "the value of a typed field in the text (Clairic fields); E56 keeps inner punctuation"},
              open(out / "adapter.json", "w"), indent=1)
    json.dump(res, open(out / "eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
