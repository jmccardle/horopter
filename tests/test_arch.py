# SPDX-License-Identifier: MIT
"""Architecture switches (model.ARCH) and loss options, on a tiny random model (CPU, fp32, no weights needed)."""
import copy

import pytest
import torch
from transformers import ModernBertConfig

from horopter import losses as L
from horopter.fast import stateq
from horopter.model import Answer, HoropterModel, LoRAGate, apply_lora, masks
from horopter.packing import FastCollator, typed_pack

ARCHS = [{}, {"q_local": "full"}, {"ev_pool": "softmax"}, {"q_pool": "attn"}, {"opt_attn": "top4"},
         {"opt_attn": "all"}, {"q_local": "full", "ev_pool": "softmax", "q_pool": "attn", "opt_attn": "top4"}]


def build(arch, seed=0):
    torch.manual_seed(seed)
    c = ModernBertConfig(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                         local_attention=16, pad_token_id=0, max_position_embeddings=512, global_attn_every_n_layers=3)
    c.local_rope_theta = c.global_rope_theta
    return HoropterModel(config=c, arch=arch).eval()


def batch(S, blocks, seed=1):
    """One pack: S state tokens, then blocks = [(length, option-group or None, seed)]; a block's tokens depend on its
    place in the list handed in only through its own seed."""
    g = torch.Generator().manual_seed(seed)
    ids, pos = [torch.randint(1, 200, (S,), generator=g)], [torch.arange(S)]
    blk, ogrp = [torch.zeros(S, dtype=torch.long)], [torch.zeros(S, dtype=torch.long)]
    rng, o, first = [], S, {}
    for i, (n, grp, sd) in enumerate(blocks, 1):
        ids.append(torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(sd)))
        pos.append(torch.arange(S, S + n))
        blk.append(torch.full((n,), i))
        ogrp.append(torch.full((n,), first.setdefault(grp, i) if grp is not None else i))
        rng.append((o, n))
        o += n
    M = max(n for _, n in rng)
    qt, qm = torch.zeros(len(rng), M, dtype=torch.long), torch.zeros(len(rng), M)
    for j, (a, n) in enumerate(rng):
        qt[j, :n], qm[j, :n] = torch.arange(a, a + n), 1
    return {"ids": torch.cat(ids)[None], "pos": torch.cat(pos)[None], "blk": torch.cat(blk)[None],
            "ogrp": torch.cat(ogrp)[None], "q_pack": torch.zeros(len(rng), dtype=torch.long), "q_tok": qt,
            "q_tok_m": qm, "s_tok": torch.zeros(1, S), "s_m": torch.ones(len(rng), S)}


Q1 = [(7, None, 11), (9, "a", 12), (8, "a", 13)]
Q2 = [(5, None, 21), (6, "b", 22), (6, "b", 23), (10, "b", 24)]


@pytest.mark.parametrize("arch", ARCHS, ids=lambda a: "+".join(f"{k}={v}" for k, v in a.items()) or "released")
@torch.no_grad()
def test_cached_equals_full_and_questions_stay_independent(arch):
    m = build(arch)
    full = m(batch(90, Q1 + Q2))
    alone = m(batch(90, Q1))
    for k in ("rel", "ev_s", "q"):
        assert (full[k][:3] - alone[k]).abs().max() < 5e-5, k        # adding a question changes nothing
    cached = stateq.Split(m).forward(batch(90, Q1 + Q2))
    for k in ("rel", "ev_s", "loc"):
        assert (full[k] - cached[k]).abs().max() < 5e-5, k           # cached state = training path


def test_released_model_has_the_same_initial_values():
    a, b = build({}).state_dict(), build(ARCHS[-1]).state_dict()
    assert set(a) < set(b) and all(torch.equal(v, b[k]) for k, v in a.items())


def test_padding_does_not_reach_the_evidence_pool():
    m = build({"ev_pool": "softmax"})
    qp, qt, qm, st = torch.randn(2, 64), torch.randn(2, 5, 64), torch.ones(2, 5), torch.randn(2, 30, 64)
    sm = torch.ones(2, 30)
    sm[:, 20:] = 0
    r = m._heads(qp, st, qt, qm, sm)["rel"]
    st2 = st.clone()
    st2[:, 20:] = 9.0
    st2[:, 0] = 9.0                                                  # [CLS] and [SEP] are excluded too
    st2[:, 19] = 9.0
    assert (r - m._heads(qp, st2, qt, qm, sm)["rel"]).abs().max() < 1e-5
    # empty-content state ([CLS] [SEP], S = 2) and negative-everywhere evidence give weight 0 without NaNs
    sm_empty = torch.zeros(2, 30)
    sm_empty[:, :2] = 1
    r_empty = m._heads(qp, st, qt, qm, sm_empty)["rel"]
    assert torch.isfinite(r_empty).all()
    assert (r_empty - m.rel(qp + m.evp_norm(m.evp_proj(torch.zeros(2, 256))))).abs().max() < 1e-5
    ev_neg = torch.full((2, 30, 2), -30.0)
    assert (m._ev_pool(qp, st, ev_neg, sm) - (qp + m.evp_norm(m.evp_proj(torch.zeros(2, 256))))).abs().max() < 1e-5


@pytest.mark.parametrize("n", [64, 2000])
@torch.no_grad()
def test_evidence_weight_does_not_depend_on_state_length(n):
    m = build({"ev_pool": "softmax"})
    ev = torch.full((1, n, 2), -5.0)                                 # typical score of a token that is not evidence
    assert m._ev_weights(ev, None).sum(1).max() < 0.02               # nothing fires: about no weight
    ev[0, n // 2, 0] = 4.0                                           # one support token fires
    w = m._ev_weights(ev, None).sum(1)[0]
    assert w[0] > 0.95 and w[1] < 0.02                               # full weight on support, still none on refute


def test_evidence_weights_have_finite_gradients():
    m = build({"ev_pool": "softmax"})
    ev, sm = torch.randn(2, 30, 2, requires_grad=True), torch.ones(2, 30)
    sm[1, 2:] = 0                                                    # the second state has no content
    (m._ev_weights(ev, sm) ** 2).sum().backward()
    assert torch.isfinite(ev.grad).all() and ev.grad[0].abs().sum() > 0 and torch.isfinite(m.evp_sink.grad).all()


@torch.no_grad()
def test_option_attention_needs_option_groups():
    b = batch(40, Q1)
    del b["ogrp"]
    with pytest.raises(KeyError):
        build({"opt_attn": "top4"})(b)
    build({})(b)                                                     # the released model does not need them


@torch.no_grad()
def test_top4_option_attention_binds_clauses_and_compares_siblings():
    m = build({"opt_attn": "top4"})
    r1 = m(batch(40, [(7, None, 11), (9, "a", 12), (8, "a", 13)]))["rel"]
    r2 = m(batch(40, [(7, None, 11), (9, "a", 12), (8, "a", 99)]))["rel"]
    assert (r1[0] - r2[0]).abs().max() < 5e-5                        # question block ignores option changes
    assert (r1[1] - r2[1]).abs().max() > 1e-4                        # option 1 sees sibling option 2
    r_swap = m(batch(40, [(7, None, 11), (8, "a", 13), (9, "a", 12)]))["rel"]
    assert (r1[1] - r_swap[2]).abs().max() < 5e-5 and (r1[2] - r_swap[1]).abs().max() < 5e-5
    # clause binding inside one option: early isolated layers keep A+B != A+notB on the shared A tokens
    S, pref = 20, torch.tensor([10, 11, 12])
    A, notA, B, notB = torch.tensor([21, 22]), torch.tensor([31, 32]), torch.tensor([41, 42]), torch.tensor([51, 52])
    opts = [torch.cat([pref, x, y]) for x in (A, notA) for y in (B, notB)]
    blks = [pref] + opts
    ids = torch.cat([torch.arange(1, S + 1)] + blks)[None]
    pos = torch.cat([torch.arange(S)] + [torch.arange(S, S + len(x)) for x in blks])[None]
    blk = torch.cat([torch.zeros(S, dtype=torch.long)] + [torch.full((len(x),), i) for i, x in enumerate(blks, 1)])[None]
    ogrp = torch.cat([torch.zeros(S, dtype=torch.long), torch.ones(len(pref), dtype=torch.long)] +
                     [torch.full((len(x),), 2) for x in opts])[None]
    M = max(len(x) for x in blks)
    qt, qm, o = torch.zeros(len(blks), M, dtype=torch.long), torch.zeros(len(blks), M), S
    for j, x in enumerate(blks):
        qt[j, :len(x)], qm[j, :len(x)], o = torch.arange(o, o + len(x)), 1, o + len(x)
    inp = {"ids": ids, "pos": pos, "blk": blk, "ogrp": ogrp, "q_pack": torch.zeros(len(blks), dtype=torch.long),
           "q_tok": qt, "q_tok_m": qm, "s_tok": torch.zeros(1, S), "s_m": torch.ones(len(blks), S)}
    qp = m(inp)["q"][1:]
    assert ((qp[0] + qp[3]) - (qp[1] + qp[2])).abs().max() > 1e-4


def test_collator_option_groups_never_collide():
    class Tok:
        cls_token_id, sep_token_id, pad_token_id = 1, 2, 0
        def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
            return {"input_ids": [3 + (ord(w[0]) % 50) for w in text.split()]}
    col = FastCollator(Tok(), max_state=32, max_q=16)
    its = [{"qid": "q1", "q": {"type": "noul", "instructions": "holds"}},
           {"qid": "q2", "q": {"type": "choice", "instructions": "pick", "criteria": {"a": "one", "b": "two", "c": "three"}}},
           {"qid": "q3", "q": {"type": "score", "instructions": "rate", "criteria": ["low", "high"]}}]
    pack, groups = typed_pack("alpha beta gamma", its)
    b = col([pack])
    S = b["s_tok"].shape[1]
    q_grps, o_grps = set(), []
    for g in groups:
        qb_toks = b["q_tok"][g["qb"], :int(b["q_tok_m"][g["qb"]].sum())]
        qg = int(b["ogrp"][0, qb_toks[0]])
        assert qg > 0 and qg not in q_grps
        q_grps.add(qg)
        ogs = {int(b["ogrp"][0, b["q_tok"][k, 0]]) for k in g["opts"]}
        assert len(ogs) == 1
        o_grps.append(ogs.pop())
    assert len(set(o_grps)) == len(groups) and not (q_grps & set(o_grps))
    assert (b["ogrp"][0, :S] == 0).all()
    p_mm, _ = typed_pack("alpha beta", its, opts=False)
    b_mm = col([p_mm])
    assert torch.equal(b_mm["blk"], b_mm["ogrp"])


def test_local_mask_reach():
    b = batch(90, Q1)
    near, full = masks(b["blk"], b["pos"], 16)[1][0, 0], masks(b["blk"], b["pos"], 16, True)[1][0, 0]
    q0 = 90                                                           # first question token, position 90
    assert near[q0, :90].nonzero()[:, 0].tolist() == list(range(82, 90))   # the released reach: the last 8 of 90
    assert full[90:, :90].all()
    assert torch.equal(near[:90], full[:90]) and torch.equal(near[90:, 90:], full[90:, 90:])


@pytest.mark.parametrize("arch,sees", [({}, False), ({"q_local": "full"}, True)])
def test_early_state_reaches_the_question_in_local_layers(arch, sees):
    """With every layer local, gradient from the relation output to state token 5 of 90 exists only with q_local=full."""
    m = build(arch)
    for l in m.bert.layers:
        l.attn.local_attention = (8, 8)
    b = batch(90, Q1)
    h = m.bert.embeddings(input_ids=b["ids"]).detach().requires_grad_()
    m.bert.embeddings.forward = lambda input_ids=None: h
    m(b)["rel"].sum().backward()
    assert (h.grad[0, 5].abs().sum() > 0) == sees


def test_evidence_scores_learn_from_the_answer():
    m = build({"ev_pool": "softmax"})
    m(batch(40, Q1))["rel"][:, 0].sum().backward()
    assert m.ms_s.weight.grad.abs().sum() > 0
    m = build({})
    m(batch(40, Q1))["rel"][:, 0].sum().backward()
    assert m.ms_s.weight.grad is None


@torch.no_grad()
def test_state_is_adapter_free_with_switches():
    m = build(ARCHS[-1])
    m.lora_gate = LoRAGate()
    ps = apply_lora(m.bert, 4, gate=m.lora_gate)
    b = batch(50, Q1)
    x = stateq.Split(m).encode_state(b["ids"][:, :50], "k")[1].clone()
    for p in ps:
        p.add_(torch.randn_like(p) * .1)
    assert torch.equal(x, stateq.Split(m).encode_state(b["ids"][:, :50], "k")[1])


def test_loss_options():
    torch.manual_seed(0)
    ans = Answer(8)
    rel = [torch.randn(k, 4) for k in (2, 3, 4)]
    its = [{"type": "noul", "target": [1, 0]}, {"type": "choice", "target": [0, 1, 0]}, {"type": "score", "target": [0, 0, 0, 1]}]
    res = [(ans.levels(None, r, i["type"]), r) for r, i in zip(rel, its)]
    base = L.typed_loss(res, its)
    assert torch.equal(base, L.typed_loss(res, its, L.row_weights([1, 2], 0)))
    assert L.row_weights([1, 2], 1) == pytest.approx([1.5, .75, .75])
    assert L.typed_loss(res, its, ordinal=.5) != base
    off = copy.deepcopy(its)
    off[0]["w_ans"] = 0.0
    assert L.typed_loss(res[:1], off[:1]) == 0
    # ordinal: a near miss costs less than a far one, plain cross-entropy cannot tell
    z = lambda k: torch.tensor([5.0 if j == k else 0.0 for j in range(4)])   # noqa: E731
    f = lambda k, o: L.typed_loss([(z(k), None)], its[2:], ordinal=o)   # noqa: E731
    assert torch.isclose(f(2, 0), f(0, 0)) and f(2, .5) < f(0, .5)
    free = [{**its[0], "stance": "free"}]
    assert torch.isclose(L.typed_stance_loss(res[:1], free, True), L.free_stance_ce(rel[0], torch.tensor([1., 0.])).mean())


def test_unknown_switch_is_refused():
    with pytest.raises(ValueError):
        build({"q_local": "wide"})
