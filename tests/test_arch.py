# SPDX-License-Identifier: MIT
"""Architecture switches (model.ARCH) and loss options, on a tiny random model (CPU, fp32, no weights needed)."""
import copy

import pytest
import torch
from transformers import ModernBertConfig

from horopter import losses as L
from horopter.fast import stateq
from horopter.model import Answer, HoropterModel, LoRAGate, apply_lora, masks

ARCHS = [{}, {"q_local": "full"}, {"ev_pool": "softmax"}, {"q_pool": "attn"}, {"opt_attn": "all"},
         {"q_local": "full", "ev_pool": "softmax", "q_pool": "attn", "opt_attn": "all"}]


def build(arch, seed=0):
    torch.manual_seed(seed)
    c = ModernBertConfig(vocab_size=200, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4,
                         local_attention=16, pad_token_id=0, max_position_embeddings=512, global_attn_every_n_layers=3)
    c.local_rope_theta = c.global_rope_theta
    return HoropterModel(config=c, arch=arch).eval()


def batch(S, blocks, opt_attn=False, seed=1):
    """One pack: S state tokens, then blocks = [(length, option-group or None)]; a block's tokens depend on its place
    in the list handed in only through its own seed."""
    g = torch.Generator().manual_seed(seed)
    ids, pos, blk = [torch.randint(1, 200, (S,), generator=g)], [torch.arange(S)], [torch.zeros(S, dtype=torch.long)]
    rng, o, first = [], S, {}
    for i, (n, grp, sd) in enumerate(blocks, 1):
        ids.append(torch.randint(1, 200, (n,), generator=torch.Generator().manual_seed(sd)))
        pos.append(torch.arange(S, S + n))
        b = first.setdefault(grp, i) if opt_attn and grp is not None else i
        blk.append(torch.full((n,), b))
        rng.append((o, n))
        o += n
    M = max(n for _, n in rng)
    qt, qm = torch.zeros(len(rng), M, dtype=torch.long), torch.zeros(len(rng), M)
    for j, (a, n) in enumerate(rng):
        qt[j, :n], qm[j, :n] = torch.arange(a, a + n), 1
    return {"ids": torch.cat(ids)[None], "pos": torch.cat(pos)[None], "blk": torch.cat(blk)[None],
            "q_pack": torch.zeros(len(rng), dtype=torch.long), "q_tok": qt, "q_tok_m": qm, "s_tok": torch.zeros(1, S),
            "s_m": torch.ones(len(rng), S)}


Q1 = [(7, None, 11), (9, "a", 12), (8, "a", 13)]
Q2 = [(5, None, 21), (6, "b", 22), (6, "b", 23), (10, "b", 24)]


@pytest.mark.parametrize("arch", ARCHS, ids=lambda a: "+".join(a) or "released")
@torch.no_grad()
def test_cached_equals_full_and_questions_stay_independent(arch):
    m, oa = build(arch), "opt_attn" in arch
    full = m(batch(90, Q1 + Q2, oa))
    alone = m(batch(90, Q1, oa))
    for k in ("rel", "ev_s", "q"):
        assert (full[k][:3] - alone[k]).abs().max() < 5e-5, k        # adding a question changes nothing
    cached = stateq.Split(m).forward(batch(90, Q1 + Q2, oa))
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
    assert (r - m._heads(qp, st2, qt, qm, sm)["rel"]).abs().max() < 1e-5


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
    b = batch(50, Q1, True)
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
