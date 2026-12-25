# SPDX-License-Identifier: MIT
"""State KV cache. Design B makes the state encoding question-blind and adapter-blind (state tokens attend only
the state, and the question-path LoRA is gated off on them), so a single-pack forward splits into
    state pass:     the frozen trunk over [CLS] state [SEP] alone; keeps every layer's post-rotary K, V and the final
                    normed state hidden states (LRU-cached by state token ids)
    question pass:  the question blocks alone, LoRA on every token, attending the cached state K, V plus their own
                    block (same design-B and sliding-window masks as horopter.model.masks)
and the heads read the cached state. Same function as HoropterModel.forward up to kernel rounding; one state encoding
then serves the router-chosen adapter, the evidence adapter and later requests about the same state.

    split = stateq.install(st)          # patches st.model.forward; multi-pack batches (the router) keep the full path
"""
import collections

import torch
import torch.nn.functional as F
from transformers.models.modernbert.modeling_modernbert import apply_rotary_pos_emb

from ..model import LoRALinear


def _lin(m, x, lora):
    if isinstance(m, LoRALinear):
        return m(x) if lora else m.base(x)
    return m(x)


def _qkv(lay, x, pos, lora):
    at = lay.attn
    qkv = _lin(at.Wqkv, lay.attn_norm(x), lora).view(x.shape[0], -1, 3, at.num_heads, at.head_dim)
    cos, sin = at.rotary_emb(qkv, position_ids=pos)
    q, k, v = qkv.transpose(3, 1).unbind(dim=2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


def _out(lay, x, a, lora):
    at = lay.attn
    x = x + _lin(at.Wo, a.transpose(1, 2).reshape(x.shape[0], -1, at.all_head_size), lora)
    mlp = lay.mlp
    i, g = _lin(mlp.Wi, lay.mlp_norm(x), lora).chunk(2, dim=-1)
    return x + _lin(mlp.Wo, mlp.act(i) * g, lora)


def state_layer(lay, x, pos, band, gmask=None):
    """One frozen layer over state tokens only. band: the sliding-window mask of local layers; gmask: the mask of
    global layers (None = no padding, attend everything)."""
    q, k, v = _qkv(lay, x, pos, False)
    m = band if lay.attn.local_attention != (-1, -1) else gmask
    a = F.scaled_dot_product_attention(q, k, v, attn_mask=m)
    return _out(lay, x, a, False), k, v


def question_layer(lay, x, pos, ks, vs, gm, lm):
    """One layer over question tokens, keys/values = cached state + the question tokens."""
    q, k, v = _qkv(lay, x, pos, True)
    m = lm if lay.attn.local_attention != (-1, -1) else gm
    a = F.scaled_dot_product_attention(q, torch.cat([ks, k], 2), torch.cat([vs, v], 2), attn_mask=m)
    return _out(lay, x, a, True)


class StateKV:
    """Every layer's K and V of one state in one buffer, [layers, 2, heads, tokens, head_dim], allocated when the state
    is encoded. The layers' own tensors must not be kept: V is a view of the layer's whole Q/K/V output, so keeping it
    holds Q and K too (twice the memory), and one large buffer goes back to the system when the state is evicted.
    dtype: a float dtype, or torch.int8 (one scale per layer, K/V, head and token; decoded a layer at a time)."""

    def __init__(self, n_layers, k, dtype=None):
        _, H, S, D = k.shape
        self.out = k.dtype
        self.buf = torch.empty(n_layers, 2, H, S, D, dtype=dtype or k.dtype, device=k.device)
        self.scale = torch.empty(n_layers, 2, H, S, 1, dtype=k.dtype, device=k.device) if dtype == torch.int8 else None

    def put(self, i, k, v):
        for j, x in enumerate((k[0], v[0])):
            if self.scale is None:
                self.buf[i, j].copy_(x)
            else:
                s = self.scale[i, j]
                torch.amax(x.abs(), -1, keepdim=True, out=s)
                s.div_(127).clamp_(min=1e-12)
                self.buf[i, j].copy_((x / s).round_())

    def __len__(self):
        return len(self.buf)

    def __getitem__(self, i):
        kv = self.buf[i].to(self.out)             # no copy when the stored dtype is the model's
        if self.scale is not None:
            kv = kv.mul_(self.scale[i])
        return kv[0][None], kv[1][None]

    def __iter__(self):
        return (self[i] for i in range(len(self)))


class Split:
    def __init__(self, model, cache_size=4, compile=False, kv_dtype=None):
        self.m, self.cache, self.cache_size, self.kv_dtype = model, collections.OrderedDict(), max(1, cache_size), kv_dtype
        self.full = model.forward
        self.hits = self.misses = 0
        self.sl, self.ql = state_layer, question_layer
        if compile:
            self.sl, self.ql = torch.compile(state_layer, dynamic=True), torch.compile(question_layer, dynamic=True)

    def reset(self):
        self.cache.clear()

    def encode_state(self, ids, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        while len(self.cache) >= self.cache_size:     # before encoding: never cache_size + 1 states
            self.cache.popitem(last=False)
        m, w = self.m, self.m.window
        S = ids.shape[1]
        pos = torch.arange(S, device=ids.device)[None]
        band = ((pos[0, :, None] - pos[0, None, :]).abs() <= w // 2)[None, None]
        h = m.bert.embeddings(input_ids=ids)
        kv = None
        for i, lay in enumerate(m.bert.layers):
            h, k, v = self.sl(lay, h, pos, band)
            if kv is None:
                kv = StateKV(len(m.bert.layers), k, self.kv_dtype)
            kv.put(i, k, v)
            del k, v
        ent = (kv, m.bert.final_norm(h))
        self.cache[key] = ent
        return ent

    def forward(self, b):
        if b["ids"].shape[0] != 1:
            return self.full(b)
        blk, pos, ids = b["blk"][0], b["pos"][0], b["ids"]
        S = b["s_tok"].shape[1]                   # Smax = this pack's state length ([CLS] state [SEP])
        key = b.get("_state_key")
        if key is None:
            key = tuple(ids[0, :S].tolist())
        kv, hs = self.encode_state(ids[:, :S], key)
        # question tokens = every non-pad token after the state
        qsel = (blk[S:] > 0).nonzero()[:, 0] + S
        qb, qp = blk[qsel], pos[qsel]
        w = self.m.window
        near_q = (qp[:, None] - qp[None, :]).abs() <= w // 2
        to_s = torch.ones(len(qsel), S, dtype=torch.bool, device=qp.device)
        near_s = to_s if self.m.q_full else (qp[:, None] - torch.arange(S, device=qp.device)[None]).abs() <= w // 2

        def qmasks(grp):
            same = grp[:, None] == grp[None, :]
            return torch.cat([to_s, same], 1)[None, None], torch.cat([near_s, same & near_q], 1)[None, None]

        gm, lm = qmasks(qb)
        cut = self.m.L - self.m.opt_layers
        gmo, lmo = qmasks(b.get("ogrp", b["blk"])[0][qsel]) if self.m.opt_layers else (gm, lm)
        x = self.m.bert.embeddings(input_ids=ids[:, qsel])
        if self.m.lora_gate is not None:
            self.m.lora_gate.mask = None          # every token here is a question token
        for i, (lay, (ks, vs)) in enumerate(zip(self.m.bert.layers, kv)):
            g_, l_ = (gm, lm) if i < cut else (gmo, lmo)
            x = self.ql(lay, x, qp[None], ks, vs, g_, l_)
        hq = self.m.bert.final_norm(x)[0]
        # map the flat [B * T] question-token indices of the batch to rows of hq
        T = ids.shape[1]
        row = torch.full((T,), 0, dtype=torch.long, device=ids.device)
        row[qsel] = torch.arange(len(qsel), device=ids.device)
        qt = hq[row[b["q_tok"] % T]]
        qm = b["q_tok_m"]
        qpool = self.m.pool(qt, qm)
        state = hs.expand(qt.shape[0], -1, -1)
        return self.m._heads(qpool, state, qt, qm, b["s_m"])


def install(st, cache_size=4, compile=False, kv_dtype=None):
    sp = Split(st.model, cache_size, compile, kv_dtype)
    st.model.forward = sp.forward
    return sp
