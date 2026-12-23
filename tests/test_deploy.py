# SPDX-License-Identifier: MIT
"""fast=None / True / False, the CPU state cache's storage and put_state, on a tiny random model (no weights needed)."""
import warnings
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("pydantic")

from horopter import fast  # noqa: E402
from horopter.fast import stateq  # noqa: E402


def test_state_kv_holds_only_what_it_needs():
    qkv = torch.randn(1, 50, 3 * 4 * 8).view(1, 50, 3, 4, 8).transpose(3, 1)
    _, k, v = qkv.unbind(2)                                  # views of one tensor, as in the layer
    for dtype, tol in ((None, 0), (torch.bfloat16, 0.02), (torch.int8, 0.02)):
        kv = stateq.StateKV(2, k, dtype)
        kv.put(0, k, v), kv.put(1, v, k)
        assert kv.buf.untyped_storage().nbytes() == 2 * 2 * k.numel() * kv.buf.element_size()
        for (a, b), (x, y) in zip(kv, ((k, v), (v, k))):
            assert a.shape == k.shape and a.dtype == k.dtype
            assert (a - x).abs().max() <= tol and (b - y).abs().max() <= tol
        before = kv.buf.clone()
        list(kv)                                             # reading never changes what is stored
        assert torch.equal(before, kv.buf)


def test_attach_choices(monkeypatch):
    made = []
    monkeypatch.setattr(fast, "FastPath", lambda st, **kw: made.append(kw) or "fp")
    st = SimpleNamespace(device="cpu")
    assert fast.attach(st, False, slots=2) is None and not made
    assert fast.attach(st, None, slots=2) == "fp" and fast.attach(st, True, slots=5) == "fp"
    assert made == [{"slots": 2}, {"slots": 5}]


def test_attach_falls_back_only_when_not_asked(monkeypatch):
    import builtins
    real = builtins.__import__

    def broken(name, g=None, l=None, fromlist=(), level=0):
        if level and "stateq" in (fromlist or ()):
            raise ImportError("too old")
        return real(name, g, l, fromlist, level)
    monkeypatch.setattr(builtins, "__import__", broken)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        assert fast.attach(SimpleNamespace(device="cpu"), None) is None
    assert "plain path" in str(w[0].message)


def test_put_state_without_a_cache_says_so():
    from horopter.service import Service, ServiceError
    s = SimpleNamespace(fast=None, tokenize=lambda r: {"state_text": "x", "state_id": "i", "state_tokens": 9, "limit": 5,
                                                         "truncated": True})
    with pytest.raises(ServiceError):
        Service.put_state(s, {"state": "x"})
    assert Service.put_state(s, {"state": "x", "allow_truncation": True})["cached"] is False
