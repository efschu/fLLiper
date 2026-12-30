"""The fused launches' self-test (gguf_fuse.selftest) through Triton's interpreter: a rounding step apart is right, and the distance is said; a wrong value, a number missing, a dead lane let through are refused."""
import os

os.environ.setdefault("TRITON_INTERPRET", "1")
import pytest
import torch

from flliper.srt.expfmt.kernel_impl import gguf_fuse as gf

pytestmark = pytest.mark.skipif(not (gf._HAS_TRITON and gf._INTERP), reason="Triton was imported without its interpreter")


@pytest.fixture(autouse=True, params=[torch.float32, torch.bfloat16], ids=["as it serves", "while a model is loaded"])
def no_card(monkeypatch, request):
    """.. and torch's own type as the loader may have it: the self-test asks with fp32 all the same."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *_a: None)
    whole, old = gf.swiglu, torch.get_default_dtype()

    def asked(gu, *a, **k):
        assert gu.dtype == torch.float32
        return whole(gu, *a, **k)

    monkeypatch.setattr(gf, "swiglu", asked)
    torch.set_default_dtype(request.param)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def test_as_it_is():
    ok, why = gf.selftest("cpu")
    assert ok and "swiglu" in why and "allowed 4e-06" in why


@pytest.mark.parametrize("kernel", ["ksum", "swiglu"])
@pytest.mark.parametrize("by,right", [(3e-7, True), (1e-3, False)])
def test_how_far_it_may_be(monkeypatch, kernel, by, right):
    whole = getattr(gf, kernel)
    monkeypatch.setattr(gf, kernel, lambda *a, **k: (lambda v: (v.double() * (1 + by)).to(v.dtype))(whole(*a, **k)))
    ok, why = gf.selftest("cpu")
    assert ok is right and (right or kernel in why)


def test_a_dead_lane_let_through_is_refused(monkeypatch):
    whole = gf.ksum
    monkeypatch.setattr(gf, "ksum", lambda y, w, live, *a: whole(y, w, None, *a))
    ok, why = gf.selftest("cpu")
    assert not ok and "ksum(mask=True" in why and "inf" in why


def test_a_missing_limit_is_refused(monkeypatch):
    whole = gf.swiglu
    monkeypatch.setattr(gf, "swiglu", lambda gu, i, live, limit=0.0: whole(gu, i, live, 0.0))
    ok, why = gf.selftest("cpu")
    assert not ok and "limit=10" in why
