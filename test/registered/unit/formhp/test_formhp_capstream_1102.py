"""formhp-capstream-1102: capture streams never come from torch's stream pool (formb230v swap-engine segfault)."""
import torch

from flliper.srt.layers.attention import formhp_commit_graph as cg
from flliper.srt.distributed.device_communicators import barlink_abort_gate as bg


def test_private_stream_is_used_when_the_driver_makes_one(monkeypatch):
    sentinel = object()
    monkeypatch.setattr(bg, "make_private_poll_stream", lambda dev: sentinel)
    monkeypatch.delenv("FLLIPER_FORMHP_CAPTURE_PRIVATE_STREAM", raising=False)
    assert cg.private_capture_stream(torch.device("cuda", 0)) is sentinel


def test_pooled_stream_only_as_named_fallback(monkeypatch):
    pooled = object()
    monkeypatch.setattr(bg, "make_private_poll_stream", lambda dev: None)
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: pooled)
    assert cg.private_capture_stream(torch.device("cuda", 0)) is pooled


def test_switch_off_keeps_the_pooled_stream(monkeypatch):
    pooled, called = object(), []
    monkeypatch.setattr(bg, "make_private_poll_stream", lambda dev: called.append(dev) or object())
    monkeypatch.setattr(torch.cuda, "Stream", lambda device=None: pooled)
    monkeypatch.setenv("FLLIPER_FORMHP_CAPTURE_PRIVATE_STREAM", "0")
    assert cg.private_capture_stream(torch.device("cuda", 0)) is pooled and not called


def test_every_shared_capture_site_uses_the_private_stream():
    import inspect

    from flliper.srt.speculative import formhp_round_record as rr

    src = inspect.getsource(cg._TorchGraph) + inspect.getsource(rr.Recorder._enter_gated)  # formhp-capgate-1103: the body behind the capture gate
    assert "torch.cuda.Stream(" not in src
    assert src.count("private_capture_stream(") >= 3


def test_idle_and_swap_streams_are_private_too():
    import inspect

    from flliper.srt.layers.moe import formhp_swap_cascade as sc
    from flliper.srt.speculative import formhp_round_record as rr

    assert "private_capture_stream(dev)" in inspect.getsource(rr.fresh_event)
    src = inspect.getsource(sc)
    assert "stream = private_capture_stream(self.device)  # the refill stream" in src
    assert "tl.stream = private_capture_stream(dev)" in src
