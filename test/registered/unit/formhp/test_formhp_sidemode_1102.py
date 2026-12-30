"""formhp-sidemode-1102: thread B's side_context mirrors the scheduler loop's grad mode (formb230u crash: inference tensor
written in place by the no_grad main thread)."""
import torch

from flliper.srt import formhp_pdconc_tsafe as T
from flliper.srt.utils import common as uc


def _modes(monkeypatch, flag, **kw):
    monkeypatch.setattr(T, "enabled", lambda: True)
    monkeypatch.setattr(uc, "_ENABLE_TORCH_INFERENCE_MODE", flag, raising=False)
    with T.side_context(stream=None, **kw):
        return torch.is_inference_mode_enabled(), torch.is_grad_enabled()


def test_default_mirrors_a_no_grad_loop(monkeypatch):
    assert _modes(monkeypatch, False) == (False, False)


def test_default_mirrors_an_inference_mode_loop(monkeypatch):
    assert _modes(monkeypatch, True) == (True, False)


def test_explicit_values_keep_their_meaning(monkeypatch):
    assert _modes(monkeypatch, False, inference=True)[0] is True
    assert _modes(monkeypatch, True, inference=False) == (False, False)


def test_a_tensor_made_beside_is_writable_by_the_no_grad_main_thread(monkeypatch):
    monkeypatch.setattr(T, "enabled", lambda: True)
    monkeypatch.setattr(uc, "_ENABLE_TORCH_INFERENCE_MODE", False, raising=False)
    with T.side_context(stream=None):
        buf = torch.empty(8, dtype=torch.int64)
    with torch.no_grad():
        buf[:4].copy_(torch.arange(4))      # raised 'Inplace update to inference tensor' before the fix
    assert buf[:4].tolist() == [0, 1, 2, 3]
