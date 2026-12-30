"""qwen-ruecknahme-1223: the finite check of a state before its backup takes a sixteenth of the card's free line, not half of it, and asks for all it takes.

Start 9 of 23.12.2026 (f595a521af), nvidia-smi every 100 ms: 184 MiB of the 5090 went at each of 90 requests' ends, in nobody's booking. Behind two 72k prompts the card stood at 541 and 557 MiB (the
expert rows just mapped back): 361 and 373 MiB, under the hard line of 400. The check's own question had passed: it asked for twice its group, a group is there three times.
"""
from __future__ import annotations

import os
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from flliper.srt.mem_cache import state_finite as sf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
MIB = 1 << 20
#: the Qwen's state: 36 linear layers, 115 458 048 B a slot
LAYERS, TEMPORAL, CONV = 36, 786_432, 15_360


class _Held(TorchDispatchMode):
    """The bytes of every tensor the code makes, as long as somebody holds it."""

    def __init__(self):
        super().__init__()
        self.now = self.peak = 0
        self.seen = set()

    def __torch_dispatch__(self, func, types_, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        if isinstance(out, torch.Tensor):
            st = out.untyped_storage()
            key = st._cdata
            if key not in self.seen and st.data_ptr() not in {a.untyped_storage().data_ptr() for a in args if isinstance(a, torch.Tensor)}:
                n = st.nbytes()
                self.seen.add(key)
                self.now += n
                self.peak = max(self.peak, self.now)

                def gone(key=key, n=n):
                    self.now -= n
                    self.seen.discard(key)

                weakref.finalize(out, gone)
        return out


class _Card:
    """A tensor's shape on a card (no bytes behind it)."""

    def __init__(self, *shape):
        self.t = torch.empty(shape, dtype=torch.float32, device="meta")
        self.device, self.shape = types.SimpleNamespace(type="cuda"), self.t.shape

    def __getitem__(self, i):
        return self.t[i]

    def element_size(self):
        return 4


def _armed(monkeypatch, free_mib, states=1):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (int(free_mib * MIB), 32 << 30))
    return sf._vram_guard_ok(_Card(LAYERS, 97, TEMPORAL), _Card(LAYERS, 97, CONV), torch.arange(states))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(sf._GROUP_ENV, raising=False)
    monkeypatch.delenv(sf._GUARD_ENV, raising=False)


@pytest.mark.parametrize("states", [1, 3])
def test_the_question_covers_what_a_group_holds(monkeypatch, states):
    """The bytes the counting really holds at once, against what the guard asks for: never more, and more than the old question's twice the group."""
    monkeypatch.setenv(sf._GROUP_ENV, "2")
    t, c = torch.randn(12, 5, 65_536), torch.randn(12, 5, 1_280)
    t[7, 2, 9] = float("inf")
    idx = torch.arange(states)
    with _Held() as h:
        got = sf._counts(t, c, idx)
    group = sf._group_layers(t, c, states) * states * (65_536 + 1_280) * 4
    assert 2 * states * 65_536 * 4 * sf._group_layers(t, c, states) < h.peak <= group * sf._SCRATCH // 4 + 4096
    assert int(got.sum()) == (1 if states > 2 else 0)


def test_start_9_behind_a_long_prompt(monkeypatch):
    """541 MiB free: the check still runs, and leaves the card above its hard line; in groups of 64 MiB it would not have run any more."""
    held = lambda n=1: sf._group_layers(_Card(LAYERS, 97, TEMPORAL), _Card(LAYERS, 97, CONV), n) * n * (TEMPORAL + CONV) * 4 * sf._SCRATCH / 4 / MIB
    assert 40 < held() < 48 and _armed(monkeypatch, 541) and 541 - held() > 490
    assert not _armed(monkeypatch, 400 + held() - 1) and _armed(monkeypatch, 400 + held() + 1)
    assert held(3) < 48                                                            # three states at once: smaller groups, not a bigger bite
    monkeypatch.setenv(sf._GROUP_ENV, "64")
    assert 183 < held() < 185                                                      # what start 9 showed at every end
    assert not _armed(monkeypatch, 541) and not _armed(monkeypatch, 557) and _armed(monkeypatch, 585)


def test_the_check_is_a_post_in_the_cards_books_once(monkeypatch):
    """Several requests that end together take it once (one thread, one stream)."""
    from flliper.srt import formhp_chunk_fit as cf

    monkeypatch.setitem(sf._OPS, "slab", 0)
    monkeypatch.setattr(cf, "_swap_installed", lambda: False)
    assert cf.side_transient_bytes() == (0, 0) and cf._ahead_text(0) == "0"         # nothing known before the first check
    assert _armed(monkeypatch, 5000) and _armed(monkeypatch, 5000)
    post = cf.state_check_bytes()
    assert 40 * MIB < post < 48 * MIB and cf.side_transient_bytes() == (post, 0)
    assert not _armed(monkeypatch, 100) and cf.state_check_bytes() == post           # refused now: it comes back when the card has room
    assert cf._ahead_text(63 * MIB + post) == f"63 + state check {post // MIB}"
    monkeypatch.setattr(sf, "on", lambda: False)
    assert cf.state_check_bytes() == 0


def test_small_groups_count_the_same(monkeypatch):
    t, c = torch.randn(36, 3, 4_096), torch.randn(36, 3, 80)
    t[35, 1, 0], c[0, 1, 3], t[4, 0, 7] = float("nan"), float("-inf"), float("inf")
    idx = torch.tensor([1, 0])
    monkeypatch.setenv(sf._GROUP_ENV, "0")                                         # layer by layer
    want = sf._counts(t, c, idx)
    for mib in ("0.1", "0.4", "16"):
        monkeypatch.setenv(sf._GROUP_ENV, mib)
        assert torch.equal(sf._counts(t, c, idx), want)
    assert want[35, 0] == 1 and want[0, 0] == 1 and want[4, 1] == 1 and int(want.sum()) == 3
