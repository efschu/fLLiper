"""formhp-cacheback3-1111 MAMBA-COW-WATCH: a lagged, sync-free witness of the indices a mamba state copy reads (hf6g gpucore.1021: the conv gather
t[:, src] asserted on ONE index over 170 slots). CPU tensors are checked at once; the CUDA path (pinned ring + event, no wait) is exercised with fakes."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.mem_cache import mamba_cow_watch as W  # noqa: E402
from flliper.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402


class _Lines:
    def __enter__(self):
        self.msgs = []
        outer = self

        class H(logging.Handler):
            def emit(self, r):
                outer.msgs.append(r.getMessage())

        self.h = H(level=logging.INFO)
        self.lg = logging.getLogger("flliper.srt.mem_cache.mamba_cow_watch")
        self.prev = self.lg.level
        self.lg.setLevel(logging.INFO)
        self.lg.addHandler(self.h)
        return self.msgs

    def __exit__(self, *a):
        self.lg.removeHandler(self.h)
        self.lg.setLevel(self.prev)


def test_an_index_outside_the_pool_is_named_with_rid_node_value_pool_and_path():
    with _Lines() as m:
        W.capture("cow", 170, [torch.tensor([5, 171]), torch.tensor([7, 8])], meta=[("rid1", 17, "setter<a"), ("rid2", 19, "setter<b")] * 2,
                  which=["src", "src", "dst", "dst"], via="collect<x")
    bad = [x for x in m if "MAMBA-COW-WATCH BAD" in x]
    assert len(bad) == 1
    assert "which=src" in bad[0] and "rid=rid2" in bad[0] and "node=19" in bad[0] and "value=171" in bad[0] and "pool_rows=170" in bad[0] and "set_via=setter<b" in bad[0]


def test_negative_and_boundary_values_are_bad_and_inside_values_are_silent():
    with _Lines() as m:
        W.capture("copy_from", 170, [torch.tensor([0, 169, 10])], which=["src"] * 3)
        assert not [x for x in m if "BAD" in x]
        W.capture("copy_from", 170, [torch.tensor([-1, 170])], which=["src"] * 2)
    assert len([x for x in m if "BAD" in x]) == 2


def test_the_collect_hands_the_cow_indices_to_the_witness(monkeypatch):
    """The scheduler's COW collect reports src AND dst per request with rid / node id / setting path."""
    seen = {}
    monkeypatch.setattr(W, "capture", lambda kind, pool, ts, meta=None, which=None, via="-": seen.update(kind=kind, pool=pool, n=len(ts), meta=meta, which=which) or True)
    req = SimpleNamespace(rid="abcdef0123456789xx", mamba_cow_src_index=torch.tensor([171]), mamba_pool_idx=torch.tensor(3), last_node=SimpleNamespace(id=42),
                          _mcw_via="finalize_match_result<match", mamba_needs_clear=True, mamba_pingpong_clear_indices=None)
    batch = SimpleNamespace(req_to_token_pool=SimpleNamespace(mamba_pool=SimpleNamespace(size=169)))
    ScheduleBatch._collect_deferred_mamba_cow_and_clear(batch, [req])
    assert seen["kind"] == "cow" and seen["pool"] == 170 and seen["n"] == 2
    assert seen["meta"][0][:2] == ("abcdef0123456789", 42) and seen["which"] == ["src", "dst"]


def test_switch_off_and_mutant_name_nothing(monkeypatch):
    monkeypatch.setenv("FLLIPER_MAMBA_COW_WATCH", "0")
    with _Lines() as m:
        assert W.capture("cow", 170, [torch.tensor([999])]) is False
    assert not m


def test_mutant_without_the_range_check_names_nothing(monkeypatch):
    """MUTANT: with the range check neutralised the bad index passes silently (the first test is red)."""
    monkeypatch.setattr(W, "_check", lambda entry: 0)
    with _Lines() as m:
        W.capture("cow", 170, [torch.tensor([171])], which=["src"])
    assert not [x for x in m if "BAD" in x]


def test_a_capture_whose_event_is_not_done_is_not_read_and_is_read_when_done():
    """The lagged path never waits: an entry is read only when ``event.query()`` is True."""
    class Ev:
        done = False

        def query(self):
            return self.done

    ev = Ev()
    slot = {"dev": "x", "buf": torch.tensor([171, 4]), "ev": ev, "free": False}
    with W._LOCK:
        W._PENDING.append({"slot": slot, "buf": slot["buf"], "n": 2, "pool": 170, "meta": [("r", 1, "s")] * 2, "which": ["src", "src"], "kind": "cow", "via": "v"})
    with _Lines() as m:
        assert W.poll() == 0 and not m, "not done: not read, nothing waited"
        assert slot["free"] is False
        ev.done = True
        assert W.poll() == 1
    assert slot["free"] is True and any("value=171" in x for x in m)
