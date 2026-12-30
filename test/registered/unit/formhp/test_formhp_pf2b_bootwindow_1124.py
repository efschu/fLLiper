# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100stage-1124 (153): nothing of the boot capture may live in the general allocator inside the memory saver's region.

Z1C62: the first boots whose V100 stage capture succeeded died one second later -- "CUDA error: an illegal memory access
was encountered" at the next checked call, Xid 13 on every SM of that V100. The capture's throw-away hand window was a plain ``torch.zeros`` on
the card (general allocator, tagged by the region); ``hold()`` freed it into the general cache, ``pause()`` unmapped the tag, and the next
allocation that fitted the block got an address without pages."""
from __future__ import annotations

import contextlib
import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402


class _Ops:
    def __init__(self):
        self.depth, self.entered = 0, 0

    @contextlib.contextmanager
    def stream_ctx(self):
        self.depth += 1
        self.entered += 1
        try:
            yield
        finally:
            self.depth -= 1


def test_153_the_throwaway_window_is_allocated_inside_the_stages_own_pool(monkeypatch):
    ops = _Ops()
    seen = []
    orig = torch.zeros

    def zeros(*a, **k):
        seen.append(ops.depth)
        return orig(*a, **k)

    monkeypatch.setattr(C1.torch, "zeros", zeros)
    w = C1.boot_throwaway_window(ops, torch.device("cpu"))(4096)
    assert w.size == 4096 and w.t.numel() == 4096 and w.t.dtype == torch.uint8
    assert seen == [1] and ops.depth == 0 and ops.entered == 1, "the allocation ran inside ops.stream_ctx() (the stage stream + its eager pool)"
    w2 = C1.boot_throwaway_window(object(), torch.device("cpu"))(64)       # a stand-in without the context: plain
    assert w2.size == 64 and w2.t.numel() == 64
    src = inspect.getsource(C1.boot_capture)
    assert "boot_throwaway_window(o, dv)" in src and "torch.zeros(int(n), dtype=torch.uint8, device=dv)" not in src
    assert src.index("boot_tag_outside(ad, o, logf)") < src.index("pool.pause()"), "the tagged bytes outside the pools are read before the first pause"


def test_153_tagged_bytes_outside_the_pools_are_named():
    class Ad:
        def __init__(self, mib):
            self.mib = mib

        def tag_bytes(self, tag):
            assert tag == C1.BOOT_TAG
            return self.mib << 20

    class O2:
        def pool_bytes(self):
            return (1156 << 20, 142 << 20)

    logs = []
    assert C1.boot_tag_outside(Ad(1382), O2(), logs.append) == 84 << 20          # the boot's figures: 84 MiB of the tag outside the two pools
    assert len(logs) == 1 and "TAG-OUTSIDE 84 MiB of the boot tag (1382 MiB) lie outside the stage's pools (1298 MiB)" in logs[0]
    logs = []
    assert C1.boot_tag_outside(Ad(1298), O2(), logs.append) == 0 and not logs     # the tag is the pools
    assert C1.boot_tag_outside(Ad(1299), O2(), logs.append) == 1 << 20 and not logs, "within one granule: counted, not named"

    class Bad:
        def tag_bytes(self, tag):
            raise RuntimeError("no adapter")

    assert C1.boot_tag_outside(Bad(), O2(), logs.append) == 0 and not logs        # an instrument: never raises
    assert C1.boot_tag_outside(Ad(1382), object(), logs.append) == 0 and not logs  # ops without pools (a test's stand-in)


def test_155_the_hand_windows_size_of_a_rank_is_read_from_the_tuple():
    """Z1C64: "ARM step stage compute: AttributeError: 'tuple' object has no attribute 'get'" on both V100 -- the boot windows' sizes
    are a tuple indexed by the rank."""
    import inspect
    from types import SimpleNamespace

    bw = SimpleNamespace(specs={"hand": SimpleNamespace(sizes=(0, 4096, 8192, 1 << 20, 2 << 20))})
    assert C1.hand_window_bytes(bw, 3) == 1 << 20 and C1.hand_window_bytes(bw, 4) == 2 << 20 and C1.hand_window_bytes(bw, 0) == 0
    assert C1.hand_window_bytes(bw, 7) == 0 and C1.hand_window_bytes(bw, -1) == 0, "a rank outside the tuple: 0, never an IndexError"
    assert C1.hand_window_bytes(SimpleNamespace(specs={"hand": SimpleNamespace(sizes={3: 77})}), 3) == 77      # a mapping stand-in
    assert C1.hand_window_bytes(SimpleNamespace(specs=None), 3) == 0 and C1.hand_window_bytes(SimpleNamespace(), 3) == 0
    assert C1.hand_window_bytes(SimpleNamespace(specs={"kv": SimpleNamespace(sizes=(1, 2))}), 1) == 0            # no hand region
    assert ".sizes.get(" not in inspect.getsource(C1.build_stage)


def test_157_the_v100_stage_plans_its_regions_like_the_host_and_names_only_real_capture_layers(monkeypatch):
    """Z1C65: "aux on and capture layer(s) [36, 37, 38] here, but no aux route ('aux', 3, 0, 3)" -- the capture layers are
    [5, 15, 25, 35, 45]; the build planned no aux ring and named no ids, and it built its owner set itself instead of taking the ARM's."""
    import inspect
    from types import SimpleNamespace

    from flliper.srt import formhp_pf2b_boot as BT

    ids = [45, 5, 25, 15, 35]
    svc = SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(_dflash_completed_layer_ids=ids))))
    assert C1.member_aux_ids(svc) == [5, 15, 25, 35, 45]
    monkeypatch.setitem(BT._HOST, "aux_ids", [5, 15])
    assert C1.member_aux_ids(SimpleNamespace(model_runner=None)) == [5, 15], "no model runner on the service: what register_model noted"
    assert C1.member_aux_ids(SimpleNamespace(model_runner=SimpleNamespace(model=SimpleNamespace(model=object())))) == [5, 15]
    monkeypatch.setitem(BT._HOST, "aux_ids", None)
    assert C1.member_aux_ids(SimpleNamespace(model_runner=None)) is None, "not known: the old named refusal stays"
    monkeypatch.setitem(BT._HOST, "aux_ids", [])
    assert C1.member_aux_ids(SimpleNamespace(model_runner=None)) == [], "known and empty: no capture layer anywhere"
    src = inspect.getsource(C1.build_stage)
    assert "aux_layers=aux_plan, owners=owners" in src and 'owners = tuple(sorted(int(o) for o in order.owners))' in src
    assert 'offer["dflash_layers"] = list(aux_ids)' in src


def test_159_the_s4_hand_window_is_asked_at_the_inboxs_bytes_not_their_round_up():
    """Z1C66: "episode needs 86609984 B of window, this card's hand window holds 86609936 B -- refused by name" on both V100 -- the
    64-byte round-up belongs to the layout whose bulk lane lies behind the inbox; with the lane in the card's own bulk part (S4) nothing does."""
    import inspect

    src = inspect.getsource(C1.V100Stage.open_windows)
    s4, other = src.split("if sp.bulk_window is not None:")[1].split("else:")[:2]
    assert "need = int(self.inbox_off + in_bytes)" in s4 and "_al(self.inbox_off + in_bytes, 64)" not in s4
    assert "_al(self.inbox_off + in_bytes, 64) + (self.lane_index + 1) * lane_bytes" in other, "the lane-behind-the-inbox layout keeps its padding"


def test_160_the_pool_goes_back_whatever_the_give_back_steps_do_and_no_tail_shape_in_the_layer_bound_form(monkeypatch):
    """Z1C68: "graph capture for width 384 nreq 1 at run time is FORBIDDEN" (the episode's tail, which the layer-bound form pads to the
    width), and behind that refusal the stage pool stayed on the card ("live_frei=2979" -> "1593", every later V100 episode refused at the
    booking)."""
    import inspect
    from types import SimpleNamespace

    logs = []
    monkeypatch.setattr(C1, "log", logs.append)

    class Pool:
        def __init__(self):
            self.state, self.bytes, self.pauses = "resumed", 1382 << 20, 0

        def pause(self):
            self.pauses += 1
            self.state = "paused"

    class Routed:
        def __init__(self):
            self.bound = "x"

        def bind(self, fn):
            self.bound = fn

    def boot(stage):
        bs = C1.BootStage.__new__(C1.BootStage)
        bs.stage, bs.pool, bs.routed = stage, Pool(), Routed()
        bs._free_episode_buffers = lambda: (_ for _ in ()).throw(AttributeError("no episode buffers yet")) if stage.fail_free else None
        return bs

    ok_stage = SimpleNamespace(hold=lambda: True, fail_free=False)
    b1 = boot(ok_stage)
    assert b1.give_back() is True and b1.pool.pauses == 1 and b1.routed.bound is None and "GIVE-BACK pool resumed -> paused (1382 MiB" in logs[-1]
    b2 = boot(SimpleNamespace(hold=lambda: True, fail_free=True))            # a step behind the hold raises: the pause runs, the step is named
    assert b2.give_back() is True and b2.pool.pauses == 1 and any("GIVE-BACK step failed (AttributeError: no episode buffers yet)" in x for x in logs)

    def boom():
        raise RuntimeError("stream sync failed")

    b3 = boot(SimpleNamespace(hold=boom, fail_free=False))                   # the hold itself raises
    assert b3.give_back() is False and b3.pool.pauses == 1 and "hold=NOT PROVEN" in logs[-1]
    b4 = boot(SimpleNamespace(hold=lambda: False, fail_free=False))          # a drain that is not proven: paused as before, nothing freed
    assert b4.give_back() is False and b4.pool.pauses == 1
    # the tail shape
    src = inspect.getsource(C1.spec_dict_of_segment)
    assert "if tail and lb_blocks_padded():" in src and src.index("if tail and lb_blocks_padded():") < src.index("shapes += [[tail, n]")
    from flliper.srt import formhp_pf2b_lbpool as LBP

    monkeypatch.setattr(LBP, "on", lambda: True)
    assert C1.lb_blocks_padded() is True
    monkeypatch.setattr(LBP, "on", lambda: False)
    assert C1.lb_blocks_padded() is False
    assert "teardown step(s) of the refused build failed" in inspect.getsource(C1.build_stage)


def test_162_the_layer_bound_v100_stage_takes_its_dense_weights_from_the_arm_on(monkeypatch):
    """Z1C69: both V100 stages ARMED, "PF2B-V100W card=v100a episode=1 ... chunks=28", then the host stood for minutes -- it waits for
    its weight jobs before READY, the card landed them only in its first pass. The ARM starts the landing on a thread; the first pass joins it."""
    import inspect
    import threading
    from types import SimpleNamespace

    gate = threading.Event()
    calls = []

    def land_bulk():
        calls.append(threading.current_thread().name)
        gate.wait(5.0)

    st = SimpleNamespace(bulk_bytes=1024, land_bulk=land_bulk)
    r = C1.OneCatRunner(SimpleNamespace(), st)
    assert r.start_bulk_landing() is True and r.start_bulk_landing() is False, "one landing per episode"
    for _ in range(200):
        if calls:
            break
        threading.Event().wait(0.005)
    assert calls == ["pf2b-v100-bulk"] and r._bulk_landed is False
    r.join_bulk(0.01)
    assert r._bulk_thread is not None, "a bounded join (the teardown's) leaves a landing that still waits"

    class Stop(Exception):
        pass

    def stop(*a, **k):
        raise Stop()

    monkeypatch.setattr(C1, "manifest_from_pb", stop)
    gate.set()
    try:
        r._run(object())
    except Stop:
        pass
    assert r._bulk_landed is True and r._bulk_thread is None and calls == ["pf2b-v100-bulk"], "the pass joined the landing and did not land twice"
    # no weights to land / a landing that failed
    assert C1.OneCatRunner(SimpleNamespace(), SimpleNamespace(bulk_bytes=0, land_bulk=land_bulk)).start_bulk_landing() is False

    def bad():
        raise C1.StageRefused("bulk: 3 tile(s) never matched")

    r2 = C1.OneCatRunner(SimpleNamespace(), SimpleNamespace(bulk_bytes=8, land_bulk=bad))
    assert r2.start_bulk_landing() is True
    try:
        r2._run(object())
        raise AssertionError("the landing's refusal must reach the first pass")
    except C1.StageRefused as exc:
        assert "never matched" in str(exc)
    src = inspect.getsource(C1.build_stage)
    assert "if b.runner.start_bulk_landing():" in src and "r.join_bulk(5.0)" in src
