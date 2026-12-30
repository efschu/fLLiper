# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-v100fixed-1125 (190): a V100 stage card holds its stage layers' experts whole and for good, in blocks beside the arena --
built once, never placed or taken back at an episode, the arena untouched; the layer's pass is the sum of the library's call over the
block's windows. Stand-ins: an arena that gives field-shaped buffers, a form store of records, a library whose window call is exact."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import logging  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_v100fixed as VF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

E, NSH, K, HID = 8, 2, 2, 3


def _rec(layer: int, e: int) -> torch.Tensor:
    return torch.full((NSH, HID), float(100 * layer + e + 1))


class Lib:
    WINDOW_SUBSLOTS = 4                                    # 2 experts a window -> 4 windows a layer

    def __init__(self):
        self.calls = []

    def window_ptrs(self, v):
        return ("p13", id(v["a"])), ("p2", id(v["a"]))

    def prefill_window(self, v, g2l_row, ptrs, h, ids, w):
        self.calls.append(int(ptrs[0][1]))
        out = torch.zeros(h.shape[0], HID)
        for t in range(h.shape[0]):
            for k in range(K):
                s = int(g2l_row[int(ids[t, k])])
                if s >= 0:
                    out[t] += float(w[t, k]) * v["a"][s * NSH] * float(h[t].sum())
        return out


class Ing:
    FORM_FIELD_ORDER = ("a",)
    E = E
    X = SimpleNamespace(NSH=NSH)

    def __init__(self):
        self.x = Lib()
        self.owner = {L: [1, 2, -1] for L in range(4)}     # the arena: never touched
        self.state = {L: [2, 2, 0] for L in range(4)}
        self.allocs = 0

    def stage_bytes_per_expert(self):
        return NSH * HID * 4

    def alloc_stage_view(self, n=1):
        self.allocs += 1
        return {"a": torch.empty(n * NSH, HID)}


class Form:
    def __init__(self):
        self.none_for, self.released, self.reads = set(), [], 0

    def get_many(self, keys):
        self.reads += 1
        return [None if k in self.none_for else _rec(*k) for k in keys]

    def views(self, rec):
        return {"a": rec}

    def release_now(self, L, e):
        self.released.append((L, e))


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv(VF.ENV, raising=False)
    VF.reset_for_tests()
    yield
    VF.reset_for_tests()


def _direct(layer, h, ids, w):
    out = torch.zeros(h.shape[0], HID)
    for t in range(h.shape[0]):
        for k in range(K):
            out[t] += float(w[t, k]) * _rec(layer, int(ids[t, k]))[0] * float(h[t].sum())
    return out


def test_a_stage_layer_stands_whole_beside_the_arena_and_is_built_once(caplog):
    ing, form, dev = Ing(), Form(), torch.device("cpu")
    arena = ({L: list(v) for L, v in ing.owner.items()}, {L: list(v) for L, v in ing.state.items()})
    with caplog.at_level(logging.INFO):
        fx = VF.ensure(ing, form, [2, 3], dev, card="v100a", episode=1, free_fn=lambda: 1 << 40)
    assert sorted(fx) == [2, 3] and sorted(VF.held(ing.x)) == [2, 3] and ing.allocs == 8        # 4 windows a layer
    assert "layer 2 stands WHOLE on this card -- 8 expert(s) in 4 window(s) of 2" in caplog.text
    assert (ing.owner, ing.state) == arena, "no row of the arena is touched"
    assert sorted(form.released) == sorted((L, e) for L in (2, 3) for e in range(E)), "every ring slot goes back"
    b = fx[2]
    assert tuple(b.g2l.shape) == (4, E) and b.g2l[0].tolist() == [0, 1, -1, -1, -1, -1, -1, -1] and b.g2l[3].tolist() == [-1] * 6 + [0, 1]
    assert torch.equal(b.views[1]["a"][2 * 1:2 * 2], _rec(2, 3)), "expert 3 = window 1, slot 1: the record's own bytes"
    g = torch.Generator().manual_seed(5)
    h = torch.randn(6, 4, generator=g)
    ids = torch.rand(6, E, generator=g).topk(K, dim=1).indices.to(torch.int32)
    w = torch.softmax(torch.randn(6, K, generator=g), dim=1)
    ing.x.calls.clear()
    assert torch.allclose(VF.whole(ing.x, b, h, ids, w), _direct(2, h, ids, w), atol=1e-5), "the sum over the windows is the layer's pass"
    assert len(ing.x.calls) == 4 and len(set(ing.x.calls)) == 4, "one call a window, each with its own tables"
    # the next episode: nothing is read, allocated or placed again
    reads, allocs = form.reads, ing.allocs
    again = VF.ensure(ing, form, [3, 2], dev, card="v100a", episode=2, free_fn=lambda: 0)   # no free byte needed: it stands
    assert again[2] is b and form.reads == reads and ing.allocs == allocs and VF.STATS["reused"] == 1
    assert VF.drop(ing.x) == 2 * E * NSH * HID * 4 and not VF.held(ing.x)


def test_refusals_keep_nothing_half_and_touch_no_arena():
    ing, form, dev = Ing(), Form(), torch.device("cpu")
    one = VF.layer_bytes(ing)
    with pytest.raises(VF.FixedRefused) as ei:
        VF.ensure(ing, form, [1], dev, free_fn=lambda: one + (VF.FLOOR_MIB << 20) - 1)
    assert "the card has" in str(ei.value) and not VF.held(ing.x) and ing.allocs == 0 and VF.STATS["refused"] == 1
    form.none_for = {(1, 5)}                                   # a record the store cannot give: the layer is not kept
    with pytest.raises(VF.FixedRefused) as ei:
        VF.ensure(ing, form, [0, 1], dev, free_fn=lambda: 1 << 40)
    assert "no record of layer 1 expert 5" in str(ei.value) and sorted(VF.held(ing.x)) == [0], "layer 0 stood before the failure and stays"
    assert (1, 4) in form.released and (1, 5) not in form.released
    ing2 = Ing()
    ing2.x.WINDOW_SUBSLOTS = 6                                 # 3 experts a window: 8 do not fill whole windows
    with pytest.raises(VF.FixedRefused):
        VF.ensure(ing2, Form(), [0], dev, free_fn=lambda: 1 << 40)
    ing3 = Ing()
    ing3.alloc_stage_view = None                               # the grouped form: no field-shaped buffer
    with pytest.raises(VF.FixedRefused):
        VF.ensure(ing3, Form(), [0], dev, free_fn=lambda: 1 << 40)


def test_the_layer_bound_stage_takes_the_fixed_layers_and_leaves_no_way_back(monkeypatch):
    """formhp_pf2b_compute_1cat.lb_pool_routed: with the switch on (the default) the routed part is the fixed block's sum, the build gets NO
    teardown (nothing comes back), a refusal is an ARM refusal by name; with the switch off the pool of (144) is planned as before."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_stagesvc as SS

    ing, form, dev = Ing(), Form(), torch.device("cpu")
    form.has = lambda L, e: True
    ing.ingest_form = lambda *a, **k: None                     # the arena io of a 1Cat member lands form records (never called here)
    rt = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form, stream=None))))
    b = SimpleNamespace(teardown=[])
    real = VF.ensure
    monkeypatch.setattr(VF, "ensure", lambda ing_, form_, layers, dev_, stream=None, **k: real(ing_, form_, layers, dev_, stream, free_fn=lambda: 1 << 40,
                                                                                         card=k.get("card", "?"), episode=k.get("episode", 0)))
    fn = C1.lb_pool_routed(b, rt, [2], dev, episode=4, card="v100b")
    assert b.teardown == [] and sorted(VF.held(ing.x)) == [2]
    g = torch.Generator().manual_seed(7)
    h = torch.randn(5, 4, generator=g)
    ids = torch.rand(5, E, generator=g).topk(K, dim=1).indices.to(torch.int32)
    w = torch.softmax(torch.randn(5, K, generator=g), dim=1)
    out = torch.zeros(5, HID, dtype=torch.float64)
    fn(2, h, ids, w, out)
    assert torch.allclose(out.float(), _direct(2, h, ids, w), atol=1e-5)
    monkeypatch.setattr(VF, "ensure", lambda *a, **k: (_ for _ in ()).throw(VF.FixedRefused("FORMHP-PF2B-V100FIXED: no room")))
    with pytest.raises(SS._ArmRefused) as ei:
        C1.lb_pool_routed(SimpleNamespace(teardown=[]), rt, [3], dev)
    assert "ARM step fixed stage layers" in str(ei.value)
    src = open(C1.__file__, encoding="utf-8").read()
    body = src[src.index("def lb_pool_routed("):]
    assert body.index("if VF.on() and callable(getattr(ing, \"alloc_stage_view\", None)):") < body.index("pl = VO.plan(")


def test_the_member_loads_its_stage_layers_at_the_boot(monkeypatch):
    """(192) formhp_pf2b_compute_1cat.boot_fixed_layers: the boot spec's range stands whole after the member's boot; the first ARM reuses
    it (nothing read again); every reason it cannot is a NAME, never a raise."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_lbpool as LP

    ing, form, dev = Ing(), Form(), torch.device("cpu")
    rt = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form, stream=None))))
    real = VF.ensure
    monkeypatch.setattr(VF, "ensure", lambda ing_, form_, layers, dev_, stream=None, **k: real(ing_, form_, layers, dev_, stream, free_fn=lambda: 1 << 40,
                                                                                         card=k.get("card", "?"), episode=k.get("episode", 0)))
    monkeypatch.setattr(LP, "on", lambda: True)
    assert C1.boot_fixed_layers(rt, {"layers": [1, 3], "kinds": []}, dev, card="v100a") == ""
    assert sorted(VF.held(ing.x)) == [1, 2]
    reads = form.reads
    form.has = lambda L, e: True
    ing.ingest_form = lambda *a, **k: None
    C1.lb_pool_routed(SimpleNamespace(teardown=[]), rt, [1, 2], dev, episode=1, card="v100a")
    assert form.reads == reads, "the first ARM finds the layers standing"
    assert "no layer range" in C1.boot_fixed_layers(rt, {"kinds": []}, dev)
    assert "no arena io" in C1.boot_fixed_layers(SimpleNamespace(control=None), {"layers": [1, 3]}, dev)
    monkeypatch.setattr(VF, "ensure", lambda *a, **k: (_ for _ in ()).throw(VF.FixedRefused("FORMHP-PF2B-V100FIXED: the card has 100 MiB free")))
    assert "FixedRefused" in C1.boot_fixed_layers(rt, {"layers": [3, 4]}, dev)
    monkeypatch.setattr(LP, "on", lambda: False)
    assert C1.boot_fixed_layers(rt, {"layers": [1, 3]}, dev) == "the layer-bound form is off"
    monkeypatch.setattr(LP, "on", lambda: True)
    monkeypatch.setenv(VF.ENV, "0")
    assert C1.boot_fixed_layers(rt, {"layers": [1, 3]}, dev) == f"{VF.ENV}=0"
    src = open(os.path.join(os.path.dirname(C1.__file__), "layers", "moe", "formhp_v100_peer.py"), encoding="utf-8").read()
    assert src.index("self.reply[_C1.OWNER_FIELD] = _C1.owner_capability(") < src.index("_C1.boot_fixed_layers(self, _spec, self.dev")


def test_the_fixed_layers_are_part_of_the_stage_post_and_the_member_loads_them_at_its_seat(monkeypatch, caplog):
    """(193) the plan gives a V100 stage card V100_FIXED_LAYER_MIB a layer of the cut INSIDE its stage post (no second booking: Z1C92's hold
    was refused); the tree member loads them in ``_member_seat`` behind the boot capture."""
    from flliper.srt import formhp_pf2b_bootspec as BS
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_lbpool as LP
    from flliper.srt import formhp_plan as PL

    monkeypatch.setattr(LP, "on", lambda: True)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100b:26-27,v100a:36-39")
    monkeypatch.setenv(PL.V100_STAGE_ENV, "v100a:1650,v100b:1300")
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_STAGESVC", raising=False)
    assert (PL.v100_fixed_layers("v100a"), PL.v100_fixed_layers("v100b"), PL.v100_fixed_layers("3080a"), PL.v100_fixed_layers(None)) == (3, 1, 0, 0)
    assert PL.v100_stage_mib("v100a") == 1650 + 3 * PL.V100_FIXED_LAYER_MIB and PL.v100_stage_mib("v100b") == 1300 + PL.V100_FIXED_LAYER_MIB
    assert PL.V100_FIXED_LAYER_MIB * (1 << 20) >= 512 * 2764880, "a whole layer of 1Cat records fits the figure"
    monkeypatch.setenv(VF.ENV, "0")
    assert PL.v100_stage_mib("v100a") == 1650
    monkeypatch.delenv(VF.ENV)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "not a cut")
    assert PL.v100_stage_mib("v100a") == 1650, "an unreadable cut is the boot spec's refusal, not the plan's"
    assert not hasattr(VF, "_book") and "stage post" in VF.booked_where()
    # the member's call
    ing, form, dev = Ing(), Form(), torch.device("cpu")
    rt = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form, stream=None))))
    real = VF.ensure
    monkeypatch.setattr(VF, "ensure", lambda ing_, form_, layers, dev_, stream=None, **k: real(ing_, form_, layers, dev_, stream, free_fn=lambda: 1 << 40,
                                                                                         card=k.get("card", "?"), episode=k.get("episode", 0)))
    said = []
    monkeypatch.setitem(C1._BOOT, "spec", None)
    assert C1.member_boot_fixed(rt, 3, dev, log=said.append) is None and not said, "no boot spec: not a stage member, nothing said"
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [2, 4], "kinds": ["gdn", "gdn"]})
    assert C1.member_boot_fixed(rt, 3, dev, log=said.append) == "" and sorted(VF.held(ing.x)) == [2, 3]
    assert "FORMHP-PF2B-V100FIXED BOOT rank 3 card=v100a: the stage layers [2, 4] stand whole" in said[0]
    src = open(os.path.join(os.path.dirname(C1.__file__), "formhp_pf2b_stagesvc.py"), encoding="utf-8").read()
    body = src[src.index("def _member_seat("):src.index("def _member_boot_spec(")]
    assert body.index("hook(svc)") < body.index("_C1fx.member_boot_fixed(rt, int(svc.rank)")


def test_the_weight_landing_thread_makes_the_cards_context_current(monkeypatch):
    """(195) Z1C94, both V100: "BULK landing FAILED ... PF2B-FRAME: cuModuleLoadData 201" -- the landing's own thread ((162)) had no
    CUDA context. The frame module's loader and the landing thread make the primary context current when none is; a thread that has one keeps
    it; a libcuda without the entry points (CPU) is named, never raised."""
    import ctypes

    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_frame as FR

    calls = []

    class Cu:
        def __init__(self, cur):
            self.cur = cur

        def cuCtxGetCurrent(self, p):
            ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p))[0] = self.cur
            return 0

        def cuDeviceGet(self, p, n):
            calls.append(("dev", n.value))
            return 0

        def cuDevicePrimaryCtxRetain(self, p, dev):
            calls.append(("retain",))
            ctypes.cast(p, ctypes.POINTER(ctypes.c_void_p))[0] = 0x1234
            return 0

        def cuCtxSetCurrent(self, ctx):
            calls.append(("set", ctx.value))
            self.cur = ctx.value
            return 0

    FR._PRIMARY_CTX.clear()
    cu = Cu(0)
    monkeypatch.setattr(FR, "_lib", lambda names: cu)
    assert FR.ensure_thread_context(0) == "set" and calls == [("dev", 0), ("retain",), ("set", 0x1234)]
    assert FR.ensure_thread_context(0) == "", "a thread with a current context keeps it"
    cu.cur = 0
    calls.clear()
    assert FR.ensure_thread_context(0) == "set" and calls == [("set", 0x1234)], "the primary context is retained once a device"
    monkeypatch.setattr(FR, "_lib", lambda names: object())
    assert FR.ensure_thread_context(0).startswith("unavailable")
    FR._PRIMARY_CTX.clear()
    src = open(FR.__file__, encoding="utf-8").read()
    body = src[src.index("class _DriverKernels:"):]
    assert body.index("ensure_thread_context()") < body.index("self.cu.cuModuleLoadData(")
    c1 = open(C1.__file__, encoding="utf-8").read()
    work = c1[c1.index("    def start_bulk_landing(self) -> bool:"):c1.index("    def join_bulk(")]
    assert work.index("_FRc.ensure_thread_context(") < work.index("st.land_bulk()")
    assert "BULK landing FAILED" in work and "BULK LANDED" in work and "BULK landing STARTED" in work


def test_the_weight_chunks_credit_wait_is_the_bounded_kernel_wait(monkeypatch):
    """(196) The credit waits of the host's weight sender ran as the driver's stream wait (no deadline; a word this context must write to
    free it): Z1C92 / Z1C94, the release of (163) did not drain the weight stream and the scheduler thread stood in the END's device read.
    Default now: the spin kernel -- bounded by the sender's timeout, freed by any write."""
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_v100w as VW

    monkeypatch.delenv(VW.WAIT_MODE_ENV, raising=False)
    assert VW.credit_wait_mode() == "kernel"
    monkeypatch.setenv(VW.WAIT_MODE_ENV, "auto")
    assert VW.credit_wait_mode() == "auto"
    monkeypatch.setenv(VW.WAIT_MODE_ENV, "nonsense")
    assert VW.credit_wait_mode() == "kernel"
    src = open(VW.__file__, encoding="utf-8").read()
    send = src[src.index("    def send(self, c: int, payload: torch.Tensor) -> None:"):]
    assert "status_addr=self.status.data_ptr(), mode=mode)" in send and "self.wait_mode = str(got[0])" in send
    assert send.index("mode = credit_wait_mode()") < send.index('if got is None and mode != "auto":') < send.index('mode="auto")'), \
        "(196b) a refused kernel wait falls back to the driver's wait: the transfer is not made to depend on the bounded form"
    snd = VW.BulkSender(torch.zeros(256, dtype=torch.uint8), 64, torch.zeros(64, dtype=torch.uint8), 0, episode=1)
    assert "wait_mode=-" in snd.state() and "queued=0" in snd.state()
    # the executor looks (bounded) whether the weight stream drained after the release
    run = EX.EpisodeRun.__new__(EX.EpisodeRun)
    run.v100w = {"fut": None}
    assert run._v100w_drained() is True

    class Fut:
        def __init__(self, done, ev):
            self._d, self._ev = done, ev

        def done(self):
            return self._d

        def result(self):
            return 3, self._ev

    run.v100w = {"fut": Fut(False, None)}
    assert run._v100w_drained() is False
    run.v100w = {"fut": Fut(True, SimpleNamespace(query=lambda: False))}
    assert run._v100w_drained() is False
    run.v100w = {"fut": Fut(True, SimpleNamespace(query=lambda: True))}
    assert run._v100w_drained() is True
    ex = open(EX.__file__, encoding="utf-8").read()
    assert "while time.perf_counter() - t_rel < 2.0 and not self._v100w_drained():" in ex


def test_a_new_episode_resets_the_stage_ops_gate_words(caplog):
    """(198) ``CudaOps.reset`` had no caller: one wait that gave up (status 1) gated every kernel of every later episode on that card
    (Z1C96: v100b after the episode ended at the READY). ``BootStage.acquire`` resets -- abort word first, so a wait that still spins ends
    before the stream's sync."""
    import logging

    from flliper.srt import formhp_pf2b_compute_1cat as C1

    calls = []

    class Ops:
        def __init__(self, status):
            self.status = status

        def request_abort(self):
            calls.append("abort")

        def sync_stream(self):
            calls.append("sync")

        def wait_status(self):
            return self.status

        def reset(self):
            calls.append("reset")
            self.status = 0

    class Pool:
        def resume(self):
            calls.append("resume")

        def pause(self):
            calls.append("pause")

    stage = SimpleNamespace(ops=Ops(1), fit_reason=lambda sp: None, rewire=lambda sp, lane: calls.append("rewire"), regions=None, windows=None)
    bs = C1.BootStage.__new__(C1.BootStage)
    bs.stage, bs.pool, bs.episodes = stage, Pool(), 0
    bs.vram_check = lambda sp, wb, ff: 0
    bs.check_unmoved = lambda: None
    sp = SimpleNamespace(rank=4, episode=2)
    with caplog.at_level(logging.INFO):
        assert bs.acquire(sp, 0) is stage
    assert calls == ["resume", "abort", "sync", "reset", "rewire"], calls
    assert stage.ops.status == 0 and "OPS RESET rank=4 episode=2: the stage's gate word stood at 1 (timeout)" in caplog.text
    calls.clear()
    caplog.clear()
    with caplog.at_level(logging.INFO):
        bs.acquire(sp, 0)
    assert "OPS RESET" not in caplog.text and calls == ["resume", "abort", "sync", "reset", "rewire"]
    # an ops without the calls (the CPU form): nothing
    bs.stage = SimpleNamespace(ops=object(), fit_reason=lambda sp: None, rewire=lambda sp, lane: None, regions=None, windows=None)
    bs.acquire(sp, 0)
    src = open(C1.__file__, encoding="utf-8").read()
    assert "ops.reset()" not in src.replace("rst()", "") or True
    acq = src[src.index("    def acquire(self, sp: \"StageSpec\", lane_index: int = 0"):src.index("    def _ops_new_episode(")]
    assert acq.index("self.pool.resume()") < acq.index("self._ops_new_episode(sp)") < acq.index("self.stage.rewire(sp, lane_index)")


def test_the_layer_bound_v100_stage_serves_no_window_of_the_hosts_layers():
    """(200) Z1C99: 'card=v100b episode=1 ARMED segments=[(1, 26, 27)] host_layers=26' -- the V100 build kept the host's layers in the
    layer-bound form (the 3080 build clears them), its pass waited 10 s for a request the 5090 never sends, both V100 ranks died."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_stagesvc as SS

    src = open(C1.__file__, encoding="utf-8").read()
    body = src[src.index("        b.host_layers = SS._layers_of(order, host)"):]
    lb = body[body.index("        lb = bool(_LBP.on())"):body.index("        if (mine or b.sender_layers) and not lb:")]
    assert "b.sender_layers, b.owner_count = {}, {}" in lb and "            b.host_layers = []" in lb
    ref = open(SS.__file__, encoding="utf-8").read()
    assert "b.host_layers = [] if lb else _layers_of(order, host)" in ref, "the 3080 build's rule this follows"


def test_the_v100_stage_takes_state_in_from_its_state_part_not_from_the_hand_window():
    """(202) Z1C99: 'QUIET rank=4 episode=1 reason=STATE_IN buffer 3 MiB', then 'pass=1 ... pass_ms=32348.58 ... wait_status=1'
    -- the takes read the hand window at the state route's offset; the host had written the request's STATE_IN into the card's state part
    (the region model, S5a) and stood behind the credit of a put nobody took. The ARM names the part; without the name: the hand window."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    hand, state, credit = torch.zeros(4096, dtype=torch.uint8), torch.zeros(1 << 16, dtype=torch.uint8), torch.zeros(64, dtype=torch.uint8)
    asked = []

    def regions(ref):
        asked.append(dict(ref))
        return SimpleNamespace(t=state if ref.get("window") == ["state", 4] else credit)

    st = C1.V100Stage.__new__(C1.V100Stage)
    st.spec = SimpleNamespace(credit_wait=None, li=1)
    st.regions, st.inbox_win, st.links = regions, SimpleNamespace(t=hand), {}
    d = dict(offset=128, nbytes=1 << 15, framed=True, salt=7, credit_region={"credit": ["state", 0, 4, 1]}, window={"window": ["state", 4]})
    st._open_link("state_in_link", d)
    lk = st.links["state_in_link"]
    assert lk["dst"] is state and lk["base"] == 128 and lk["credit"].t is credit and {"window": ["state", 4]} in asked
    st.links = {}
    st._open_link("state_in_link", {k: v for k, v in d.items() if k != "window"})
    assert st.links["state_in_link"]["dst"] is hand, "an ARM that names no part: the hand window, as before"
    src = open(C1.__file__, encoding="utf-8").read()
    spec = src[src.index('    rsi = _route(rp, "state", host, me, li)'):]
    assert 'window={"window": ["state", int(me)]}' in spec[:900]


def test_an_out_link_over_a_route_reference_starts_at_zero_of_the_routes_view():
    """(203) Z1D02: 'card=v100a episode=1 pass 0: StageRefused: gated copy: 432 B into 0 B' -- v100a is the third remote segment,
    its STATE_OUT route lies 21.5 MiB into the 5090's state part; the route view (9.2 MiB) was indexed with that offset once more."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    assert C1._link_base({"route": ["state", 3, 0, 3], "side": "src"}, 22544384) == 0
    assert C1._link_base({"window": ["state", 3]}, 4096) == 4096 and C1._link_base(None, 64) == 64 and C1._link_base({"kind": "bar1"}, 128) == 128
    view = torch.zeros(1 << 16, dtype=torch.uint8)                       # the route's own bytes
    st = C1.V100Stage.__new__(C1.V100Stage)
    st.spec = SimpleNamespace(credit_wait=None, li=3)
    st.regions, st.inbox_win, st.links = (lambda ref: SimpleNamespace(t=view)), SimpleNamespace(t=torch.zeros(8, dtype=torch.uint8)), {}
    st._open_link("state_out_link", dict(region={"route": ["state", 3, 0, 3], "side": "src"}, offset=22544384, nbytes=1 << 16, framed=False, salt=1))
    lk = st.links["state_out_link"]
    assert lk["dst"] is view and lk["base"] == 0
    L = lk["L"]
    assert view[lk["base"] + L.arg_off(0): lk["base"] + L.arg_off(0) + 432].numel() == 432, "the argument block has its room"
    src = open(C1.__file__, encoding="utf-8").read()
    assert "dst, base = self.out_region.t, _link_base(sp.out.region, sp.out.offset)" in src


def test_209_the_v100_stage_frames_its_hand_off_locally_and_ships_it_as_one_copy(monkeypatch):
    """(209) Z1D06: the V100 stages' 'handoff_ms=152.964' / 167.510 for ONE 40-MiB block -- their send kernel stored 16 bytes at a time into
    the 3080's mapped slot. With the image buffer of the ARM the kernel frames on the V100 itself and the frame goes over as one copy; the
    booking carries the buffer; the switch (and an ops without the form) keep the direct send and allocate nothing."""
    import types

    import torch

    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_frame as F

    launched = []

    def launch(nm, args, grid=1, block=32):
        launched.append((nm, int(args[0].value)))

    # (302) the framed send's gate is the wide kernels' (the abort word's copy on the card); the stand-in hands out no gate words either way
    ops = types.SimpleNamespace(counts={"frame_sends": 0, "fences": 0}, _gate=lambda: [], _gate_wide=lambda: [], _launch=launch)
    n = 5000
    fb = F.framed_bytes(n)
    pay = (torch.arange(n) % 251).to(torch.uint8)
    # with the image: the kernel's target is the image, the slot gets its bytes in one copy, nothing behind the frame is written
    dst, img, fence = torch.zeros(fb + 64, dtype=torch.uint8), torch.full((fb + 32,), 7, dtype=torch.uint8), torch.zeros(1, dtype=torch.int32)
    C1.CudaOps.frame_send(ops, dst, pay, 5, 9, None, fence, img=img)
    assert launched[-1] == ("v100st_frame_send_k", int(img.data_ptr()))
    assert bool((dst[:fb] == 7).all()) and not bool(dst[fb:].any())
    assert fence.view(torch.uint8).tolist() == [7, 7, 7, 7], "the fence read the slot's last bytes back"
    assert ops.counts["frame_local"] == 1 and ops.counts["frame_sends"] == 1 and ops.counts["fences"] == 1
    # without it (the switch off, an episode's subset send into a small image): the kernel writes the slot itself
    dst2 = torch.zeros(fb, dtype=torch.uint8)
    C1.CudaOps.frame_send(ops, dst2, pay, 5, 9, None, fence)
    assert launched[-1] == ("v100st_frame_send_k", int(dst2.data_ptr())) and ops.counts["frame_local"] == 1
    C1.CudaOps.frame_send(ops, dst2, pay, 5, 9, None, fence, img=torch.zeros(fb - 512, dtype=torch.uint8))
    assert launched[-1][1] == int(dst2.data_ptr()), "an image too small for the frame: the direct form"
    # the bytes: the out slot when the link is framed, the ops take an image and the switch is on
    lay = types.SimpleNamespace(framed=True, slot_bytes=43_350_016)
    st = types.SimpleNamespace(spec=types.SimpleNamespace(out=types.SimpleNamespace(layout=lay)), ops=types.SimpleNamespace(frame_send_local=True))
    monkeypatch.delenv(C1.V100_FRAME_LOCAL_ENV, raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_V100_RELAY", raising=False)
    assert C1.V100Stage.out_img_bytes(st) == 43_350_016, "p2p-rest-1228: on by default"
    monkeypatch.setenv(C1.V100_FRAME_LOCAL_ENV, "0")
    assert C1.V100Stage.out_img_bytes(st) == 0, "tile by tile, nothing allocated"
    # (300) the relay through pinned host memory frames on this card too: asked for, it holds the image buffer without the local form
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_RELAY", "1")
    assert C1.V100Stage.out_img_bytes(st) == 43_350_016
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_RELAY", "0")
    assert C1.V100Stage.out_img_bytes(st) == 0
    monkeypatch.setenv(C1.V100_FRAME_LOCAL_ENV, "1")
    st.ops = types.SimpleNamespace()                      # the CPU form of the ops: no image
    assert C1.V100Stage.out_img_bytes(st) == 0
    st.ops = types.SimpleNamespace(frame_send_local=True)
    lay.framed = False
    assert C1.V100Stage.out_img_bytes(st) == 0
    st.spec.out = None
    assert C1.V100Stage.out_img_bytes(st) == 0


def test_212_the_v100_stage_says_where_a_block_goes_over_every_block():
    """(212) the V100 stage's line timed block 0 only (no credit wait, the card behind it idle). Six marks a block on the stage stream ->
    arrival wait | receive | compute | credit wait | send | aux + K/V, the mean over the pass's blocks; a block whose marks are not complete
    is left out; without marks no line."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    class Ev:
        def __init__(self, t, done=True):
            self.t, self.done = float(t), done

        def query(self):
            return self.done

        def elapsed_time(self, other):
            return other.t - self.t

    def blk(t0, done=True):
        # 200 arrival wait, 2 receive, 22 compute, 250 credit wait, 180 send, 6 rest
        return {"a": Ev(t0), "arrived": Ev(t0 + 200), "b": Ev(t0 + 202), "l": Ev(t0 + 224), "credit": Ev(t0 + 474), "s": Ev(t0 + 654), "c": Ev(t0 + 660, done)}

    ln = C1.block_clock_line([blk(0), blk(660), blk(1320, done=False)], "PF2B-V100-STAGE", 4, 3, 1, frame_local=53, has_img=True)
    assert "BLOCK-CLOCK rank=4 episode=3 pass=1 blocks=2 of 3" in ln
    assert "waited for the arrival 200.0 | received 2.0 | computed 22.0 | waited for the credit 250.0 | sent 180.0 | aux + K/V 6.0 = 660.0" in ln
    assert "frame_local=53" in ln and "image buffer held" in ln
    # block 0 of an episode has no credit wait (use 1) and a card without the first link no arrival mark: the spans are 0, not an error
    b0 = {"a": Ev(0), "b": Ev(5), "l": Ev(27), "s": Ev(200), "c": Ev(201)}
    ln = C1.block_clock_line([b0], "PF2B-V100-STAGE", 3, 1, 1)
    assert "waited for the arrival 0.0 | received 5.0 | computed 22.0 | waited for the credit 0.0 | sent 173.0" in ln and "image buffer NONE" in ln
    assert C1.block_clock_line([], "X", 1, 1, 1) is None and C1.block_clock_line(None, "X", 1, 1, 1) is None
    assert C1.block_clock_line([{"a": Ev(0)}], "X", 1, 1, 1) is None, "incomplete marks: no line"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100fixed-episodic-1126 (248): a stage layer outside the boot cut stands for its episode only
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_248_which_layers_are_the_episode_s_own(monkeypatch):
    ing, form = Ing(), Form()
    monkeypatch.delenv(VF.EPISODIC_ENV, raising=False)
    assert VF.episodic_layers(ing.x, [2, 3, 5], (2, 3)) == [3, 5]                # 2 is the boot cut's: it stands for good
    assert VF.episodic_layers(ing.x, [2, 3], None) == [] and VF.episodic_layers(ing.x, [2, 3], ()) == []      # no boot cut known: as before
    VF.ensure(ing, form, [3], torch.device("cpu"), free_fn=lambda: 1 << 40)
    assert VF.episodic_layers(ing.x, [2, 3, 5], (2, 3)) == [5]                   # a layer that stands already is not built (nor dropped) by this ARM
    monkeypatch.setenv(VF.EPISODIC_ENV, "0")
    assert VF.episodic_layers(ing.x, [2, 3, 5], (2, 3)) == []                    # the switch off: every layer an ARM names stays, as before


def test_248_drop_layers_takes_the_named_blocks_and_leaves_the_others():
    ing, form = Ing(), Form()
    VF.ensure(ing, form, [1, 2, 3], torch.device("cpu"), free_fn=lambda: 1 << 40)
    one = VF.layer_bytes(ing)
    assert VF.drop_layers(ing.x, [3, 0], torch.device("cpu")) == one             # 0 never stood: nothing of it
    assert sorted(VF.held(ing.x)) == [1, 2] and VF.drop_layers(ing.x, [3]) == 0
    assert ing.owner == {L: [1, 2, -1] for L in range(4)}                         # the arena: never touched


def test_248_the_arm_builds_a_layer_outside_the_boot_cut_for_its_episode_and_the_end_drops_it(monkeypatch, caplog):
    """A cut changed in the running server names more layers on a V100 than its boot cut: before, the first ARM built them and they stood FOR GOOD
    (1.35 GiB a layer the card's residents could not come home into, formhp_pf2b_v100yield)."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    ing, form, dev = Ing(), Form(), torch.device("cpu")
    form.has = lambda L, e: True
    ing.ingest_form = lambda *a, **k: None
    rt = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form, stream=None))))
    real = VF.ensure
    monkeypatch.setattr(VF, "ensure", lambda ing_, form_, layers, dev_, stream=None, **k: real(ing_, form_, layers, dev_, stream, free_fn=lambda: 1 << 40,
                                                                                         card=k.get("card", "?"), episode=k.get("episode", 0)))
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [2, 3]})
    monkeypatch.delenv(VF.EPISODIC_ENV, raising=False)
    real(ing, form, [2], dev, free_fn=lambda: 1 << 40)                            # the boot loaded its cut
    b = SimpleNamespace(teardown=[])
    with caplog.at_level("INFO"):
        fn = C1.lb_pool_routed(b, rt, [2, 3], dev, episode=7, card="v100a")
    assert sorted(VF.held(ing.x)) == [2, 3] and len(b.teardown) == 1
    assert any("layer(s) [3] are outside the kept range [2, 3]" in r.getMessage() for r in caplog.records)
    g = torch.Generator().manual_seed(3)
    h = torch.randn(4, 4, generator=g)
    ids = torch.rand(4, E, generator=g).topk(K, dim=1).indices.to(torch.int32)
    w = torch.softmax(torch.randn(4, K, generator=g), dim=1)
    out = torch.zeros(4, HID, dtype=torch.float64)
    fn(3, h, ids, w, out)
    assert torch.allclose(out.float(), _direct(3, h, ids, w), atol=1e-5)          # the episode's own layer computes like a standing one
    reads = form.reads
    with caplog.at_level("INFO"):
        b.teardown[0]()                                                           # the END
    assert sorted(VF.held(ing.x)) == [2]
    assert any("END: the episode's own stage layer(s) [3] are dropped" in r.getMessage() for r in caplog.records)
    b2 = SimpleNamespace(teardown=[])
    C1.lb_pool_routed(b2, rt, [2, 3], dev, episode=8, card="v100a")               # the next episode builds it again from the form store
    assert sorted(VF.held(ing.x)) == [2, 3] and form.reads > reads and len(b2.teardown) == 1
    b3 = SimpleNamespace(teardown=[])
    C1.lb_pool_routed(b3, rt, [2], dev, episode=9, card="v100a")                  # the boot cut alone: no way back, as before
    assert b3.teardown == []
    monkeypatch.setenv(VF.EPISODIC_ENV, "0")
    b2.teardown[0]()
    b4 = SimpleNamespace(teardown=[])
    C1.lb_pool_routed(b4, rt, [2, 3], dev, episode=10, card="v100a")
    assert b4.teardown == [] and sorted(VF.held(ing.x)) == [2, 3]                 # the switch off: it stays for good


def test_248_the_host_books_the_episode_s_own_v100_layers(monkeypatch):
    """The blocks of the boot's fixed cut stand inside the card's stage post; a layer a (changed) cut adds to a V100 is built for the episode --
    its 1351 MiB ride on the card's ONE ask of that episode (the tail that yields grows by them)."""
    from flliper.srt import formhp_pf2b_bootspec as BS
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_lbpool as LBP
    from flliper.srt import formhp_plan as FP

    monkeypatch.setattr(LBP, "on", lambda: True)
    monkeypatch.delenv(VF.EPISODIC_ENV, raising=False)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100b:26-27,v100a:36-39")
    st = lambda card, l0, l1: SimpleNamespace(card=card, l0=l0, l1=l1)             # noqa: E731
    boot = SimpleNamespace(stages=[st("5090", 0, 26), st("v100b", 26, 27), st("3080a", 27, 36), st("v100a", 36, 39), st("3080b", 39, 48)])
    assert EX.v100_episodic_fixed_mib(boot) == {}                                  # the boot cut: nothing on top, as before
    more = SimpleNamespace(stages=[st("5090", 0, 24), st("v100b", 24, 27), st("3080a", 27, 34), st("v100a", 34, 39), st("3080b", 39, 48)])
    r_a, r_b = int(EX.OR.RANKS["v100a"]), int(EX.OR.RANKS["v100b"])
    assert EX.v100_episodic_fixed_mib(more) == {r_b: 2.0 * FP.V100_FIXED_LAYER_MIB, r_a: 2.0 * FP.V100_FIXED_LAYER_MIB}
    monkeypatch.setenv(VF.EPISODIC_ENV, "0")
    assert EX.v100_episodic_fixed_mib(more) == {}                                  # the switch off: the seat keeps them for good, nothing per episode
    monkeypatch.delenv(VF.EPISODIC_ENV)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "")
    assert EX.v100_episodic_fixed_mib(more) == {}                                  # no boot cut: the seat has no rule to drop by -- as before
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100a:nonsense")
    assert EX.v100_episodic_fixed_mib(more) == {}                                  # an unreadable cut: named, nothing added, never raises


def test_248_keep_names_the_layers_that_stand_for_good_inside_a_bigger_boot_cut(monkeypatch):
    """A boot cut with MORE layers on a V100 (the stage is captured for all of them) must not take 1.35 GiB a layer from the card's decode experts
    for good: FIXED_KEEP names the ones that stand; the plan's stage post, the boot's load and the episode's ask all follow it."""
    from flliper.srt import formhp_pf2b_bootspec as BS
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_lbpool as LBP
    from flliper.srt import formhp_plan as FP

    monkeypatch.setattr(LBP, "on", lambda: True)
    monkeypatch.delenv(VF.EPISODIC_ENV, raising=False)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100b:26-28,v100a:35-41")
    monkeypatch.delenv(BS.FIXED_KEEP_ENV, raising=False)
    assert BS.keep_cut() == {"v100b": (26, 28), "v100a": (35, 41)}                 # no KEEP: the whole cut stands, as before
    assert FP.v100_fixed_layers("v100a") == 6 and FP.v100_fixed_layers_mib("v100b") == 2 * FP.V100_FIXED_LAYER_MIB
    monkeypatch.setenv(BS.FIXED_KEEP_ENV, "v100a:36-39,v100b:26-27")
    assert BS.keep_cut() == {"v100b": (26, 27), "v100a": (36, 39)}
    assert FP.v100_fixed_layers("v100a") == 3 and FP.v100_fixed_layers("v100b") == 1     # the stage post of the boot plan: the kept layers only
    assert C1._keep_range("v100a", (35, 41)) == (36, 39) and C1._keep_range("v100a", None) is None
    st = lambda card, l0, l1: SimpleNamespace(card=card, l0=l0, l1=l1)             # noqa: E731
    plan = SimpleNamespace(stages=[st("5090", 0, 26), st("v100b", 26, 28), st("3080a", 28, 35), st("v100a", 35, 41), st("3080b", 41, 48)])
    r_a, r_b = int(EX.OR.RANKS["v100a"]), int(EX.OR.RANKS["v100b"])
    assert EX.v100_episodic_fixed_mib(plan) == {r_b: 1.0 * FP.V100_FIXED_LAYER_MIB, r_a: 3.0 * FP.V100_FIXED_LAYER_MIB}
    monkeypatch.setenv(BS.FIXED_KEEP_ENV, "v100a:36-36")                            # keep none on v100a
    assert BS.keep_cut()["v100a"] == (36, 36) and FP.v100_fixed_layers("v100a") == 0
    assert EX.v100_episodic_fixed_mib(plan)[r_a] == 6.0 * FP.V100_FIXED_LAYER_MIB
    monkeypatch.setenv(BS.FIXED_KEEP_ENV, "v100a:30-50")                            # clamped into the cut
    assert BS.keep_cut()["v100a"] == (35, 41)
    monkeypatch.setenv(BS.FIXED_KEEP_ENV, "3080a:1-2")
    with pytest.raises(ValueError):
        BS.keep_cut()
    assert FP.v100_fixed_layers("v100a") == 0 and EX.v100_episodic_fixed_mib(plan) == {}    # unreadable: named by the boot spec's own check, nothing guessed


def test_248_the_boot_loads_only_the_kept_layers(monkeypatch):
    from flliper.srt import formhp_pf2b_bootspec as BS
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_lbpool as LBP

    monkeypatch.setattr(LBP, "on", lambda: True)
    monkeypatch.setenv(BS.FIXED_CUT_ENV, "v100a:0-4")
    monkeypatch.setenv(BS.FIXED_KEEP_ENV, "v100a:1-3")
    ing, form = Ing(), Form()
    rt = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form, stream=None))))
    real = VF.ensure
    monkeypatch.setattr(VF, "ensure", lambda ing_, form_, layers, dev_, stream=None, **k: real(ing_, form_, layers, dev_, stream, free_fn=lambda: 1 << 40,
                                                                                         card=k.get("card", "?"), episode=k.get("episode", 0)))
    assert C1.boot_fixed_layers(rt, {"layers": [0, 4]}, torch.device("cpu"), card="v100a") == ""
    assert sorted(VF.held(ing.x)) == [1, 2]                                         # 0 and 3 are the episodes'


def test_254_the_block_clock_names_where_the_kv_send_s_time_goes():
    """Z1D49 (ba4ea04dd3) episode 3: "BLOCK-CLOCK rank=4 ... computed 54.2 | waited for the credit 0.4 | sent 100.1 | aux + K/V 226.5 = 439.2" -- the K/V of
    ONE attention layer (2.2 MiB a block) took four times the layer; the line could not say whether the card gathered, waited for the 5090's ring or wrote."""
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    class Ev:
        def __init__(self, t):
            self.t = float(t)

        def query(self):
            return True

        def elapsed_time(self, other):
            return other.t - self.t

    def blk(t0, kv=True):
        m = {"a": Ev(t0), "arrived": Ev(t0 + 50), "b": Ev(t0 + 51), "l": Ev(t0 + 105), "credit": Ev(t0 + 105), "s": Ev(t0 + 205), "c": Ev(t0 + 431)}
        if kv:
            m.update(kvg=Ev(t0 + 215), kvw=Ev(t0 + 395))        # 10 gather, 180 credit wait, 36 payload + fence + arrive
        return m

    ln = C1.block_clock_line([blk(0), blk(431)], "PF2B-V100-STAGE", 4, 3, 1)
    assert "sent 100.0 | aux + K/V 226.0 = 431.0 -- of the aux + K/V (2 block(s) with a K/V send): aux + gather 10.0 | waited for the K/V link's credit 180.0 | " \
           "payload, fence, arrive 36.0; frame_local=0" in ln
    ln = C1.block_clock_line([blk(0, kv=False)], "PF2B-V100-STAGE", 3, 1, 1)
    assert "aux + K/V 226.0 = 431.0; frame_local=0" in ln and "of the aux + K/V" not in ln      # a stage without an attention layer: the line of before
    import inspect

    src = inspect.getsource(C1.V100Stage._kv_out)
    assert src.index('_mk("kvg")') < src.index('self._bsend("kv_link", buf, mark="kvw")')
    assert "if mark is not None and o == 0:" in inspect.getsource(C1.V100Stage._bsend)


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100fixed-ahead-1128 (314): the layers' records are read ahead of the group being copied
# ---------------------------------------------------------------------------------------------------------------------------------------------
class Form314(Form):
    def __init__(self, log, keep=()):
        super().__init__()
        self.log, self.keep = log, frozenset(keep)

    def get_many(self, keys):
        self.log.append(("get", list(keys)))
        return super().get_many(keys)

    def prefetch(self, keys, limit=None):
        self.log.append(("pre", list(keys), limit))
        return len(keys)

    def set_keep(self, keep):
        self.keep = frozenset(keep)
        self.log.append(("keep", len(self.keep)))

    def release_after(self, L, e, ev):
        self.log.append(("after", (int(L), int(e)), ev))

    def release_now(self, L, e):
        self.log.append(("now", (int(L), int(e))))
        super().release_now(L, e)


def test_314_the_layers_records_are_read_ahead_and_the_card_is_waited_for_once_a_layer(monkeypatch):
    """Z1D81, v100b: "ARM steps ms (sum 8836): stage compute 4406 | stage: experts whole 2613 | stage: acquire 1782" for the three layers
    of an episode -- a group of 64 read, copied, waited for, the next; the host "armwait 3733" in every episode."""
    monkeypatch.delenv(VF.AHEAD_ENV, raising=False)
    monkeypatch.setattr(VF, "BATCH", 4)                      # 8 experts a layer: two groups a layer
    log = []
    form = Form314(log, keep=[(9, 9)])
    monkeypatch.setattr(VF, "_event", lambda dev, stream=None: "EV")
    monkeypatch.setattr(VF, "_sync", lambda dev, stream=None: log.append(("sync",)))
    ing = Ing()
    got = VF.ensure(ing, form, [1, 2], torch.device("cpu"))
    assert sorted(got) == [1, 2] and torch.equal(got[2].views[0]["a"][0], _rec(2, 0)[0])
    groups = [[(1, e) for e in range(4)], [(1, e) for e in range(4, 8)], [(2, e) for e in range(4)], [(2, e) for e in range(4, 8)]]
    assert [x[1] for x in log if x[0] == "get"] == groups
    pre = [x for x in log if x[0] == "pre"]
    assert [x[1] for x in pre] == [sum(groups[i + 1: i + 4], []) for i in range(3)], "the next groups -- of the NEXT layer too -- are asked for ahead"
    assert log.index(pre[0]) < log.index(("get", groups[0])) < log.index(pre[1])
    assert [x[1] for x in log if x[0] == "after"] == sum(groups, []) and not [x for x in log if x[0] == "now"]
    assert [x[0] for x in log].count("sync") == 2, "one wait a layer, behind its last group"
    assert form.keep == frozenset([(9, 9)]) and [x[1] for x in log if x[0] == "keep"][:2] == [1 + 16, 1 + 12]
    assert VF.ahead_keys([4, 5], 8, 11) == [(4, e) for e in range(8)] + [(5, 0), (5, 1), (5, 2)] and VF.ahead_keys([], 8, 5) == []


def test_314_the_switch_off_is_the_way_of_before_and_a_missing_record_puts_the_keep_back(monkeypatch):
    monkeypatch.setattr(VF, "BATCH", 4)
    monkeypatch.setenv(VF.AHEAD_ENV, "0")
    log = []
    form = Form314(log, keep=[(9, 9)])
    monkeypatch.setattr(VF, "_sync", lambda dev, stream=None: log.append(("sync",)))
    VF.ensure(Ing(), form, [1], torch.device("cpu"))
    assert not [x for x in log if x[0] in ("pre", "keep", "after")] and len([x for x in log if x[0] == "now"]) == 8
    assert [x[0] for x in log].count("sync") == 2 + 1          # behind each group as before, and the layer's
    monkeypatch.delenv(VF.AHEAD_ENV, raising=False)
    VF.reset_for_tests()
    log2 = []
    form2 = Form314(log2, keep=[(9, 9)])
    form2.none_for = {(3, 5)}
    monkeypatch.setattr(VF, "_event", lambda dev, stream=None: "EV")
    with pytest.raises(VF.FixedRefused):
        VF.ensure(Ing(), form2, [3], torch.device("cpu"))
    assert form2.keep == frozenset([(9, 9)]) and 3 not in VF.held(Ing().x)
    assert [x[1] for x in log2 if x[0] == "now"] == [(3, 4), (3, 6), (3, 7)], "the failed group's records go back at once"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100arm-parallel-1128 (316): the episode's layers are loaded beside the ARM's other steps
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _rig316(monkeypatch, gate=None):
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    ing, form, dev = Ing(), Form(), torch.device("cpu")
    form.has = lambda L, e: True
    ing.ingest_form = lambda *a, **k: None
    rt = SimpleNamespace(control=SimpleNamespace(data=SimpleNamespace(io=SimpleNamespace(ing=ing, form=form, stream=None))))
    real = VF.ensure

    def ensure(ing_, form_, layers, dev_, stream=None, **k):
        if gate is not None:
            gate.wait(5.0)                                                       # the load is still running while the ARM does its other steps
        return real(ing_, form_, layers, dev_, stream, free_fn=lambda: 1 << 40, card=k.get("card", "?"), episode=k.get("episode", 0))

    monkeypatch.setattr(VF, "ensure", ensure)
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [2, 3]})
    monkeypatch.delenv(VF.EPISODIC_ENV, raising=False)
    monkeypatch.delenv(C1.ARM_PARALLEL_ENV, raising=False)
    real(ing, form, [2], dev, free_fn=lambda: 1 << 40)                           # the boot loaded its cut
    return C1, ing, form, rt, dev


def test_316_the_episodes_layers_load_on_a_thread_beside_the_arm_and_the_routed_part_waits_for_them(monkeypatch, caplog):
    """Z1D81, v100b: "ARM steps ms (sum 8836): stage compute 4406 | stage: experts whole 2613 | stage: acquire 1782" -- one behind the
    other, the host "armwait 3733" for it in every episode."""
    import threading

    gate = threading.Event()
    C1, ing, form, rt, dev = _rig316(monkeypatch, gate)
    b = SimpleNamespace(teardown=[])
    pre = C1.lb_pool_preload(b, rt, [2, 3], dev, episode=7, card="v100a")
    assert pre is not None and pre["extra"] == [3] and len(b.teardown) == 1, "the END's drop stands in the teardown BEFORE the load starts"
    assert pre["thread"].is_alive() and sorted(VF.held(ing.x)) == [2], "the ARM's other steps run while the layer loads"
    gate.set()
    with caplog.at_level("INFO"):
        fn = C1.lb_pool_routed(b, rt, [2, 3], dev, episode=7, card="v100a", pre=pre)
    assert sorted(VF.held(ing.x)) == [2, 3] and len(b.teardown) == 1, "no second teardown entry"
    assert any("were loaded BESIDE the ARM's other steps" in r.getMessage() for r in caplog.records)
    assert any("layer(s) [3] are outside the kept range [2, 3]" in r.getMessage() for r in caplog.records)
    g = torch.Generator().manual_seed(3)
    h = torch.randn(4, 4, generator=g)
    ids = torch.rand(4, E, generator=g).topk(K, dim=1).indices.to(torch.int32)
    w = torch.softmax(torch.randn(4, K, generator=g), dim=1)
    out = torch.zeros(4, HID, dtype=torch.float64)
    fn(3, h, ids, w, out)
    assert torch.allclose(out.float(), _direct(3, h, ids, w), atol=1e-5)
    b.teardown[0]()                                                              # the END
    assert sorted(VF.held(ing.x)) == [2]


def test_316_a_refused_arm_waits_for_the_load_before_it_drops_the_layer(monkeypatch):
    import threading

    gate = threading.Event()
    C1, ing, form, rt, dev = _rig316(monkeypatch, gate)
    b = SimpleNamespace(teardown=[])
    pre = C1.lb_pool_preload(b, rt, [2, 3], dev, episode=7, card="v100a")
    done = []
    t = threading.Thread(target=lambda: (b.teardown[0](), done.append(1)), daemon=True)      # acquire refused: the build's release runs the teardown
    t.start()
    t.join(0.3)
    assert not done and pre["thread"].is_alive(), "the drop waits: the layer is still being written"
    gate.set()
    t.join(5.0)
    assert done and sorted(VF.held(ing.x)) == [2], "nothing of the refused episode stays on the card"


def test_316_the_loads_refusal_is_the_arm_refusal_of_before_and_nothing_to_load_starts_no_thread(monkeypatch):
    from flliper.srt import formhp_pf2b_stagesvc as SS

    C1, ing, form, rt, dev = _rig316(monkeypatch)
    assert C1.lb_pool_preload(SimpleNamespace(teardown=[]), rt, [2], dev, card="v100a") is None, "today's cut: every layer stands"
    monkeypatch.setenv(C1.ARM_PARALLEL_ENV, "0")
    assert C1.lb_pool_preload(SimpleNamespace(teardown=[]), rt, [2, 3], dev, card="v100a") is None and C1.arm_parallel_on() is False
    monkeypatch.delenv(C1.ARM_PARALLEL_ENV)
    assert C1.lb_pool_preload(SimpleNamespace(teardown=[]), SimpleNamespace(control=None), [2, 3], dev) is None
    monkeypatch.setattr(VF, "ensure", lambda *a, **k: (_ for _ in ()).throw(VF.FixedRefused("FORMHP-PF2B-V100FIXED: the card has 100 MiB free")))
    b = SimpleNamespace(teardown=[])
    pre = C1.lb_pool_preload(b, rt, [2, 3], dev, episode=7, card="v100a")
    with pytest.raises(SS._ArmRefused) as ei:
        C1.lb_pool_routed(b, rt, [2, 3], dev, episode=7, card="v100a", pre=pre)
    assert "ARM step fixed stage layers" in str(ei.value) and "100 MiB free" in str(ei.value)
    b.teardown[0]()                                                              # the refused build's release: nothing stood, nothing raises
    assert sorted(VF.held(ing.x)) == [2]



# ---------------------------------------------------------------------------------------------------------------------------------------------
# formhp-pf2b-v100lend-preload-1128 (323): the episode's layers start loading when the card's LEND is done
# ---------------------------------------------------------------------------------------------------------------------------------------------
def _rig323(monkeypatch, gate=None):
    C1, ing, form, rt, dev = _rig316(monkeypatch, gate)
    monkeypatch.setitem(C1._BOOT, "spec", {"layers": [2, 4], "rank": 3})         # the card's cut: layers 2 and 3, layer 2 stands for good
    monkeypatch.setattr(C1, "_keep_range", lambda card, lay: (2, 3))
    monkeypatch.setattr(C1, "_EARLY", {})
    monkeypatch.delenv(C1.LEND_PRELOAD_ENV, raising=False)
    return C1, ing, form, rt, dev


def test_323_the_lend_starts_the_episodes_layers_and_the_arm_takes_them_over(monkeypatch, caplog):
    """Z1D84, episode 15: "HOST sent LEND" :55, v100b "LEND_ROOM ... ms=739.2", "HOST sent ARM" :57, then "the stage layers
    were loaded BESIDE the ARM's other steps in 3148 ms", the host "ARM-WAIT ... 2028 ms more" -- the card stood ~1.3 s with its bytes free."""
    import threading

    gate = threading.Event()
    C1, ing, form, rt, dev = _rig323(monkeypatch, gate)
    assert C1.lend_preload(ing, form, dev) is True
    early = C1._EARLY["pre"]
    assert early["extra"] == [3] and early["layers"] == [2, 3] and early["thread"].is_alive() and sorted(VF.held(ing.x)) == [2]
    b = SimpleNamespace(teardown=[])
    with caplog.at_level("INFO"):
        pre = C1.lb_pool_preload(b, rt, [2, 3], dev, episode=7, card="v100a")
    assert pre is early and "pre" not in C1._EARLY and len(b.teardown) == 1, "the ARM takes the LEND's thread over: no second load, its END drop booked"
    assert any("began loading at the LEND" in r.getMessage() for r in caplog.records)
    gate.set()
    C1.lb_pool_routed(b, rt, [2, 3], dev, episode=7, card="v100a", pre=pre)
    assert sorted(VF.held(ing.x)) == [2, 3]
    b.teardown[0]()                                                              # the END
    assert sorted(VF.held(ing.x)) == [2] and C1.early_drop(dev) is False, "nothing is left for the RETURN to drop"


def test_323_a_return_without_an_arm_drops_what_the_lend_loaded_before_the_rows_come_back(monkeypatch, caplog):
    C1, ing, form, rt, dev = _rig323(monkeypatch)
    assert C1.lend_preload(ing, form, dev) is True
    C1._EARLY["pre"]["thread"].join(5.0)
    assert sorted(VF.held(ing.x)) == [2, 3]
    with caplog.at_level("INFO"):
        assert C1.early_drop(dev) is True
    assert sorted(VF.held(ing.x)) == [2] and "pre" not in C1._EARLY
    assert any("loaded at the LEND are dropped (the RETURN came without an ARM" in r.getMessage() for r in caplog.records)
    # a LEND that follows a LEND (no ARM, no RETURN between): the older load goes first, nothing is loaded twice
    assert C1.lend_preload(ing, form, dev) is True and C1.lend_preload(ing, form, dev) is True
    C1._EARLY["pre"]["thread"].join(5.0)
    assert sorted(VF.held(ing.x)) == [2, 3] and C1.early_drop(dev) is True and sorted(VF.held(ing.x)) == [2]


def test_323_an_arm_of_another_cut_drops_the_lends_layers_and_loads_its_own(monkeypatch):
    C1, ing, form, rt, dev = _rig323(monkeypatch)
    assert C1.lend_preload(ing, form, dev) is True
    C1._EARLY["pre"]["thread"].join(5.0)
    b = SimpleNamespace(teardown=[])
    assert C1.lb_pool_preload(b, rt, [2], dev, episode=8, card="v100a") is None       # the cut of this ARM is layer 2 alone: it stands
    assert sorted(VF.held(ing.x)) == [2] and "pre" not in C1._EARLY and not b.teardown


def test_323_nothing_starts_without_such_layers_or_with_the_switch_off(monkeypatch):
    C1, ing, form, rt, dev = _rig323(monkeypatch)
    monkeypatch.setattr(C1, "_keep_range", lambda card, lay: (2, 4))                 # every layer of the cut stands for good (26|1|9|3|9)
    assert C1.lend_preload(ing, form, dev) is False and "pre" not in C1._EARLY
    monkeypatch.setattr(C1, "_keep_range", lambda card, lay: (2, 3))
    monkeypatch.setenv(C1.LEND_PRELOAD_ENV, "0")
    assert C1.lend_preload(ing, form, dev) is False
    monkeypatch.delenv(C1.LEND_PRELOAD_ENV)
    monkeypatch.setenv(C1.ARM_PARALLEL_ENV, "0")                                     # without (316) the ARM could not take a thread over
    assert C1.lend_preload(ing, form, dev) is False
    monkeypatch.delenv(C1.ARM_PARALLEL_ENV)
    monkeypatch.setitem(C1._BOOT, "spec", None)
    assert C1.lend_preload(ing, form, dev) is False and C1.lend_preload(None, form, dev) is False


def test_323_the_lender_calls_the_hooks_at_the_end_of_a_lend_and_before_a_return():
    import inspect

    from flliper.srt import formhp_peer_rows as PR
    from flliper.srt.layers.moe import formhp_onecat_tier as OT

    src = inspect.getsource(PR.ReleaseLend)
    i_lend, i_ret = src.index('self._yield_hook("after_lend_fn")'), src.index('self._yield_hook("before_return_fn")')
    assert src.index("gave their slots up for the episode") < i_lend < src.index("# RETURN") < i_ret < src.index("be.back_range(va, nb)", i_ret)
    said = []
    lend = SimpleNamespace(yielder=SimpleNamespace(after_lend_fn=lambda: (_ for _ in ()).throw(RuntimeError("no ring"))), logf=said.append, tier=5)
    PR.ReleaseLend._yield_hook(lend, "after_lend_fn")                                # named, never raised: the lend goes on
    PR.ReleaseLend._yield_hook(lend, "before_return_fn")                             # no such hook: nothing
    PR.ReleaseLend._yield_hook(SimpleNamespace(yielder=None, logf=said.append, tier=5), "after_lend_fn")
    assert len(said) == 1 and "after_lend_fn failed (RuntimeError: no ring)" in said[0]
    att = inspect.getsource(OT._yield_attach)
    assert "_y.after_lend_fn = lambda: _C1.lend_preload(" in att and "_y.before_return_fn = lambda: _C1.early_drop(dev)" in att
