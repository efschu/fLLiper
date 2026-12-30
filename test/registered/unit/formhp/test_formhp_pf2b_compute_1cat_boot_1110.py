# SPDX-License-Identifier: Apache-2.0
"""S5a step 4b: the BOOT CAPTURE of the 1Cat stage and its offload, CPU with fakes.

formhp_pf2b_compute_1cat.boot_capture(svc) -- called by install_seat -- records the stage's CUDA graphs ONCE, inside the tag region of the shared memory-saver
adapter (the seat graphs' pattern: pause / resume of a tag, same virtual addresses), parks the stage WARM and offloads the pool. An episode is
``BootStage.acquire`` (resume + rewire onto the episode) ... ``give_back`` (hold + pause). By CAPABILITY, not a switch: without VMM offload (device attribute 102 / the
adapter) the stage is refused by name ("no vmm offload").

  (1) boot: ONE capture phase, all of it inside the tag region (adapter: region(tag, backup) -> pause(tag)); the stage ends warm, the pool paused, capture forbidden;
  (2) episodes: resume -> rewire -> accept -> pass -> give_back: ZERO captures after the boot (spy), the held graphs replay, the pool is paused again;
  (3) a shape the boot did not cover is a NAMED refusal at run time (capture_forbidden), no capture; MUTANT capture allowed -> red;
  (4) no VMM / no adapter / no boot spec: named refusals, no stage, ``stage_compute`` 0 with the reason; with the capture standing ``boot_capture`` = 1 and the
      measured ``graph_need_mib`` in the handshake's stage_bytes (0 and named before);
  (5) the owner exchange is the one named gap of a layer (Part.eager), bound per episode through RoutedSlot (unbound = zeros)."""

from __future__ import annotations

import contextlib
import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_1110 as T  # noqa: E402  (the stage tests' CPU doubles: FakeOps, ToyParts, spec_dict, _pass)

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class FakeAdapter:
    """The TorchMemorySaverAdapter surface the stage uses: region_config(tag, backup) / pause(tag) / resume(tag) / tag_bytes(tag)."""

    def __init__(self, ops=None):
        self.calls = []
        self.in_region = None
        self.ops = ops

    @contextlib.contextmanager
    def region_config(self, tag, enable_cpu_backup=False):
        self.calls.append(("region", tag, bool(enable_cpu_backup)))
        self.in_region = tag
        try:
            yield
        finally:
            self.in_region = None
            self.calls.append(("region_end", tag))

    def pause(self, tag):
        self.calls.append(("pause", tag))

    def resume(self, tag):
        self.calls.append(("resume", tag))

    def tag_bytes(self, tag):
        return 96 << 20


class SpyOps(T.FakeOps):
    """FakeOps whose captures record whether the adapter's tag region was open (the boot capture's addresses are the tag's)."""

    adapter = None

    def capture(self, fns):
        self.captures_in_region = getattr(self, "captures_in_region", [])
        self.captures_in_region.append(self.adapter.in_region if self.adapter is not None else None)
        return super().capture(fns)


@pytest.fixture(autouse=True)
def _clean():
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)


def _episode(bs, d):
    """The episode's views (the stage tests' regions / window doubles) handed to acquire."""
    regs = {"down": types.SimpleNamespace(t=torch.zeros(1 << 20, dtype=torch.uint8))}
    return bs.acquire(T.VS.StageSpec.from_dict(d), 0, regions=lambda s: regs[s["name"]],
                      windows=lambda n: types.SimpleNamespace(t=torch.zeros(int(n), dtype=torch.uint8), size=int(n), reply={"kind": "test"}))


def _boot(vmm=(True, ""), adapter="fake", spec=True, **kw):
    ops = SpyOps()
    ad = FakeAdapter(ops) if adapter == "fake" else adapter
    ops.adapter = ad
    ops.gpool = 160 << 20
    logs = []
    fac = {}

    def factory(sp, slot):
        fac["f"] = T.ToyParts(ops)
        fac["slot"] = slot
        return fac["f"]

    bs = C1.boot_capture(None, T.spec_dict() if spec else None, adapter=ad, vmm=lambda: vmm, ops=ops, factory=factory, dev=torch.device("cpu"),
                         logf=logs.append, **kw)
    return bs, ops, ad, fac, logs


def test_the_boot_records_the_graphs_once_inside_the_tag_region_and_parks_the_pool():
    bs, ops, ad, _fac, logs = _boot()
    assert bs is not None and bs.stage.state == "warm" and bs.stage.capture_forbidden and bs.pool.state == "paused"
    assert ops.captures and all(t == C1.BOOT_TAG for t in ops.captures_in_region), "every capture ran inside the tag region (the pool's addresses are the tag's)"
    assert ad.calls[0] == ("region", C1.BOOT_TAG, True) and ("pause", C1.BOOT_TAG) in ad.calls and ad.calls.index(("region_end", C1.BOOT_TAG)) < ad.calls.index(("pause", C1.BOOT_TAG))
    assert C1.boot_stage() is bs and any("BOOT-CAPTURE ok" in l and "graph_need_mib=160" in l for l in logs), logs


def test_an_episode_resumes_rewires_replays_and_parks_again_with_zero_captures():
    bs, ops, ad, fac, _ = _boot()
    n_caps = len(ops.captures)
    st = _episode(bs, T.spec_dict(episode=4))                                       # the Hauptverteiler / the ARM: pool back at its addresses
    assert ad.calls.count(("resume", C1.BOOT_TAG)) == 1 and bs.pool.state == "resumed" and st.state == "rewired"
    st.open_windows()
    st.land_bulk()
    st.accept()
    ops.phase = "queue"
    fac["f"].calls.clear()
    T._pass(st)
    ok, bad = T.graph_only(fac["f"], st)
    assert ok, bad[:5]
    assert len(ops.captures) == n_caps, "SPY: zero captures after the boot"
    assert st.stats["passes"] == 1 and st.stats["replayed"] == 3 * 4
    assert bs.give_back() and st.state == "warm" and bs.pool.state == "paused" and ad.calls[-1] == ("pause", C1.BOOT_TAG)
    # the next episode again, still no capture
    st = _episode(bs, T.spec_dict(episode=5))
    st.open_windows()
    st.accept()
    assert len(ops.captures) == n_caps and ad.calls.count(("resume", C1.BOOT_TAG)) == 2 and bs.episodes == 2


def test_a_spec_the_boot_did_not_cover_is_refused_by_name_and_the_pool_is_parked_again():
    bs, ops, ad, _fac, _ = _boot()
    n_caps = len(ops.captures)
    with pytest.raises(C1.StageRefused, match="warm rewire refused"):
        bs.acquire(T.VS.StageSpec.from_dict(T.spec_dict(episode=4, layers=[5, 9])), 0)       # another layer range than the boot split
    assert bs.pool.state == "paused" and ad.calls[-1] == ("pause", C1.BOOT_TAG)
    # a width the boot did not capture: refused when the pass would need it, never captured
    st = _episode(bs, T.spec_dict(episode=4, shapes=[[8, 1], [8, 2], [4, 1]]))
    st.open_windows()
    with pytest.raises(C1.StageRefused, match="FORBIDDEN"):
        st.accept()
    assert len(ops.captures) == n_caps


def test_mutant_capture_allowed_at_run_time_is_red(monkeypatch):
    bs, ops, _ad, _fac, _ = _boot()
    bs.stage.capture_forbidden = False                                                   # the mutant: the rule is gone
    st = _episode(bs, T.spec_dict(episode=4, shapes=[[8, 1], [8, 2], [4, 1]]))
    st.open_windows()
    n = len(ops.captures)
    st.accept()
    assert len(ops.captures) > n                                                         # it captured at run time: exactly what test 3 / the rule forbids
    with pytest.raises(AssertionError):
        assert len(ops.captures) == n


@pytest.mark.parametrize("kw,needle", [(dict(vmm=(False, "device attribute 102 = 0")), "no vmm offload"),
                                       (dict(adapter=None), "no vmm offload"),
                                       (dict(spec=False), "no boot spec")])
def test_without_the_capability_or_the_spec_the_stage_is_refused_by_name_no_capture(kw, needle):
    if kw.get("adapter", "fake") is None:
        kw = dict(kw, adapter=None)
    ops_spy = []
    bs, ops, _ad, _fac, logs = _boot(**kw)
    assert bs is None and C1.boot_stage() is None and not ops.captures
    info = C1.stage_compute_info()
    assert info["stage_compute"] == 0 and info["boot_capture"] == 0 and needle in info["stage_compute_why"], info
    assert any("BOOT-CAPTURE refused" in l and needle in l for l in logs)
    sb = C1.stage_bytes_info()
    assert sb["graph_need_mib"] == 0 and "not measured" in sb["graph_need_why"]


def test_the_handshake_reports_the_boot_capture_and_the_measured_graph_pool():
    bs, _ops, _ad, _fac, _ = _boot()
    info = C1.stage_compute_info()
    assert info["boot_capture"] == 1 and info["graph_need_mib"] == 160
    assert C1.stage_bytes_info() == {"graph_need_mib": 160, "pool_mib": 96, "rewire_pending_mib": 0}
    # step B wired the runner over the shared wire (RUNNER_WIRED is AN by default): with the boot capture standing, the handshake reports stage_compute = 1
    assert info["stage_compute"] == 1
    C1.RUNNER_WIRED, old = False, C1.RUNNER_WIRED
    try:                                                       # the A/B reading stays provable both ways (no feature switch, just the line)
        ab = C1.stage_compute_info()
        assert ab["stage_compute"] == 0 and ab["stage_compute_why"] == C1.RUNNER_NOT_WIRED
    finally:
        C1.RUNNER_WIRED = old


def test_the_owner_exchange_is_the_one_named_gap_and_the_slot_binds_per_episode():
    slot = C1.RoutedSlot()
    out = torch.ones(2, 3)
    slot(0, None, None, None, out)
    assert not slot.bound and float(out.abs().sum()) == 0.0                              # unbound: the boot placeholder writes zeros
    seen = []
    slot.bind(lambda layer, x, ids, w, o: (seen.append(layer), o.fill_(2.0)))
    slot(7, None, None, None, out)
    assert slot.bound and seen == [7] and float(out.sum()) == 12.0
    # Part.eager makes LayerGraph a gap even for nreq == 1
    ops = T.FakeOps()
    lg = C1.LayerGraph((0, 8, 1), [C1.Part("a", lambda: None), C1.Part("moe.routed", lambda: None, eager=True), C1.Part("b", lambda: None)], ops)
    assert [k for k, _ in lg.pieces] == ["graph", "eager", "graph"] and lg.gaps == [("moe.routed", "the owner channel's exchange (eager by design)")]


def test_build_stage_names_the_state_of_the_boot_capture(monkeypatch):
    """A segment of this card: refused by name with the reason of the missing boot capture, or -- with the capture standing -- with the missing runner."""
    from flliper.srt import formhp_devorder as DO
    from flliper.srt import formhp_pf2b_order as OR
    from flliper.srt import formhp_pf2b_stagesvc as SV
    import test_formhp_pf2b_compute_1cat_owner_1110 as O

    monkeypatch.setattr(DO, "available", lambda kind="cuda": True)
    svc, _ = O._svc(monkeypatch)
    why = svc.handler(OR.OP_ARM, 5, O._order(O.PLAN_V100))
    assert why and "stage compute" in why and "boot capture has not run" in why, why     # without a capture the named NO_STAGE_COMPUTE stands (B4)
    _boot()
    old = C1.RUNNER_WIRED
    try:
        C1.RUNNER_WIRED = False                                                          # the A/B reading of the wiring flag stays provable
        svc, _ = O._svc(monkeypatch)
        why = svc.handler(OR.OP_ARM, 6, O._order(O.PLAN_V100, episode=6))
        assert why and C1.RUNNER_NOT_WIRED in why, why
    finally:
        C1.RUNNER_WIRED = old
    svc, _ = O._svc(monkeypatch)                                                          # AN (default): the wiring runs and names its own missing input
    why = svc.handler(OR.OP_ARM, 7, O._order(O.PLAN_V100, episode=7))
    assert why and "rest_tokens" in why, why                                             # this order carries no episode length: named, not "not wired"
    assert SV  # the shared service is the caller


def stage_ptrs_equal(bs):
    return C1.stage_va_map(bs.stage) == bs.va0


def test_the_boot_captured_addresses_are_kept_every_episode_and_a_moved_one_is_refused_by_name():
    """D's check: the buffers the graphs baked (activations, metadata, pools, the weights views of the bulk buffer = the target of the per-episode dense copy) sit at the SAME
    addresses in every episode; a re-bound tensor is a named refusal (pattern formhp_peer_graph.check_unmoved) and the pool is parked again."""
    bs, ops, ad, fac, _ = _boot()
    assert bs.va0 and any(k.startswith("acts") for k in bs.va0) and any(k.startswith("pools") for k in bs.va0)
    # the toy spec has no bulk weights; the weights views of the bulk buffer (the target of the dense copy) are covered by the same map on a stage that has them
    buf = torch.zeros(256, dtype=torch.uint8)
    fake = types.SimpleNamespace(weights={3: {"w13": buf[16:80].view(torch.uint8)}}, _bulk_buf=buf)
    m = C1.stage_va_map(fake)
    assert m["weights[3][w13]"] == buf.data_ptr() + 16 and m["_bulk_buf"] == buf.data_ptr()
    bs.check_unmoved()                                              # right after the capture
    _episode(bs, T.spec_dict(episode=4))                            # an episode: resume, check, rewire, all the same addresses
    assert stage_ptrs_equal(bs)
    bs.give_back()
    _episode(bs, T.spec_dict(episode=5))
    bs.give_back()
    w0 = next(iter(bs.stage.acts.values()))                         # a tensor re-bound after the capture (a fresh allocation where a graph expects the old one)
    old = w0.h
    w0.h = old.clone()
    with pytest.raises(C1.StageRefused, match=r"moved from .* after the capture"):
        _episode(bs, T.spec_dict(episode=6))
    assert bs.pool.state == "paused" and ad.calls[-1] == ("pause", C1.BOOT_TAG), "the refused episode parks the pool again"
    w0.h = old
    _episode(bs, T.spec_dict(episode=7))                            # restored: accepted again
