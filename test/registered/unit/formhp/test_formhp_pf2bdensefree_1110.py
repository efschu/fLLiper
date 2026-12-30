# SPDX-License-Identifier: Apache-2.0
"""formhp-densefree-1110: the 5090 gives its dense copies of the other stages' layers FREE for the episode and takes them back after it
(formhp_pf2b_densefree + formhp_pf2b_exec phases ``go`` / C3 / the forward guard).

Pinned here, CPU, over a fake saver (a memory model with per-byte mapping, data loss on unmap, a stable virtual address per tensor):
  * the span arithmetic: whole granules inside the union of the released tensors only, the complement is the plan;
  * RELEASE: the mapped bytes of the card really drop by the released MiB, the tensor's ADDRESS is unchanged, a live neighbour in a shared granule keeps its bytes;
  * RELOAD: the same addresses are mapped again and the bytes are back (host mirror), mirror made once (second episode: no new D2H), a weight written since is re-mirrored;
  * a tensor in no saver allocation is LEFT (named), a saver refusal leaves everything mapped, a failed map-back is loud and keeps the state ``released`` (retry works);
  * the source choice (host mirror vs a live peer copy);
  * executor: ``go`` releases only under END2, C3 reloads BEFORE the account goes back, the forward guard reloads before today's path and raises when it cannot;
  * the planner capability follows the install (span map there -> credit possible; none -> credit 0, named) and is withdrawn when little could be released;
  * MUTANT "only copy" (the release skips the unmap) is red against the invariant 'mapped bytes dropped'.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import types

import pytest

from flliper.srt import formhp_pf2b_densefree as DF
from flliper.srt import formhp_pf2b_exec as EX
from flliper.srt import formhp_pf2b_stages as PS

G = 2 << 20
MiB = 1 << 20


class FakeTensor:
    """A tensor with a fixed virtual address inside one fake saver allocation; its bytes live in the fake card."""

    def __init__(self, card, base, off, nbytes, name, cuda=True):
        self.card, self.base, self.off, self.nb, self.name, self._cuda = card, base, off, nbytes, name, cuda
        self._version = 0
        self.device = "cuda:0"

    def data_ptr(self):
        return self.base + self.off

    def numel(self):
        return self.nb

    def element_size(self):
        return 1

    @property
    def is_cuda(self):
        return self._cuda

    def is_contiguous(self):
        return True


class FakeCard:
    """Fake saver: allocations (base -> size), mapped byte set per allocation, bytes lost when unmapped, set_spans = plan of MAPPED ranges (the real contract)."""

    def __init__(self):
        self.size = {}
        self.mapped = {}                  # base -> sorted list of mapped (a, b)
        self.data = {}                    # (base, offset) -> byte value (only for mapped offsets)
        self.rc = 0
        self.calls = []
        self.d2h = 0
        self.fail_map_once = False

    def alloc(self, base, size, fill=0):
        self.size[base] = size
        self.mapped[base] = [(0, size)]

    def mapped_bytes(self):
        return sum(b - a for v in self.mapped.values() for a, b in v)

    def is_mapped(self, base, off):
        return any(a <= off < b for a, b in self.mapped[base])


class FakeOps:
    available = True

    def __init__(self, card, unfit_base=None):
        self.card, self.mirror_store, self.unmap_noop = card, {}, False
        self.hidden = set()               # bases the saver does not know

    def granule(self, t):
        return G

    def segments(self):
        return sorted((b, s) for b, s in self.card.size.items())

    def info_size(self, base):
        return None if base in self.hidden else self.card.size.get(base)

    def set_spans(self, base, plan):
        self.card.calls.append((base, list(plan)))
        if self.unmap_noop and plan != [(0, self.card.size[base])]:
            return 0                       # the mutant's saver: nothing changes
        if self.card.rc:
            return self.card.rc
        full = plan == [(0, self.card.size[base])]
        if full and self.card.fail_map_once:
            self.card.fail_map_once = False
            return 2
        # the REAL contract (tms_csrc/core.cpp set_spans): an EMPTY plan is the stock mapping -- everything mapped (formhp-densefree-wholeseg-1130)
        self.card.mapped[base] = sorted(plan) if plan else [(0, self.card.size[base])]
        return 0

    def backup(self, t):
        self.card.d2h += 1
        return ("buf", t.name, t.nb)

    def restore(self, t, buf):
        assert buf[1] == t.name
        for o in range(t.off, t.off + t.nb, 4096):
            assert self.card.is_mapped(t.base, o), "reload wrote into an unmapped page"
        t.refilled = True

    def sync(self, t=None):
        pass


def _card_with_layers(n_layers=4, mb=6):
    """One allocation of n_layers tensors of ``mb`` MiB laid out back to back (offset +256 KiB: the edges share granules with the neighbour) plus a live 'other' tensor."""
    c = FakeCard()
    size = (n_layers * mb + 8) * MiB
    c.alloc(0x10000000, size)
    ts = {}
    off = 256 << 10
    for i in range(n_layers):
        ts[f"layers.{i}/w"] = FakeTensor(c, 0x10000000, off, mb * MiB, f"w{i}")
        off += mb * MiB
    other = FakeTensor(c, 0x10000000, off + (1 << 20), 3 * MiB, "other")   # a live neighbour NOT released
    return c, ts, other


def _invariant_dropped(card, before, want_mib):
    return before - card.mapped_bytes() >= want_mib * MiB


# ---------------------------------------------------------------------------------------------------------------------------
def test_inner_ranges_whole_granules_only_and_plan_is_complement():
    # one tensor [256K, 6M+256K): granules [2M,6M) fully inside, the edge granules stay mapped
    assert DF.inner_ranges([(256 << 10, 6 * MiB + (256 << 10))], G) == [(2 * MiB, 6 * MiB)]
    # touching tensors merge: the seam granule becomes releasable
    two = [(256 << 10, 6 * MiB + (256 << 10)), (6 * MiB + (256 << 10), 12 * MiB + (256 << 10))]
    assert DF.inner_ranges(two, G) == [(2 * MiB, 12 * MiB)]
    # a gap between them (a live block) keeps its granule
    gap = [(256 << 10, 5 * MiB), (7 * MiB, 12 * MiB)]
    assert DF.inner_ranges(gap, G) == [(2 * MiB, 4 * MiB), (8 * MiB, 12 * MiB)]
    assert DF.inner_ranges([(0, G - 1)], G) == []
    assert DF.mapped_plan(20 * MiB, [(2 * MiB, 6 * MiB), (8 * MiB, 12 * MiB)]) == [(0, 2 * MiB), (6 * MiB, 8 * MiB), (12 * MiB, 20 * MiB)]
    assert DF.mapped_plan(8 * MiB, []) == [(0, 8 * MiB)]


def test_release_drops_mapped_bytes_keeps_address_and_neighbour_reload_restores():
    c, ts, other = _card_with_layers()
    ops = FakeOps(c)
    df = DF.DenseFree(ops)
    before = c.mapped_bytes()
    ptrs = {k: t.data_ptr() for k, t in ts.items()}
    rep = df.release(ts, episode=1)
    assert df.state == "released" and not df.resident
    assert rep.released_mib > 0 and rep.tensors == 4
    assert _invariant_dropped(c, before, rep.released_mib - 1e-9)       # the card really got the pages back
    assert before - c.mapped_bytes() == int(rep.released_mib * MiB)
    # whole 24 MiB minus the two edge granule remnants -> 2..30 MiB window: 24 MiB spans [256K, 24M+256K): [2M, 24M) = 22 MiB
    assert rep.released_mib == 22.0
    assert df.posten()["owed_mib"] == 22.0 and df.posten()["state"] == "released" and df.posten()["name"] == "pf2b_dense_owed"
    assert {k: t.data_ptr() for k, t in ts.items()} == ptrs               # addresses stable (graphs keep their pointers)
    assert c.is_mapped(other.base, other.off) and c.is_mapped(other.base, other.off + other.nb - 1)   # the live neighbour keeps its pages
    assert not c.is_mapped(0x10000000, 10 * MiB)
    r2 = df.reload(1)
    assert df.resident and df.posten()["owed_mib"] == 0.0
    assert c.mapped_bytes() == before                                     # everything mapped again
    assert all(getattr(t, "refilled", False) for t in ts.values())       # the bytes came back
    assert r2.source == "host=4/peer=0"


def test_mirror_is_made_once_and_remade_after_a_write():
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    df.release(ts, 1)
    df.reload(1)
    assert c.d2h == 4
    df.release(ts, 2)
    df.reload(2)
    assert c.d2h == 4                      # the dense weights are static: the second episode only reloads
    ts["layers.2/w"]._version += 1         # a weight was written since
    df.release(ts, 3)
    df.reload(3)
    assert c.d2h == 5


def test_left_cases_are_named_and_never_credited():
    c, ts, other = _card_with_layers()
    stray = FakeTensor(c, 0x90000000, 0, 6 * MiB, "stray")     # in no saver segment
    cpu = FakeTensor(c, 0x10000000, 0, 6 * MiB, "cpu", cuda=False)
    ops = FakeOps(c)
    df = DF.DenseFree(ops)
    rep = df.release({**ts, "stray": stray, "cpu": cpu}, 1)
    assert rep.left_mib == 12.0 and "no saver segment" in rep.why_left or "not on the card" in rep.why_left
    assert rep.tensors == 4
    df.reload(1)
    # the saver does not know the allocation -> everything LEFT, nothing unmapped
    c2, ts2, _ = _card_with_layers()
    o2 = FakeOps(c2)
    o2.hidden.add(0x10000000)
    df2 = DF.DenseFree(o2)
    before = c2.mapped_bytes()
    rep2 = df2.release(ts2, 1)
    assert rep2.released_mib == 0 and rep2.left_mib == 24.0 and df2.resident and c2.mapped_bytes() == before


def test_saver_refusal_leaves_everything_mapped():
    c, ts, _o = _card_with_layers()
    c.rc = 5
    df = DF.DenseFree(FakeOps(c))
    before = c.mapped_bytes()
    rep = df.release(ts, 1)
    assert rep.released_mib == 0 and df.resident and c.mapped_bytes() == before and "set_spans rc=5" in rep.why_left


def test_failed_map_back_is_loud_state_stays_released_retry_works():
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    before = c.mapped_bytes()
    df.release(ts, 1)
    c.fail_map_once = True
    with pytest.raises(DF.DenseReloadFailed):
        df.reload(1)
    assert not df.resident and df.posten()["owed_mib"] > 0
    df.reload(1)                           # the retry maps only what failed
    assert df.resident and c.mapped_bytes() == before


def test_release_twice_without_reload_refuses():
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    df.release(ts, 1)
    with pytest.raises(RuntimeError):
        df.release(ts, 2)


def test_source_choice_prefers_a_live_stage_copy():
    # formhp-pfgap-1110: the stage card's copy is THE source when it is alive; the host mirror is the emergency path
    assert DF.choose_source(1 << 30) == "host"
    assert DF.choose_source(1 << 30, peer_alive=True, peer_gbps=18, host_gbps=24) == "peer"
    assert DF.choose_source(1 << 30, peer_alive=True, peer_gbps=40, host_gbps=24) == "peer"
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    df.release(ts, 1)
    got = []
    r = df.reload(1, peer_src={"layers.1/w": lambda t: got.append(t.name)}, peer_gbps=60.0)
    assert got == ["w1"] and r.source == "host=3/peer=1"


def test_mutant_only_copy_is_red():
    """The old executor path: sources copied, the 5090 keeps its pages. The invariant of the feature -- the mapped bytes drop by the released MiB -- must fail on it."""
    c, ts, _o = _card_with_layers()
    ops = FakeOps(c)
    ops.unmap_noop = True
    df = DF.DenseFree(ops)
    before = c.mapped_bytes()
    rep = df.release(ts, 1)
    assert not _invariant_dropped(c, before, rep.released_mib)        # reports a release, the card got nothing: the invariant catches it
    c2, ts2, _ = _card_with_layers()
    ok = DF.DenseFree(FakeOps(c2))
    b2 = c2.mapped_bytes()
    r2 = ok.release(ts2, 1)
    assert _invariant_dropped(c2, b2, r2.released_mib)


# ---------------------------------------------------------------------------------------------------------------------------
# executor
# ---------------------------------------------------------------------------------------------------------------------------
def _run(df, src, end2=True):
    env = EX.HostEnv(dense_free=df, dense_sources=lambda plan, mr: src)
    run = EX.EpisodeRun(types.SimpleNamespace(), env, episode=7)
    run.end2 = end2
    run.plan = types.SimpleNamespace(stages=[])
    return run


def test_go_releases_only_under_end2_and_c3_reloads_before_the_account_returns(monkeypatch):
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    run = _run(df, ts, end2=False)
    run._dense_release(None)
    assert df.resident                                    # no END2: the order is not owned -> copies as before
    run = _run(df, ts, end2=True)
    before = c.mapped_bytes()
    run._dense_release(None)
    assert not df.resident and run.dense_rep.released_mib == 22.0 and c.mapped_bytes() < before
    order = []
    monkeypatch.setattr(DF.DenseFree, "reload", lambda self, ep=None, **k: (order.append("reload"), setattr(self, "state", "resident"))[1])
    run.close_phase = "C3"
    run.lender = None
    run.booking = types.SimpleNamespace()
    from flliper.srt import formhp_pf2b_book as pb

    monkeypatch.setattr(pb, "end", lambda *a, **k: order.append("account_back"))
    run.env.haus_get = None
    run._gate_ended_it = lambda: False
    run.ep = types.SimpleNamespace(booking=None)
    run._release_returns()
    assert order == ["reload", "account_back"]


def test_a_failed_c3_reload_is_loud_not_silent_and_the_guard_retries_then_raises(monkeypatch, caplog):
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    run = _run(df, ts)
    run._dense_release(None)
    c.rc = 2                                              # the saver refuses every map
    with caplog.at_level("ERROR"):
        run._dense_back()
    assert not df.resident and any("RELOAD" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_END_FENCE_S", "0.1")
    ex = EX.HostPassExecutor(env_factory=lambda: run.env, ep_source=lambda: None)
    ex.run = run
    with pytest.raises(EX.StageAbort):
        ex._dense_guard()
    c.rc = 0
    ex._dense_guard()                                     # room is back: the guard maps it
    assert df.resident


def test_80_the_gates_episode_end_maps_the_dense_weights_back_before_it_returns(monkeypatch, caplog):
    """formhp-pf2b-denseend-1123 (80). Z1C04: the third episode ended with its request's last chunk; the decode started in the C++ loop ("no
    Python round") before any event drove the closing episode to its reload -- "Xid 13 ... MMU Fault" x 464, the server died. The gate's episode end now
    returns only with the weights mapped; a reload that cannot be done is named loudly, never raised into the gate."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_END_FENCE_S", "0.1")
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    run = _run(df, ts)
    run._dense_release(None)
    assert not df.resident
    ep = types.SimpleNamespace()
    run.ep = ep
    ex = EX.HostPassExecutor(env_factory=lambda: run.env, ep_source=lambda: ep)
    ex.run = run
    monkeypatch.setattr(ex, "tick", lambda src="tick": 0)
    monkeypatch.setattr(ex, "_close", lambda r, reason=None: ex.closing.append(r))      # the close itself is not this test's: the run is closing
    ex.episode_ended(ep)
    assert df.resident and ex.run is None                  # mapped back before the gate's event returns: a decode in the C++ loop finds every weight
    # a reload the saver refuses: named, the gate's event still returns (the forward guard raises when a Python forward follows)
    run2 = _run(df, ts)
    run2._dense_release(None)
    run2.ep = ep
    ex2 = EX.HostPassExecutor(env_factory=lambda: run2.env, ep_source=lambda: ep)
    ex2.run = run2
    monkeypatch.setattr(ex2, "tick", lambda src="tick": 0)
    monkeypatch.setattr(ex2, "_close", lambda r, reason=None: ex2.closing.append(r))
    c.rc = 2
    with caplog.at_level("ERROR"):
        ex2.episode_ended(ep)
    assert not df.resident and any("NOT mapped back at the episode's end" in r.getMessage() for r in caplog.records)
    c.rc = 0


def test_forward_guard_reloads_before_todays_path(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_END_FENCE_S", "0.1")
    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(FakeOps(c))
    run = _run(df, ts)
    run._dense_release(None)
    ex = EX.HostPassExecutor(env_factory=lambda: run.env, ep_source=lambda: None)
    DF._DF["df"] = df                                            # the construction's instance (no run: the guard finds it there)
    ep_none = ex._on_forward(None, types.SimpleNamespace())      # no episode of the gate: today's path (None) ...
    assert ep_none is None and not df.resident
    assert ex.on_forward(None, types.SimpleNamespace()) is None  # ... and on_forward maps the weights back before it returns it
    assert df.resident


# ---------------------------------------------------------------------------------------------------------------------------
# the planner's capability
# ---------------------------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _reset_cap():
    yield
    PS.set_exec_releases_dense(False, "executor_copies")
    DF.reset_for_tests()


def test_install_reports_the_capability_only_with_a_span_map(monkeypatch):
    c, _ts, _o = _card_with_layers()
    assert PS.exec_releases_dense() == (False, "executor_copies")
    assert DF.install(DF.DenseFree(FakeOps(c))) is not None
    assert PS.exec_releases_dense() == (True, "executor_releases")
    ops = FakeOps(c)
    ops.available = False
    assert DF.install(DF.DenseFree(ops)) is None
    assert PS.exec_releases_dense() == (False, "no_span_map")
    monkeypatch.setenv(DF.ENV, "0")
    assert DF.install(DF.DenseFree(FakeOps(c))) is None
    assert PS.exec_releases_dense() == (False, "dense_free_switch_off")


def test_judge_withdraws_the_credit_when_little_was_released():
    PS.set_exec_releases_dense(True)
    DF.judge(DF.Report(episode=1, planned_mib=1000.0, released_mib=900.0))
    assert PS.exec_releases_dense()[0] is True
    DF.judge(DF.Report(episode=2, planned_mib=1000.0, released_mib=100.0, why_left="no whole granule"))
    ok, why = PS.exec_releases_dense()
    assert ok is False and why.startswith("released_100_of_1000")


def test_47_the_reload_is_verified_against_the_mirror_and_a_difference_is_named(caplog, monkeypatch):
    """formhp-pf2b-denseverify-1122 (47): Z1B66 answered wrong on today's path after the first episode with a clean end. After the reload every released
    tensor is read back and compared with its mirror; an ops object without the two reads (the doubles above) is not verified -- their D2H counts stand."""
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_DENSE_VERIFY", "1")       # (58): the verification is OFF by default now (an instrument, 3.7 s per episode)
    import logging

    card, tensors, _other = _card_with_layers()
    ops = FakeOps(card)
    df = DF.DenseFree(ops)
    df.release(tensors, episode=3)
    d2h = card.d2h
    with caplog.at_level(logging.INFO):
        df.reload()
    assert card.d2h == d2h and not [r for r in caplog.records if " VERIFY " in r.getMessage()]      # no reads on the ops: nothing verified, nothing read

    class Verifying(FakeOps):
        bad = ()

        def readback(self, t):
            return ("back", t.name, t.nb)

        def differ(self, got, want):
            assert got[1] == want[1]
            return 5 if got[1] in self.bad else 0

    for bad, word in (((), "differ=0"), ((sorted(tensors)[1],), "differ=1")):
        card, tensors, _other = _card_with_layers()
        ops = Verifying(card)
        ops.bad = tuple(tensors[k].name for k in bad)
        df = DF.DenseFree(ops)
        rep = df.release(tensors, episode=4)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            df.reload()
        line = [r for r in caplog.records if " VERIFY " in r.getMessage()]
        assert len(line) == 1 and word in line[0].getMessage() and f"tensors={rep.tensors}" in line[0].getMessage()
        assert (line[0].levelno == logging.ERROR) == bool(bad)
        if bad:
            assert f"FIRST {bad[0]} (5 of" in line[0].getMessage()
        assert df.resident                                                  # an instrument: the reload stands either way

    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_DENSE_VERIFY", "0")
    card, tensors, _other = _card_with_layers()
    df = DF.DenseFree(Verifying(card))
    df.release(tensors, episode=5)
    caplog.clear()
    with caplog.at_level(logging.INFO):
        df.reload()
    assert not [r for r in caplog.records if " VERIFY " in r.getMessage()]



def test_51_what_stays_mapped_is_read_out_and_written_back_around_the_plan(caplog):
    """formhp-pf2b-densekeep-1122 (51): the saver keeps the bytes of an extent only when it lies wholly inside a range of the plan; a stock segment is
    one extent, so the first plan with a hole maps the ranges that STAY with fresh pages. Z1B76: the routers and shared experts of the layers an
    episode gave away came back as zeros ("shared 0.0031 -> 0", every routed lane on one tier), every answer after an episode was wrong. The ranges
    that stay are read to the host BEFORE the plan goes in and written back right AFTER it -- also when the saver refuses the plan."""
    import logging

    class Keeping(FakeOps):
        def __init__(self, card):
            super().__init__(card)
            self.log = []

        def raw_backup(self, device, base, ranges):
            self.log.append(("backup", base, tuple(ranges)))
            return [(a, b - a, ("raw", base, a)) for a, b in ranges]

        def raw_restore(self, device, base, saved):
            self.log.append(("restore", base, tuple((a, n) for a, n, _b in saved)))

        def set_spans(self, base, plan):
            self.log.append(("set_spans", base, tuple(plan)))
            return super().set_spans(base, plan)

    card, tensors, other = _card_with_layers()
    for t in list(tensors.values()) + [other]:
        t.device = "cuda:0"
    ops = Keeping(card)
    df = DF.DenseFree(ops)
    with caplog.at_level(logging.INFO):
        rep = df.release(tensors, episode=7)
    assert rep.released_mib > 0
    kinds = [x[0] for x in ops.log]
    assert kinds == ["backup", "set_spans", "restore"]                    # around the plan, in this order
    keep = ops.log[0][2]
    assert keep == ops.log[1][2] and keep == tuple(DF.mapped_plan(card.size[0x10000000], df._segs[0].ranges))     # exactly the ranges that stay mapped
    assert ops.log[2][2] == tuple((a, b - a) for a, b in keep)
    off = other.off
    assert any(a <= off and off + other.nb <= b for a, b in keep), "the live neighbour's bytes are among what is written back"
    line = [r.getMessage() for r in caplog.records if " KEPT episode=7 " in r.getMessage()]
    assert len(line) == 1 and "segments=1" in line[0]
    ops.log.clear()
    df.reload()
    assert [x[0] for x in ops.log] == ["set_spans"]                       # the map back keeps every extent: nothing to write back but the tensors

    # the saver refuses the plan: the roll-back maps everything, what stayed and this segment's tensors are written back, nothing is credited
    card, tensors, other = _card_with_layers()
    for t in list(tensors.values()) + [other]:
        t.device = "cuda:0"
    ops = Keeping(card)
    card.rc = 5
    rep = DF.DenseFree(ops).release(tensors, episode=8)
    assert rep.released_mib == 0 and "set_spans rc=5" in rep.why_left
    assert [x[0] for x in ops.log] == ["backup", "set_spans", "set_spans", "restore"]
    assert all(t.refilled for t in tensors.values())


def test_114_the_reload_itself_is_no_write_since_the_mirror(monkeypatch):
    """formhp-pf2b-densemirror-1124 (114). torch's in-place restore raises the tensor's version; the next release took the mirror for stale and made it
    again -- Z1C29 / Z1C30: "DENSEFREE release ... mirror_new=2371MiB ... ms=235.0" at EVERY episode (the D2H of 2.4 GiB before the READY)."""

    class TorchLikeOps(FakeOps):
        def restore(self, t, buf):
            super().restore(t, buf)
            t._version += 1                # an in-place copy_ does that

    c, ts, _o = _card_with_layers()
    df = DF.DenseFree(TorchLikeOps(c))
    assert df.release(ts, 1).mirror_new_mib > 0
    df.reload(1)
    assert c.d2h == 4
    rep = df.release(ts, 2)
    assert c.d2h == 4 and rep.mirror_new_mib == 0          # the tensors hold their mirrors' bytes: nothing is read off the card again
    df.reload(2)
    ts["layers.2/w"]._version += 1                         # a weight really written since
    rep = df.release(ts, 3)
    assert c.d2h == 5 and rep.mirror_new_mib > 0
    df.reload(3)


# ------------------------------------------------------------------------------------------------- formhp-pf2b-mirrorarena-1126 (286)
class ArenaOps(FakeOps):
    """The fake saver with the two calls of (286): ONE block for the mirror, a backup INTO a given buffer."""

    def __init__(self, card, fail_arena=False):
        super().__init__(card)
        self.blocks, self.fail_arena, self.into = [], fail_arena, []

    def arena(self, nbytes):
        if self.fail_arena:
            return None
        import torch as _t
        from types import SimpleNamespace

        blk = SimpleNamespace(t=_t.zeros(int(nbytes), dtype=_t.uint8), pinned=True, nbytes=int(nbytes))
        self.blocks.append(blk)
        return blk

    def backup_into(self, t, buf):
        self.card.d2h += 1
        raw = buf[3] if isinstance(buf, tuple) else buf       # the tensor's own mirror again: what this fake handed out for it
        self.into.append((t.name, int(raw.numel()), int(raw.data_ptr())))
        return ("buf", t.name, t.nb, raw)


def test_286_the_mirror_is_one_block_of_exactly_its_size_and_a_rewritten_weight_reuses_its_slice(monkeypatch, caplog):
    """Z1D71, the pin census of rank 0: the mirror's 138 buffers hold 3120 MiB in 4608 MiB of blocks (torch rounds every pinned buffer
    up to a power of two: 80 MiB -> 128, 65 -> 128, 30 -> 32, 40 -> 64) -- 1.5 GiB of page-locked host memory for nothing, for the whole boot."""
    import logging

    monkeypatch.delenv(DF.MIRROR_ARENA_ENV, raising=False)
    c, ts, _o = _card_with_layers(n_layers=4, mb=6)
    ops = ArenaOps(c)
    df = DF.DenseFree(ops)
    with caplog.at_level(logging.INFO):
        df.release(ts, 1)
    assert len(ops.blocks) == 1 and ops.blocks[0].nbytes == 4 * 6 * MiB, "ONE block, exactly the tensors' bytes (6 MiB is a whole number of pages)"
    assert c.d2h == 4 and len(ops.into) == 4 and all(n == 6 * MiB for _nm, n, _p in ops.into)
    base = int(ops.blocks[0].t.data_ptr())
    assert sorted(p - base for _nm, _n, p in ops.into) == [0, 6 * MiB, 12 * MiB, 18 * MiB], "back to back, each on a page of its own start"
    assert "MIRROR: one page-locked block of 24 MiB for 4 tensor(s)" in caplog.text and df.mirror_block_mib == 24.0
    df.reload(1)
    df.release(ts, 2)
    df.reload(2)
    assert c.d2h == 4 and len(ops.blocks) == 1, "the dense weights are static: no second block, no second copy"
    ts["layers.2/w"]._version += 1                       # a weight was written since: ITS slice again, no new buffer
    slot = next(p for nm, _n, p in ops.into if nm == "w2")
    df.release(ts, 3)
    df.reload(3)
    assert c.d2h == 5 and len(ops.blocks) == 1 and ops.into[-1] == ("w2", 6 * MiB, slot)
    # a size that is no whole number of pages is rounded to its page -- never to a power of two
    c2, ts2, _o2 = _card_with_layers(n_layers=3, mb=6)
    for t in ts2.values():
        t.nb = 6 * MiB - 100
    ops2 = ArenaOps(c2)
    DF.DenseFree(ops2).release(ts2, 1)
    assert ops2.blocks[0].nbytes == 3 * 6 * MiB and all(n == 6 * MiB - 100 for _nm, n, _p in ops2.into)


def test_286_without_a_block_the_buffers_of_before(monkeypatch):
    c, ts, _o = _card_with_layers()
    ops = ArenaOps(c, fail_arena=True)                   # no mapping to be had
    df = DF.DenseFree(ops)
    df.release(ts, 1)
    df.reload(1)
    assert c.d2h == 4 and ops.blocks == [] and ops.into == [], "one buffer a tensor, as before"
    monkeypatch.setenv(DF.MIRROR_ARENA_ENV, "0")         # the switch
    c, ts, _o = _card_with_layers()
    ops = ArenaOps(c)
    DF.DenseFree(ops).release(ts, 1)
    assert c.d2h == 4 and ops.blocks == [] and ops.into == []
    monkeypatch.delenv(DF.MIRROR_ARENA_ENV)
    c, ts, _o = _card_with_layers()                      # an ops without the two calls (the fake of before): unchanged
    df = DF.DenseFree(FakeOps(c))
    df.release(ts, 1)
    df.reload(1)
    assert c.d2h == 4
    import inspect

    src = inspect.getsource(DF.TmsOps)
    assert "def arena(" in src and "PinnedBlock(int(nbytes))" in src and "def backup_into(" in src


def test_392_the_ledger_reads_its_peak_window_before_the_pages_leave_and_before_they_return(monkeypatch):
    """Device Z1E28 30.11. after an image phase: "NEAR-OOM ... CUDA free at the peak -3763 MiB ... used=36370 ... delta=+17573" -- the peak
    of what stood in the dense weights' room charged at the free VRAM read after they were back. The arena rows and the KV pages close the ledger's
    window before every map / unmap since 31.10. (formhp-pfpartial-1031); the dense weights do so now too."""
    from flliper.srt import formhp_vram_ledger as VL

    log = []

    class Logging(FakeOps):
        def set_spans(self, base, plan):
            log.append("set_spans")
            return super().set_spans(base, plan)

    monkeypatch.setattr(VL, "close_window", lambda why: log.append(f"close: {why}"))
    card, tensors, _other = _card_with_layers()
    df = DF.DenseFree(Logging(card))
    rep = df.release(tensors, episode=7)
    assert rep.released_mib > 0
    assert log[0] == "close: dense weights leave (episode 7)" and log.index("set_spans") > 0 and log.count("close: dense weights leave (episode 7)") == 1
    del log[:]
    df.reload()
    assert log[0] == "close: dense weights return (episode 7)" and "set_spans" in log[1:]
    del log[:]
    df.reload()
    assert log == [], "nothing is out: nothing is read"
    monkeypatch.setattr(VL, "close_window", lambda why: (_ for _ in ()).throw(RuntimeError("ledger broken")))
    assert df.release(tensors, episode=8).released_mib > 0, "an instrument never breaks the release"

