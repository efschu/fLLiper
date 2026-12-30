# SPDX-License-Identifier: Apache-2.0
"""formhp-bs32-1110 stage A: the code for bs32 -- every cap already carries 256 rows = 32 seats (sitze16); what blocked bs32 was

A1 the program slots of the C++ round engine: 66 -> 202 (130 in the first commit), the ranges (tail 0..79, prep 80..119, RUN 120..199, flush 200, spare 201) derive from ONE source
   (``formhp_round_loop``), the prep programs recycle their slots like the RUN's (a ladder rung must never fall out of the full round into Python);
A2 the wide self-test of the window prep per kernel BLOCK (rows 102 / 204 / 256 at 256 rows and top-10; a failure lowers the bound to the largest passed BLOCK);
A3 the big graph pool PER RUNG of the ladder above 8 (tag ``seat_graphs_big<size>``): the Hauptverteiler (``formhp_vram_haus.GraphAccount``) decides which rung is mapped by the seats that
   live (9 seats -> rung 10 only; sinking releases the rungs above at once, MiB through seat_return / redistribute); formhp_seats only executes; each rung is paused DIRECTLY after its capture;
A4 the boot's warm phases for EVERY bs 1..cap (Weg a: the keys carry the real batch size, no live learning round after READY);
A5 the V100 ladder at 32 seats: 71 graphs, every one under the CUDA graph (``window_class`` never eager), all within the cap;
A6 the acceptance script derives its ladder from ``seat_ladder`` (no literal).
C++ changed: ``formhp_csrc/formhp_round_loop.h`` (FORMHP_RL_MAX_PROGRAMS) -> the JIT build of the round-loop library is needed (named in the report).
CPU only.
"""

from __future__ import annotations

import ast
import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import pytest  # noqa: E402

torch = pytest.importorskip("torch")

from flliper.srt import formhp_cxxwarm as cw  # noqa: E402
from flliper.srt import formhp_rows as fr  # noqa: E402
from flliper.srt import formhp_seats as FS  # noqa: E402
from flliper.srt.layers.moe import formhp_window_prep as wp  # noqa: E402
from flliper.srt.speculative import formhp_cxx_tail as ct  # noqa: E402
from flliper.srt.speculative import formhp_df_full as dff  # noqa: E402
from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

SRT = os.path.join(os.path.dirname(os.path.abspath(rl.__file__)), "..")
MIB = 1 << 20


def _read(*parts):
    with open(os.path.join(SRT, *parts), encoding="utf-8") as f:
        return f.read()


# ================================================================================================================================== A1 program slots
def test_a1_program_ranges_are_disjoint_one_source_and_hold_the_ladder():
    every_bs = range(1, 33)      # the keys carry the REAL batch size: every bs of 32 seats has its keys
    # contiguous, disjoint, in order: tail | prep | RUN | flush | spare
    assert rl.TAIL_PID_BEGIN == 0 and rl.PREP_PID_BEGIN == rl.TAIL_PID_END and rl.RUN_PID_BEGIN == rl.PREP_PID_END
    assert rl.COMMIT_FLUSH_PID == rl.RUN_PID_END and rl.SPARE_PID == rl.COMMIT_FLUSH_PID + 1 and rl.MAX_PROGRAMS == rl.SPARE_PID + 1 == 202
    assert (rl.TAIL_PID_END, rl.PREP_PID_END, rl.RUN_PID_END, rl.COMMIT_FLUSH_PID) == (80, 120, 200, 200)
    # the stages read THE source (no literal of their own)
    assert ct.TAIL_PID_END == rl.TAIL_PID_END and (dff.PREP_PID_BEGIN, dff.PREP_PID_END) == (rl.PREP_PID_BEGIN, rl.PREP_PID_END)
    assert (dfr.RUN_PID_BEGIN, dfr.RUN_PID_END) == (rl.RUN_PID_BEGIN, rl.RUN_PID_END)
    # every bs 1..32 gets a prep key, (narrow, narrow + selective accept) two tail keys and a RUN key per (prep, tail) pair without a single recycle
    n = len(every_bs)
    assert dff.PREP_PID_END - dff.PREP_PID_BEGIN >= n
    assert ct.TAIL_PID_END - rl.TAIL_PID_BEGIN >= 2 * n
    assert dfr.RUN_PID_END - dfr.RUN_PID_BEGIN >= 2 * n
    # the flush command and the spare are inside the engine's table
    assert rl.COMMIT_FLUSH_PID < rl.MAX_PROGRAMS and rl.SPARE_PID < rl.MAX_PROGRAMS


def test_a1_the_cxx_header_and_the_python_mirror_agree():
    h = _read("layers", "moe", "formhp_csrc", "formhp_round_loop.h")
    m = re.search(r"#define\s+FORMHP_RL_MAX_PROGRAMS\s+(\d+)", h)
    assert m and int(m.group(1)) == rl.MAX_PROGRAMS


def test_a1_no_stage_keeps_a_literal_range():
    for fname, needle in (("formhp_cxx_tail.py", "TAIL_PID_END = rl.TAIL_PID_END"),
                          ("formhp_df_full.py", "PREP_PID_BEGIN, PREP_PID_END = rl.PREP_PID_BEGIN, rl.PREP_PID_END"),
                          ("formhp_df_run.py", "RUN_PID_BEGIN, RUN_PID_END = rl.RUN_PID_BEGIN, rl.RUN_PID_END")):
        src = _read("speculative", fname)
        assert needle in src, fname
        tree = ast.parse(src)
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id.endswith("_PID_END") for t in node.targets):
                assert not any(isinstance(c, ast.Constant) and isinstance(c.value, int) for c in ast.walk(node.value)), (fname, ast.dump(node))


def _entry(state, stamp=0, pid=-1, key=None):
    e = dff.Entry(key or ("prep", stamp))
    e.state, e.stamp, e.pid = state, stamp, pid
    return e


def _dff():
    return dff.DfFull(types.SimpleNamespace(), lambda: None)


def test_a1_prep_slots_recycle_like_the_run_and_never_take_a_checking_key():
    d = _dff()
    n = dff.PREP_PID_END - dff.PREP_PID_BEGIN
    es = []
    for i in range(n):                      # fill the range: fresh slots first
        e = _entry("checking", key=("k", i))
        d.entries[e.key] = e
        e.pid = d._take_pid(e)
        assert e.pid == dff.PREP_PID_BEGIN + i
        es.append(e)
    extra = _entry("checking", key=("k", "x"))
    d.entries[extra.key] = extra
    assert d._take_pid(extra) == -1         # every key still checks: no slot is taken from a check (named by the caller: "no program slot")
    es[3].state = "pass"                    # the passed key's prep program is only run by its check rounds: its slot is free now
    es[7].state = "dead"
    old3, old7 = es[3].pid, es[7].pid
    pid = d._take_pid(extra)
    assert pid == old3 and es[3].pid == -1 and es[3].state == "pass"   # the LEAST recently recorded passed/dead one gives its slot up, keeps its state
    assert d.counts["slot_recycled"] == 1
    extra2 = _entry("checking", key=("k", "y"))
    d.entries[extra2.key] = extra2
    assert d._take_pid(extra2) == old7  # the next one
    assert d._take_pid(_entry("checking", key=("k", "z"))) == -1


def test_a1_a_prep_key_for_every_bs_needs_no_recycle():
    d = _dff()
    for i, b in enumerate(range(1, 33)):
        e = _entry("checking", key=("prep", b))
        d.entries[e.key] = e
        assert d._take_pid(e) >= 0
    assert d.counts.get("slot_recycled", 0) == 0


def test_a1_the_recorder_uses_the_recycling_not_the_old_kill():
    src = _read("speculative", "formhp_df_full.py")
    assert "pid = self._take_pid(e)" in src and "self._pid >= PREP_PID_END:" not in src


# ================================================================================================================================== A2 wide self-test per BLOCK
def test_a2_one_test_row_count_per_kernel_block():
    assert wp.wide_stages(top_k=10, max_rows=256, max_lookups=4096) == ((1024, 102), (2048, 204), (4096, 256))
    assert wp.wide_stages(top_k=10, max_rows=128, max_lookups=4096) == ((1024, 102), (2048, 128))
    assert wp.wide_stages(top_k=10, max_rows=64, max_lookups=4096) == ((1024, 64),)
    assert wp.wide_stages(top_k=10, max_rows=48, max_lookups=4096) == ()
    assert wp.wide_stages(top_k=16, max_rows=256, max_lookups=4096) == ((1024, 64), (2048, 128), (4096, 256))
    assert wp.wide_stages(top_k=10, max_rows=256, max_lookups=1024) == ((1024, 102),)
    for block, rows in wp.wide_stages(top_k=10, max_rows=256, max_lookups=4096):    # each row count lands IN its own BLOCK
        assert wp._next_pow2(rows * 10) == block


def test_a2_a_failure_lowers_the_bound_to_the_largest_passed_block(monkeypatch):
    def fake(fail_rows):
        def st(prep, **k):
            if k["rows"][0] in fail_rows:
                return False, f"differs at rows={k['rows'][0]}"
            return True, "ok"
        return st

    kw = dict(experts=64, top_k=10, max_rows=256, device="cpu")
    for fail, want in (((256,), 2048), ((204, 256), 1024), ((102, 204, 256), 1024), ((), 4096)):
        monkeypatch.setattr(wp, "selftest", fake(fail))
        prep = wp.WindowPrep(64, "cpu")
        ok, why = wp.wide_selftest(prep, **kw)
        assert (ok is True) == (not fail) and prep.max_lookups == want, (fail, prep.max_lookups, why)
        if fail:
            assert "BLOCK" in why and "rows=" in why


# ================================================================================================================================== A3 graph rungs (Hauptverteiler decides, seats execute)
from flliper.srt import formhp_vram_haus as H  # noqa: E402
from test_formhp_seats_dyn_1109 import FakeOps, Fence, SyncExecutor, _alloc, _zp  # noqa: E402,F401

RUNGS = [b for b in fr.seat_ladder(32) if b > 8]      # 10, 12, 16, 20, 24, 28, 32
RUNG_MIB = {10: 150, 12: 180, 16: 240, 20: 300, 24: 360, 28: 420, 32: 480}


class Saver:
    """A fake torch_memory_saver adapter that knows the mapped bytes per tag (peak = the boot's high-water mark)."""

    def __init__(self):
        self.calls, self.mapped, self.peak, self.size = [], {}, 0, {}

    def alloc(self, tag, n):
        self.mapped[tag] = self.mapped.get(tag, 0) + n
        self.size[tag] = max(self.size.get(tag, 0), self.mapped[tag])
        self.peak = max(self.peak, sum(self.mapped.values()))

    def tag_bytes(self, tag):
        return self.size.get(tag, 0)

    def pause(self, tag):
        self.calls.append(("pause", tag))
        self.mapped[tag] = 0

    def resume(self, tag):
        self.calls.append(("resume", tag))
        self.mapped[tag] = self.size[tag]
        self.peak = max(self.peak, sum(self.mapped.values()))


@pytest.fixture(autouse=True)
def _clean_seats():
    FS.reset_for_tests()
    yield
    FS.reset_for_tests()


def _captured(sv, rungs=RUNGS):
    """The boot: every rung captured (largest first) and paused after its capture, as the backend drives it."""
    for size in sorted(rungs, reverse=True):
        FS.pause_big_rungs_above(size)
        sv.alloc(FS.rung_tag(size), RUNG_MIB[size] * MIB)
        FS.register_big_rung(sv, size)
    FS.finish_big_capture()
    return FS.big_pool()


class StubBoss:
    """The Hauptverteiler's graph plans, as the real instance answers them (unbound methods on a stub that has the ledger hooks)."""

    def __init__(self):
        self.asks, self.returns, self.redis, self.plans, self.lines = [], [], [], [], []
        self.counters = {}

    def _count(self, k, n=1):
        self.counters[k] = self.counters.get(k, 0) + n

    def _boss_line(self, ev, what, *a):
        self.lines.append((ev, what))

    def brief(self):
        return "-"

    def graph_plan_map(self, n, why=""):
        out = H.Hauptverteiler.graph_plan_map(self, n, why)
        self.plans.append(("map", n, out))
        return out

    def graph_plan_release(self, n, why=""):
        out = H.Hauptverteiler.graph_plan_release(self, n, why)
        self.plans.append(("release", n, out))
        return out

    def seat_book(self, ask):
        self.asks.append(ask)
        return H.SeatGrant(True, ask.n_want, 0.0, 0.0, 0.0, "test", "free")

    def seat_return(self, n_after, why, mib=None):
        self.returns.append((n_after, why, dict(mib or {})))

    def seat_release(self, ask):
        # 7xc5 merge (bs32 x seatcompact @512e12500): the release decision lives in the Hauptverteiler (BOSS.seat_release); the runtime has no rule of its own, so this stub
        # answers like the "frei" rule: keep the pairs the live seats need, nothing to compact
        return H.SeatRelease(target_pairs=int(ask.need_pairs), compact=False, why="stub: release down to the live seats", rule="frei")

    def redistribute(self, cards, why, returned_mib=None):
        self.redis.append((list(cards), why, dict(returned_mib or {})))
        return {}

    def note_seat_life(self, s):
        pass


def _runtime(boss, cap=32):
    zp = _zp(cap=cap)
    log = []
    alloc = _alloc(size=220, hot=zp.a_cap)
    ex = SyncExecutor()

    class BigOps(FakeOps):
        def apply_big(self, job):
            bp = FS.big_pool()
            return bp.execute(job.graph_map, job.graph_release, take_owed=(job.kind == "unmap"), live=job.seats) if bp is not None else 0

    ops = BigOps(log)
    ops.alloc, ops.zp = alloc, zp
    rt = FS.SeatRuntime(zp, alloc, FS.SeatMapper(ops, lambda: ex, notify=lambda k: None), per_pair_mib={0: 220.0}, boss=boss, fence=lambda: Fence(log))
    FS.install(rt)
    return rt, log


def test_a3_one_tag_per_rung_above_the_small_pool(monkeypatch):
    import flliper.srt.server_args as sa

    ladder = list(fr.seat_ladder(32))
    monkeypatch.setattr("flliper.srt.runtime_context.get_server_args", lambda: types.SimpleNamespace(cuda_graph_bs_decode=ladder, max_running_requests=32, enable_memory_saver=True))
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_PDFLIP_GROUP", "D")
    FS.reset_for_tests()
    assert FS.big_pool_on() is True
    assert FS.graph_tag_for(8, True) is None and FS.graph_tag_for(1, True) is None
    tags = [FS.graph_tag_for(r, True) for r in RUNGS]
    assert tags == [f"seat_graphs_big{r}" for r in RUNGS] and len(set(tags)) == len(RUNGS) == 7     # every rung its own tag, nothing shared
    assert FS.graph_tag_for(20, False) is None            # prefill sizes are tokens, not bs
    # every rung its own private capture pool (a tag never shares a pool)
    dm = types.SimpleNamespace(graph_pool_handle=lambda: object())
    assert FS.big_pool_handle(dm, ("t", tags[0])) is not FS.big_pool_handle(dm, ("t", tags[1]))


def test_a3_the_account_names_the_rungs_the_seats_reach():
    acc = H.GraphAccount()
    for r in RUNGS:
        acc.register(r, 8)
    assert acc.needed(8) == [] and acc.needed(9) == [10] and acc.needed(10) == [10] and acc.needed(11) == [10, 12] and acc.needed(12) == [10, 12]
    assert acc.needed(16) == [10, 12, 16] and acc.needed(17) == [10, 12, 16, 20] and acc.needed(32) == RUNGS
    assert [acc.rung_for(b) for b in (1, 8, 9, 10, 11, 13, 17, 32, 33)] == [None, None, 10, 10, 12, 16, 20, 32, None]


def test_b_the_draft_runners_share_the_decode_rung_account_option_b():
    """formhp-verein-1111 Option B (uebergabe-bs32-1111 §5), refined by the review: the Draft / Draft-Verify runners capture BY BS like the decode
    ladder, so the FullCudaGraphBackend gives their graphs the same rung tags (one tag per bs, paused when the seats sink). Membership is decided by isinstance against DecodeCudaGraphRunner (every draft runner inherits it), NOT by a name prefix: a class merely NAMED like a decode runner gets no rung tag, a subclass with any other name gets one.
    The Prefill runner stays outside -- its size is tokens."""
    from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner
    from flliper.srt.model_executor.runner_backend.full_cuda_graph_backend import FullCudaGraphBackend

    def bk(name, bases):
        # stand-in instances: the backend reads the runner's CLASS and two attributes; __init__ is overridden so no real runner is built
        cls = type(name, bases, {"__init__": lambda self: None})
        inst = cls()
        inst.device_module = None
        inst.model_runner = types.SimpleNamespace(tp_group=None, spec_solo_rank_local_graphs=False)
        return FullCudaGraphBackend(inst)

    tagged = ["DecodeCudaGraphRunner", "EAGLEDraftCudaGraphRunner", "EAGLEDraftExtendCudaGraphRunner",
              "MultiLayerEagleDraftExtendCudaGraphRunner", "MultiLayerEagleMultiStepDraftExtendCudaGraphRunner",
              "FrozenKVMTPCudaGraphRunner"]
    assert all(bk(n, (DecodeCudaGraphRunner,))._seat_decode_runner for n in tagged), [n for n in tagged if not bk(n, (DecodeCudaGraphRunner,))._seat_decode_runner]
    # a subclass with an ARBITRARY name still joins the rung account (the hierarchy decides, not the name)
    assert bk("VerifyAnythingRunner", (DecodeCudaGraphRunner,))._seat_decode_runner is True
    # a class whose NAME starts with "Decode" but that does NOT inherit the base gets NO rung tag -- what the old name-prefix check got wrong
    assert bk("DecodingWrapperRunner", ())._seat_decode_runner is False
    assert bk("PrefillCudaGraphRunner", ())._seat_decode_runner is False


def test_b_one_owner_boot_line_per_graph_and_one_sum_per_session(caplog, monkeypatch):
    """formhp-qmvram-verein-1111: ONE boot line per runner per capture names the bytes owner (FORMHP-GRAPH-OWNER runner=... decode_base=... seat_rung_pool=... size=... tag=... free_*_mib=... delta_mib=...),
    and the end of the runner's capture session adds FORMHP-GRAPH-OWNER-SUM. Without CUDA every free field reads n/a."""
    import collections
    import contextlib
    import logging as _log

    import flliper.srt.model_executor.runner_backend.full_cuda_graph_backend as fgb
    from flliper.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

    monkeypatch.setattr(fgb.torch.cuda, "is_available", lambda: False)     # the CPU box: no CUDA, fields must read n/a

    class _StubCUDAGraph:                                                  # torch.cuda.CUDAGraph needs a CUDA context to exist; a plain stand-in is enough here
        def __init__(self, keep_graph=False):
            self.keep_graph = keep_graph

    monkeypatch.setattr(fgb.torch.cuda, "CUDAGraph", _StubCUDAGraph)

    def _stub_graph(*, cuda_graph, pool, stream, **kw):
        @contextlib.contextmanager
        def _cm():
            yield
        return _cm()

    class stub_decode_runner(DecodeCudaGraphRunner):     # inherits the base -> decode_base=True, whatever the name
        def __init__(self):
            self.device_module = types.SimpleNamespace(graph=_stub_graph, synchronize=lambda: None, graph_pool_handle=lambda: object())
            self.model_runner = types.SimpleNamespace(tp_group=None, spec_solo_rank_local_graphs=False)

    bk = fgb.FullCudaGraphBackend(stub_decode_runner())
    shape = collections.namedtuple("Shape", "size")(12)     # hashable like a real ShapeKey (the backend keys its graphs by it)
    with caplog.at_level(_log.INFO, logger=fgb.logger.name):
        with bk.capture_session(stream=None):
            bk.capture_one(shape, lambda: "out")
    msgs = list(caplog.messages)
    owner = [m for m in msgs if m.startswith("FORMHP-GRAPH-OWNER ")]
    sums = [m for m in msgs if m.startswith("FORMHP-GRAPH-OWNER-SUM ")]
    assert len(owner) == 1 and len(sums) == 1, msgs
    line = owner[0]
    assert "runner=stub_decode_runner" in line and "decode_base=True" in line and "seat_rung_pool=" in line
    assert "size=12" in line and "tag=" in line
    assert "free_before_mib=n/a" in line and "free_after_mib=n/a" in line and "delta_mib=n/a" in line
    assert sums[0].startswith("FORMHP-GRAPH-OWNER-SUM runner=stub_decode_runner graphs=1")
    assert "delta_mib_sum=n/a" in sums[0]                 # nothing measurable without CUDA -> the sum reads n/a too


def test_a3_nine_live_seats_map_only_the_rungs_up_to_nine():
    sv = Saver()
    bp = _captured(sv)
    assert all(r.state == "paused" for r in bp.rungs.values()) and H.GRAPHS.mapped_rungs() == 0
    boss = StubBoss()
    sizes, mib = boss.graph_plan_map(10)                 # 9 seats are carried by 5 pairs = 10 seats: the rung 10 is the bucket of bs 9 / 10
    assert sizes == (10,) and mib == RUNG_MIB[10]
    sv.calls.clear()
    bp.execute(sizes)
    assert sv.calls == [("resume", "seat_graphs_big10")] and H.GRAPHS.mapped_rungs() == 1 and H.GRAPHS.mapped_mib() == RUNG_MIB[10]
    assert boss.graph_plan_map(10)[0] == ()              # already mapped: nothing again
    assert boss.counters["graph_plan_map"] == 2 and boss.lines[0][0] == "graph_map"       # the event is on the ledger


def test_a3_sinking_12_to_9_gives_the_rungs_above_back_through_the_ledger():
    sv = Saver()
    bp = _captured(sv)
    boss = StubBoss()
    rt, log = _runtime(boss, cap=16)
    FS.install_big_pool(bp)
    rt.engage(0)
    rt.tick(0)
    boss.asks.clear()
    boss.plans.clear()
    rt.want(12)
    rt.tick(12)
    assert rt.granted == 12 and H.GRAPHS.mapped_rungs() == 2 and bp.rung(10).mapped() and bp.rung(12).mapped() and not bp.rung(16).mapped()
    # the rungs ride on the seat ask: the Hauptverteiler books them with the pairs (220 MiB per pair; 150 + 180 = 330 is no multiple of 220, so the remainder proves it)
    assert round(boss.asks[-1].mib[0] % 220.0, 3) == (RUNG_MIB[10] + RUNG_MIB[12]) % 220.0
    sv.calls.clear()
    boss.returns.clear()
    for _ in range(3):
        rt.note_request_end()
    rt.tick(9)
    rt.tick(9)
    assert rt.granted <= 10
    assert ("pause", "seat_graphs_big12") in sv.calls and ("pause", "seat_graphs_big10") not in sv.calls and bp.rung(10).mapped() and not bp.rung(12).mapped()
    rel = [pl for pl in boss.plans if pl[0] == "release"][-1]
    assert rel[2][0] == (12,) and rel[2][1] == RUNG_MIB[12]
    back = boss.returns[-1][2]
    assert back[0] >= RUNG_MIB[12]                     # the rung's MiB went back to the Hauptverteiler (seat_return) ...
    assert boss.redis and boss.redis[-1][2][0] >= RUNG_MIB[12]   # ... and out to the experts (redistribute)
    eff = rt.effect()
    assert eff["graph_mapped_mib"] == RUNG_MIB[10] and eff["graph_rungs_mapped"] == 1.0


def test_a3_seats_map_nothing_without_the_hauptverteilers_plan():
    sv = Saver()
    bp = _captured(sv)
    sv.calls.clear()
    assert bp.execute() == 0 and bp.execute((), ()) == 0 and sv.calls == []          # no plan, no map
    assert all(r.state == "paused" for r in bp.rungs.values())
    # a job without a plan maps nothing, whatever its seat count
    boss = StubBoss()
    rt, log = _runtime(boss, cap=16)
    FS.install_big_pool(bp)
    rt.engage(0)
    rt.tick(0)
    job = FS.Job("map", [], 16)
    assert job.graph_map == () and job.graph_release == ()
    assert bp.execute(job.graph_map, job.graph_release, live=job.seats) == 0 and sv.calls == []
    # the executors carry no threshold of their own (the decision is one place): no ``needs`` / ``small`` / ``apply(seats)`` on the executor classes
    for cls in (FS.BigPool, FS.BigPools):
        assert not hasattr(cls, "needs") and not hasattr(cls, "apply") and not hasattr(cls, "tier_for")


def test_a3_the_guard_asks_the_rung_of_the_bucket(monkeypatch):
    monkeypatch.setattr(FS, "_posts_zones_lines", lambda *a, **k: None)   # formhp-sitze2-1111 row-guard: the posts / row guard read the real runtime's mapper and states; this test pins the RUNG answer only
    monkeypatch.setattr(FS, "_row_guard", lambda *a, **k: None)
    sv = Saver()
    bp = _captured(sv)
    bp.execute((10, 12))
    rt = types.SimpleNamespace(engaged=True, granted=32, mapped_pairs=16, zp=types.SimpleNamespace(pairs=16))
    FS.install(rt)
    FS.guard(None, types.SimpleNamespace(reqs=list(range(12))))   # a 12-request batch replays rung 12: mapped
    FS.guard(None, types.SimpleNamespace(reqs=list(range(8))))
    with pytest.raises(FS.SeatOverrun, match="seat_graphs_big16"):
        FS.guard(None, types.SimpleNamespace(reqs=list(range(13))))     # bs 13 replays rung 16: paused, no replay
    bp.execute((16,))
    FS.guard(None, types.SimpleNamespace(reqs=list(range(13))))


def test_a3_each_rung_is_paused_directly_after_its_capture_the_boot_peak_is_the_max_not_the_sum():
    sv = Saver()
    for size in sorted(RUNGS, reverse=True):
        FS.pause_big_rungs_above(size)                           # the backend's call before the shape's capture
        FS.register_big_rung(sv, size)
        sv.alloc(FS.rung_tag(size), RUNG_MIB[size] * MIB)
    FS.finish_big_capture()                                      # the end of the capture session
    assert sv.peak == (RUNG_MIB[32] + 0) * MIB                   # the biggest rung at its capture (the others already paused), never the sum
    assert sv.peak < sum(RUNG_MIB.values()) * MIB
    assert sv.calls[0] == ("pause", "seat_graphs_big32")         # the largest rung was paused before the next one was captured
    assert all(r.state == "paused" for r in FS.big_pool().rungs.values())


def test_a3_the_release_of_a_capture_pause_reaches_the_boss_once_at_the_first_unmap_job():
    sv = Saver()
    bp = _captured(sv)
    total = sum(RUNG_MIB.values()) * MIB
    assert bp.rung(32).owed == RUNG_MIB[32] * MIB
    assert bp.execute(take_owed=False) == 0                      # a map job does not take it
    assert bp.execute(take_owed=True) == -total                  # the engage's UNMAP job: the capture pauses' bytes go back to the Hauptverteiler
    assert bp.execute(take_owed=True) == 0 and bp.rung(32).owed == 0   # once


def test_a3_the_lines_and_the_effect_carry_rung_and_live(caplog):
    import logging

    sv = Saver()
    bp = _captured(sv)
    with caplog.at_level(logging.INFO, logger=FS.logger.name):
        bp.execute((10, 12), live=12)
        bp.execute((), (12,), live=10)
    msgs = [m for m in caplog.messages if "BIGPOOL ev=" in m]
    assert any("ev=resume rung=12 " in m and "live=12" in m for m in msgs)
    assert any("ev=pause rung=12 " in m and "live=10" in m for m in msgs)
    src = _read("formhp_seats.py")
    assert '"graph_mapped_mib"' in src and '"graph_live_seats"' in src and '"seats-bigpool"' in src


def test_a3_the_backend_registers_the_rung_pauses_above_and_finishes_the_session():
    src = _read("model_executor", "runner_backend", "full_cuda_graph_backend.py")
    fns = {n.name: ast.unparse(n) for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef)}
    assert "register_big_rung(" in fns["capture_one"] and "pause_big_rungs_above(shape_key.size)" in fns["capture_one"]
    assert "finish_big_capture()" in fns["capture_session"]
    assert fns["capture_one"].index("pause_big_rungs_above") < fns["capture_one"].index("capture_graph_ctx(")


def test_a3_a_single_bigpool_is_still_installable_the_old_seam():
    sv = Saver()
    sv.alloc(FS.BIG_TAG, 1500 * MIB)
    FS.install_big_pool(FS.BigPool(sv, size=10))
    bp = FS.big_pool()
    assert isinstance(bp, FS.BigPools) and bp.execute((), (10,)) == -1500 * MIB and bp.execute((10,)) == 1500 * MIB


# ================================================================================================================================== (a) warm phases for every bs
def test_a4_the_warm_phases_run_every_bs_up_to_the_seat_count():
    assert cw.warm_bs(32) == tuple(range(1, 33)) and cw.warm_bs(8) == tuple(range(1, 9)) and cw.warm_bs(6) == tuple(range(1, 7)) and cw.warm_bs(1) == (1,)
    ph = cw.plan(32, 2048, 8, 16384)
    greedy = [p.bs for p in ph if p.name.startswith("greedy-bs")]
    assert greedy == list(range(1, 33))                      # no live learning round after READY: the in-between sizes (9, 11, 13 ...) are warmed too
    assert [p.bs for p in cw.plan(6, 2048, 8, 16384) if p.name.startswith("greedy-bs")] == [1, 2, 3, 4, 5, 6]


def _status(bs_list, extra_tail=()):
    tail = {}
    prep = {}
    for bs in bs_list:
        tail[f"bs{bs}/track=True/interval=256/narrow"] = "armed"
        tail[f"bs{bs}/track=True/interval=256/narrow/sampling=selacc"] = "armed"
        prep[f"bs{bs}/block8/g"] = "pass"
    for k, s in extra_tail:
        tail[k] = s
    return {"tail": tail, "prep": prep, "chain": "armed", "tail_bs_armed": list(bs_list), "prep_bs_pass": list(bs_list), "run_rounds": 9}


def test_a4_the_verdict_demands_every_bs():
    every = list(range(1, 33))
    assert cw.verdict(_status(every), 32) == []
    miss = cw.verdict(_status([b for b in every if b != 13]), 32)
    assert ("tail:bs13", "no armed key") in miss and ("prep:bs13", "no passed key") in miss      # an in-between size is demanded too
    miss2 = cw.verdict(_status([b for b in every if b != 20]), 32)
    assert ("tail:bs20", "no armed key") in miss2


def test_a4_a_warm_key_of_any_bs_gets_its_catchup_phases():
    base = cw.plan(32, 2048, 8, 16384)
    extra = cw.catchup_phases(base, [("tail", "bs11/track=True/interval=256/narrow")], 1)
    assert extra and all(p.bs == 11 for p in extra)


# ================================================================================================================================== A5 V100 ladder at 32 seats
def test_a5_the_v100_ladder_of_32_seats_has_71_graphs_all_within_the_cap():
    lad = fr.decode_ladder(32, 8)
    assert len(lad) == 71
    assert lad[:64] == tuple(range(1, 65)) and lad[64:] == (80, 96, 128, 160, 192, 224, 256)
    assert max(lad) == fr.DOOR_ADAPTER_MAX_ROWS == 256
    sa = types.SimpleNamespace(max_running_requests=32, speculative_algorithm="DFLASH", speculative_num_draft_tokens=8, cuda_graph_bs_decode=list(fr.seat_ladder(32)))
    assert fr.ladder_for_seats(sa) == lad
    # every host window (rung x 8 rows) is itself a rung: a padded batch lands ON a graph
    assert all(b * 8 in lad for b in fr.seat_ladder(32))
    from flliper.srt.layers.moe import formhp_v100_host as vh

    assert vh.MAX_DECODE_BUCKET == 256 and max(lad) <= vh.MAX_DECODE_BUCKET


def test_a5_the_v100_never_runs_eager_for_any_row_count_up_to_the_cap():
    lad = fr.decode_ladder(32, 8)
    mdr = max(lad)
    for rows in range(1, 2049):          # every row count of a launch: a decode window (a rung) or a prefill window, never eager
        assert fr.window_class(rows, 1, mdr, lad) in ("decode", "prefill"), rows


# ================================================================================================================================== A6 acceptance script
def test_a6_the_check_script_derives_its_ladder_no_literal():
    p = "/srv/flliper/work/check_bs32_boot_1110.sh"
    if not os.path.isfile(p):
        pytest.skip("check script not in this tree (desk file)")
    s = open(p, encoding="utf-8").read()
    assert "seat_ladder" in s and "decode_ladder" in s and 'EXPECTED_LIST="$LADDER"' in s
    assert 'EXPECTED_LIST="[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]"' not in s
    assert "max_running_requests=16" not in s and "-le 128" not in s
