"""formhp-pf2b-pipeline-1123 (76) -- the stage cards' pipeline, taken over for the PIECE.


Z1C01 (f116097c57), 38 069 tokens in 26.2 s: the 5090 20.9 s, then the stage cards and the collect ~5.3 s -- since (54) the 5090 computes
a whole forward as ONE piece before the first hand-over, and a forward is at most the scheduler's 16 384 rows: one piece a forward, nothing else in flight.
What exists: _PassRunner.execute hands every block to the next card and collects one behind, the stage cards queue their GOs, the links are device-ordered.

(1) a pass of the READY episode carries up to ``pieces`` pieces (default: the stage cards), in whole blocks; the request's rest beyond the scheduler's cap only
    where that pass cannot fall to today's path (the forced test's track skip); never before a stage pass of the episode ran;
(2) the pass's blocks as pieces of at most 16 384 rows; one piece = the form of (54);
(3) the order: piece k layer by layer, its blocks handed over (one collect behind, across the pieces), then piece k + 1 -- the same streams as block by block;
(4) the hand-over's device ops on a stream of their own: entered after the compute stream's work, the piece's tensors recorded on it, joined at the end
    (and at an abort).
"""
from __future__ import annotations

import contextlib
import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402

from flliper.srt import formhp_pf2b_exec as EX  # noqa: E402
from flliper.srt import formhp_pf2b_hostroom as HR  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (HR.WIDE_ENV, HR.WHOLE_ENV, HR.PIECE_ENV, HR.PIECES_ENV, "FLLIPER_FORMHP_PF2B_LAYERWISE", "FLLIPER_FORMHP_PF2B_HANDOVER_STREAM"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_PLE_LAYERS", "")
    HR.reset_for_tests()
    yield
    HR.reset_for_tests()


def _ready():
    HR.episode_ready(1, 2048, layerbound=True)
    with HR.block_scope():
        assert HR.note_block(2048, 0, 714 * MIB, 600 * MIB, 1)


def test_1_a_pass_carries_as_many_pieces_as_the_episode_has_cards(monkeypatch):
    # (125) DEFAULT = the episode's cards. (77) had made it one piece after Z1C02 (the first forward wider than the scheduler's cap ran out
    # of memory at its END and its abort fell to today's path); (86) / (90) / (119) / (121) closed that, 15 device requests answered right
    monkeypatch.delenv(HR.PIECES_ENV, raising=False)
    assert HR.piece_rows() == 16384 and HR.pass_pieces(3) == 3 and HR.pass_pieces(5) == 5 and HR.pass_pieces(0) == 1
    monkeypatch.setenv(HR.PIECES_ENV, "1")
    assert HR.pass_pieces(3) == 1 and HR.pass_pieces(5) == 1                   # the switch: one piece a pass
    monkeypatch.setenv(HR.PIECES_ENV, "cards")
    assert HR.pass_pieces(3) == 3 and HR.pass_pieces(5) == 5 and HR.pass_pieces(0) == 1
    monkeypatch.setenv(HR.PIECES_ENV, "x")
    assert HR.pass_pieces(3) == 3                                              # unreadable: the default
    monkeypatch.delenv(HR.PIECES_ENV)
    _ready()
    f = HR.episode_pass_rows
    assert f(4992, 100000, 16384, True) == 16384                               # one piece (before a stage pass of the episode ran): the cap, as (55)
    assert f(4992, 100000, 16384, True, pieces=3) == 49152                     # n, n + 1, n + 2 in ONE forward
    assert f(4992, 100000, 16384, True, pieces=5) == 81920                     # five cards: five pieces = the GO manifest's 40 blocks
    assert f(4992, 200000, 16384, True, pieces=8) == 8 * 16384 == 131072       # eight pieces
    assert f(4992, 400000, 16384, True, pieces=20) == HR.GO_BLOCKS_MAX * 2048 == 262144   # never more blocks than a GO carries ((339): 128)
    # the request's rest beyond the cap: the forced test (track skip) takes it; a natural episode leaves less than a block for today's path
    assert f(4992, 38069, 16384, True, pieces=3, rest_ok=True) == 38069
    assert f(4992, 38069, 16384, True, pieces=3, rest_ok=False) == 36864 and 38069 - 36864 < 2048
    assert f(4992, 20000, 16384, True, pieces=3, rest_ok=False) == 18432
    assert f(4992, 36864, 16384, True, pieces=3, rest_ok=False) == 34816       # a rest of whole blocks: one block stays (the last pass is today's path's)
    assert f(4992, 15000, 16384, True, pieces=3) == 4992                       # (126) the rest within the cap is today's pass: its decided width
    HR._EP["tail"] = 0
    assert f(4992, 15000, 16384, True, pieces=3, rest_ok=True) == 15000        # the forced test's track skip: a stage pass takes the rest
    assert f(4992, 100000, 16384, False, pieces=3) == 4096                     # not alone: the decided width in whole blocks
    monkeypatch.setenv(HR.PIECE_ENV, "0")
    assert f(4992, 100000, 16384, True, pieces=3) == 16384                     # no pieces: the form of (54)
    monkeypatch.setenv(HR.PIECE_ENV, "8192")
    assert f(4992, 100000, 16384, True, pieces=3) == 24576
    monkeypatch.setenv(HR.PIECES_ENV, "2")
    assert HR.pass_pieces(3) == 2


def test_1b_several_pieces_only_after_a_stage_pass_of_this_episode_ran(monkeypatch):
    order = SimpleNamespace(plan_segments=lambda: [("5090", 0, 30), ("3080a", 30, 39), ("3080b", 39, 48)])
    run = SimpleNamespace(phase="ready", went=False, lb_sender=object(), order=order, ep=SimpleNamespace(forced=None))
    monkeypatch.setitem(EX._EX, "ex", SimpleNamespace(run=run))
    assert EX._pass_pipeline() == (1, False)                    # the first pass of an episode is the cap's: it decides what can refuse a forward
    run.went = True
    monkeypatch.setenv(HR.PIECES_ENV, "1")
    assert EX._pass_pipeline() == (1, False)                    # the switch: a pass within the scheduler's cap ((77)'s form)
    monkeypatch.setenv(HR.PIECES_ENV, "cards")
    assert EX._pass_pipeline() == (3, False)                    # natural episode: three pieces, never the rest beyond the cap
    run.ep.forced = 1
    assert EX._pass_pipeline() == (3, False)                    # (90) Z1C11: a pass of several pieces never takes the request's rest
    # (126c) Z1C41 / Z1C44: a forced episode of ONE piece took the request's rest ("rows=12096" at "CHUNK-FIT rows=2368"), that pass
    # carried the turn anchor's tracks, was no stage pass, and today's path ran it unpriced -- the server stopped. The rest only on the switch.
    monkeypatch.setenv(HR.PIECES_ENV, "1")
    monkeypatch.delenv(EX.LAST_PASS_STAGE_ENV, raising=False)
    assert EX.track_skip_on() and EX._pass_pipeline() == (1, False)
    monkeypatch.setenv(EX.LAST_PASS_STAGE_ENV, "1")
    assert EX._pass_pipeline() == (1, True)
    monkeypatch.delenv(EX.LAST_PASS_STAGE_ENV)
    monkeypatch.setenv(HR.PIECES_ENV, "cards")
    run.phase = "go"
    assert EX._pass_pipeline() == (1, False)
    run.phase, run.lb_sender = "ready", None
    assert EX._pass_pipeline() == (1, False)                    # the multi-sender form keeps its passes
    monkeypatch.setitem(EX._EX, "ex", None)
    assert EX._pass_pipeline() == (1, False)


class Toy:
    """A state PER LAYER every block reads and advances; the stream depends on the order (test_formhp_pf2b_pieces_1123.Toy)."""

    def __init__(self):
        self.calls, self.state = [], {}

    def __call__(self, mr, fb, blk, l0, l1, x, first, pr):
        self.calls.append((blk.seq, l0, l1))
        y = float(100 * (blk.seq + 1)) if x is None else float(x)
        for l in range(l0, l1):
            s = self.state.get(l, 0.0)
            y = y * 3.0 + s + (l + 1)
            self.state[l] = s + y % 7.0 + blk.seq + 1
        return y


def _runner(n_blocks, toy, log, *, lb=True, rows=2048):
    segs = [("5090", 0, 4), ("3080a", 4, 6), ("3080b", 6, 8)]
    blocks = [SimpleNamespace(seq=i, rows=rows) for i in range(n_blocks)]
    ns = SimpleNamespace(pb=SimpleNamespace(blocks=blocks, pass_no=2), run=SimpleNamespace(lb_sender=object() if lb else None, clock={}, owner=None, episode=4),
                         pad_in=0, n=3, segs=segs, stage_fn=toy, mr=None, fb=SimpleNamespace(input_ids=SimpleNamespace(device=SimpleNamespace(type="cpu"))),
                         order=SimpleNamespace(width=2048), out={})
    ns._remote = lambda si: si > 0
    for name in ("_pieces", "_layerwise_applies", "_handover", "_host_layerwise", "_collect_behind", "_collect_group", "execute", "_execute", "_host_wide"):
        setattr(ns, name, types.MethodType(getattr(EX._PassRunner, name), ns))
    ns._first_appearance = lambda: log.append("first")

    def block(blk, x0=None):
        ns.out[blk.seq] = x0 if x0 is not None else toy(None, None, blk, 0, 4, None, True, ns)
        log.append(("put", blk.seq))

    ns._block = block
    ns._collect = lambda blk: log.append(("collect", blk.seq))
    ns._state_home = lambda: log.append("state")
    ns._stage_verdicts = lambda: None                # (166d) the host reads the stage cards' verdicts before its state comes home: none here
    ns._track_home = lambda: log.append("track")
    ns._logits = lambda: "logits"
    return ns


def test_2_the_blocks_of_a_pass_as_pieces():
    log = []
    assert [len(p) for p in _runner(19, Toy(), log)._pieces()] == [8, 8, 3]             # 38 912 rows: two whole pieces and the tail
    assert [len(p) for p in _runner(8, Toy(), log)._pieces()] == [8]                     # within one piece: the form of (54)
    assert [len(p) for p in _runner(9, Toy(), log)._pieces()] == [8, 1]
    assert [len(p) for p in _runner(19, Toy(), log, lb=False)._pieces()] == [19]         # not layer-bound: block by block, as before
    os.environ[HR.PIECE_ENV] = "4096"
    try:
        assert [len(p) for p in _runner(5, Toy(), log)._pieces()] == [2, 2, 1]
    finally:
        del os.environ[HR.PIECE_ENV]
    r = _runner(19, Toy(), log)
    r._pieces()
    assert r.run.clock["pp_passes"] == 1 and r.run.clock["pp_pieces"] == 3


def test_3_piece_by_piece_the_5090_computes_the_next_piece_before_the_cards_behind_it_are_done():
    log = []
    toy = Toy()
    r = _runner(19, toy, log)
    assert r.execute() == "logits"
    puts = [x[1] for x in log if isinstance(x, tuple) and x[0] == "put"]
    cols = [x[1] for x in log if isinstance(x, tuple) and x[0] == "collect"]
    assert puts == list(range(19)) and cols == list(range(19)) and log[0] == "first" and log[-2:] == ["state", "track"]
    # one collect behind, ACROSS the pieces: block 7 (the last of piece 0) is collected only after block 8 (the first of piece 1) was handed over --
    # and block 8 exists only after the 5090 computed piece 1: nothing of the pass waits for the stage cards between two pieces
    assert log.index(("collect", 7)) > log.index(("put", 8)) and log.index(("collect", 15)) > log.index(("put", 16))
    # the 5090's calls: every layer over the blocks of piece 0, then of piece 1, then of piece 2
    order = [c[0] for c in toy.calls]
    assert order[: 4 * 8] == list(range(8)) * 4 and order[4 * 8: 8 * 8] == list(range(8, 16)) * 4 and order[8 * 8:] == [16, 17, 18] * 4
    assert log.index(("put", 0)) > 0 and all(log.index(("put", b)) < log.index(("put", 8)) for b in range(8))
    # the same arithmetic as block by block (every layer saw the blocks in their order)
    ref_toy = Toy()
    ref = {i: ref_toy(None, None, SimpleNamespace(seq=i), 0, 4, None, True, None) for i in range(19)}
    assert r.out == ref
    assert r.run.clock["lw_passes"] == 3 and r.run.clock["lw_blocks"] == 19


def test_3b_a_pass_within_one_piece_runs_as_before():
    log = []
    toy = Toy()
    r = _runner(8, toy, log)
    r._handover = None                                                                   # never touched
    assert r.execute() == "logits"
    assert [c[0] for c in toy.calls] == list(range(8)) * 4 and r.run.clock["lw_passes"] == 1
    assert [x for x in log if isinstance(x, tuple)][:3] == [("put", 0), ("put", 1), ("collect", 0)]


def test_4_the_hand_over_runs_on_a_stream_of_its_own(monkeypatch):
    ev = []

    class S:
        def __init__(self, name):
            self.name = name

        def wait_stream(self, other):
            ev.append((self.name, "waits", other.name))

    cur, made = S("compute"), []

    def new_stream(dev):
        made.append(dev)
        return S("handover")

    @contextlib.contextmanager
    def use(s):
        ev.append(("enter", s.name))
        yield
        ev.append(("exit", s.name))

    class Ev:
        """A timing event: its stream and the order it was recorded in (the instrument of (78))."""
        n = 0

        def __init__(self, enable_timing=False):
            self.s = None

        def record(self, s):
            Ev.n += 1
            self.s, self.at = s.name, Ev.n

        def query(self):
            return True

        def elapsed_time(self, other):
            return float(10 * (other.at - self.at))

    monkeypatch.setattr(EX.torch.cuda, "Stream", new_stream)
    monkeypatch.setattr(EX.torch.cuda, "current_stream", lambda dev=None: cur)
    monkeypatch.setattr(EX.torch.cuda, "stream", use)
    monkeypatch.setattr(EX.torch.cuda, "Event", Ev)

    class T:
        is_cuda = True

        def __init__(self, i):
            self.i = i

        def record_stream(self, s):
            ev.append(("record", self.i, s.name))

    dev = SimpleNamespace(type="cuda")
    # (230) the pieces' streams are kept by formhp_pendfree (a reference + an event of the hand-over stream), NOT by record_stream: under the pass
    # pool's route torch < 2.13 parks a record_stream'd block for the whole pass (Z1C60 "kept[0.30]=4092/3389+640p"). The order of the streams is
    # the order of before; the reference goes with the first poll behind the event.
    from flliper.srt import formhp_pendfree as PFR

    pf = PFR.PendFree(capturing=lambda: False)
    monkeypatch.setattr(PFR, "_PF", pf)
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "1")
    ns0 = SimpleNamespace(fb=SimpleNamespace(input_ids=SimpleNamespace(device=dev)), run=SimpleNamespace(clock={}))
    with EX._PassRunner._handover(ns0) as beside:
        with beside([T(0), None, T(1)]):
            ev.append("puts")
    assert ev == [("handover", "waits", "compute"), ("enter", "handover"), "puts", ("exit", "handover"), ("compute", "waits", "handover")]
    assert int(pf.stats["holds"]) == 1 and int(pf.stats["freed"]) == 1 and ns0.run.clock["ho_held"] == 1 and not pf._queue
    del ev[:], made[:]
    Ev.n = 0
    monkeypatch.setenv("FLLIPER_FORMHP_PENDFREE", "0")       # the switch off: the allocator's record_stream, the order and the marks of before
    ns = SimpleNamespace(fb=SimpleNamespace(input_ids=SimpleNamespace(device=dev)), run=SimpleNamespace(clock={}))
    with EX._PassRunner._handover(ns) as beside:
        with beside([T(0), None, T(1)]):
            ev.append("puts")
        with beside(()):
            ev.append("collects")
    assert ev == [("record", 0, "handover"), ("record", 1, "handover"), ("handover", "waits", "compute"), ("enter", "handover"), "puts", ("exit", "handover"),
                  ("handover", "waits", "compute"), ("enter", "handover"), "collects", ("exit", "handover"), ("compute", "waits", "handover")]
    assert made == [dev] and ns.run._ho_stream.name == "handover"
    # (78) the instrument: per hand-over one mark on the compute stream (the piece is computed) and one on the hand-over stream (it is through)
    marks = ns.run._ho_marks
    assert len(marks) == 2 and [(c.s, h.s) for c, h, _ms in marks] == [("compute", "handover")] * 2
    line = EX.handover_marks_line(ns.run)
    assert line.startswith("hand-overs=2 through_ms sum=20 max=10 host_ms sum=") and line.endswith("unread=0")
    assert EX.handover_marks_line(SimpleNamespace()) == "-"
    del ev[:]
    with pytest.raises(RuntimeError):                                                    # an abort inside the pass: the compute stream still waits for the hand-over
        with EX._PassRunner._handover(ns) as beside:
            with beside(()):
                raise RuntimeError("stage abort")
    assert ev[-1] == ("compute", "waits", "handover") and len(made) == 1               # the episode's stream is made once
    del ev[:]
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_HANDOVER_STREAM", "0")                       # the switch: the order of before, nothing touched
    with EX._PassRunner._handover(ns) as beside:
        with beside([T(5)]):
            ev.append("puts")
    assert ev == ["puts"]


def test_133_the_test_switch_raises_once_per_episode_before_the_named_piece(monkeypatch):
    """Z1C45: the abort inside a pass hung the server 3 min and could only be met by accident (an OOM of the 5090)."""
    run = SimpleNamespace(episode=7)
    EX._TEST_ABORT_DONE.clear()
    monkeypatch.delenv(EX.TEST_ABORT_ENV, raising=False)
    for k in range(3):
        EX._test_abort_due(run, k)                           # no value: nothing
    monkeypatch.setenv(EX.TEST_ABORT_ENV, "1")
    EX._test_abort_due(run, 0)
    with pytest.raises(EX.TestAbort, match="before piece 1 of episode 7"):
        EX._test_abort_due(run, 1)
    EX._test_abort_due(run, 1)                               # once per episode: the same episode's later pass runs
    with pytest.raises(EX.TestAbort):
        EX._test_abort_due(SimpleNamespace(episode=8), 1)    # the next episode again (the measuring script takes the switch away behind its request)
    monkeypatch.setenv(EX.TEST_ABORT_ENV, "x")
    EX._test_abort_due(SimpleNamespace(episode=9), 1)        # no number: nothing
    EX._TEST_ABORT_DONE.clear()


def test_136_the_stage_budget_is_asked_on_the_host_before_the_placement():
    """Z1C47: 142 458 tokens -- placement 1.3 s, both cards "ARM refused: ... the limit FLLIPER_FORMHP_PF2B_STAGE_TOKENS is 131072",
    put-back 1.9 s, for an episode that could never begin."""
    import inspect

    from flliper.srt import formhp_pf2b_stagesvc as SV

    src = inspect.getsource(EX.EpisodeRun._arm)
    assert src.index("stage_budget(self.order)") < src.index("place_ready()") < src.index("place_begin()"), "the budget must be asked before anything is written"
    with pytest.raises(SV._ArmRefused, match="FLLIPER_FORMHP_PF2B_STAGE_TOKENS is 131072"):
        SV.stage_budget(SimpleNamespace(max_ctx=142464, width=2048))
    assert SV.stage_budget(SimpleNamespace(max_ctx=124672, width=2048))[0] == 124672 + 2048 + 1


def test_137_the_exclude_scan_is_remembered_per_prefix_and_the_hc_wrappers_are_compiled_once(monkeypatch):
    """py-spy on "pf2b-stage-arm" (Z1C47): ~half of a stage card's build stood in the exclude scan's regex compiles, ~0.1 s in
    torch.compile's config copy -- at every episode."""
    from flliper.srt.layers import hyperconnection as HC
    from flliper.srt.layers.quantization import modelopt_quant as MQ

    cfg = type("_T", (MQ.ModelOptQuantConfig,), {"__init__": lambda self, ex: setattr(self, "exclude_modules", ex)})
    cfg.__abstractmethods__ = frozenset()          # only the two exclude methods are asked here
    ex = ["lm_head", "mtp*", "model.layers.*.linear_attn.conv1d", "model.layers.3.mlp.gate"]
    t = cfg(ex)
    names = [f"model.layers.{l}.{n}" for l in (3, 30) for n in ("self_attn.qkv_proj", "linear_attn.conv1d", "mlp.gate")] + ["lm_head", "mtp_layers.0.x"]
    scans = []
    real = cfg._is_layer_excluded_scan
    monkeypatch.setattr(cfg, "_is_layer_excluded_scan", lambda self, p: scans.append(p) or real(self, p))
    first = [t.is_layer_excluded(n) for n in names]
    assert first == [real(t, n) for n in names] and True in first and False in first
    n0 = len(scans)
    assert [t.is_layer_excluded(n) for n in names] == first and len(scans) == n0, "the second ask of a prefix scans nothing"
    t.exclude_modules = list(ex) + ["model.layers.30.self_attn.qkv_proj"]            # a REPLACED list is read anew
    assert t.is_layer_excluded("model.layers.30.self_attn.qkv_proj") is True and len(scans) == n0 + 1
    assert cfg([]).is_layer_excluded("lm_head") is False
    # one compiled wrapper a process for each of the two pure functions
    made = []
    monkeypatch.setattr(HC, "_HC_COMPILED", {})
    monkeypatch.setattr(HC.torch, "compile", lambda fn: made.append(fn) or (lambda *a, **k: fn(*a, **k)))
    f1, f2 = (lambda x: x + 1), (lambda x: x + 2)
    w = HC._hc_compiled("mix", f1)
    assert HC._hc_compiled("mix", f2) is w and HC._hc_compiled("combine", f2) is not w and made == [f1, f2] and w(1) == 2


def test_138_an_episode_whose_request_has_only_its_tail_left_ends_before_that_pass_is_planned(monkeypatch):
    """Z1C48: the tail's pass was planned under the live episode (the room the episode's), the episode ended inside its forward 2.1 s
    later, the room's hand-back ("last-chunk") had given the room back meanwhile ("give 914 MiB (was 12549)") and today's path ran 10 560 rows into
    "tried 124 MiB with 81 MiB free" -- the server stopped."""
    import inspect

    from flliper.srt import formhp_scheduler_hooks as SHK

    ended = []

    class _Ex:
        def end_for_today(self, run, why):
            ended.append(why)
            run.phase = "ended"

    order = SimpleNamespace(plan_segments=lambda: [("5090", 0, 30), ("3080a", 30, 39), ("3080b", 39, 48)])

    def mk(**kw):
        d = dict(phase="ready", went=True, lb_sender=object(), order=order, ep=SimpleNamespace(forced=1))
        d.update(kw)
        return SimpleNamespace(**d)

    ex = _Ex()
    monkeypatch.setattr(EX, "_sched_alone", lambda sched: True)
    monkeypatch.delenv(EX.TAIL_END_ENV, raising=False)
    monkeypatch.delenv(EX.LAST_PASS_STAGE_ENV, raising=False)
    # more than the scheduler's chunk left: a stage pass follows -- nothing ends
    ex.run = mk()
    monkeypatch.setitem(EX._EX, "ex", ex)
    assert EX.end_before_room(57600, None, 16384) is False and not ended and ex.run.phase == "ready"
    # the rest within the chunk: the tail is today's -- the episode ends NOW, by name
    assert EX.end_before_room(10560, None, 16384) is True and ex.run.phase == "ended"
    assert len(ended) == 1 and "10560 rows" in ended[0] and "before that pass is planned" in ended[0]
    assert EX.end_before_room(10560, None, 16384) is False and len(ended) == 1          # an ended run is no READY episode
    # not for: an attempt that is not READY yet / has no stage pass behind it, another request beside it, an unknown rest or cap, the switch
    for kw in (dict(phase="lendopen"), dict(went=False), dict(lb_sender=None)):
        ex.run = mk(**kw)
        assert EX.end_before_room(10560, None, 16384) is False, kw
    ex.run = mk()
    monkeypatch.setattr(EX, "_sched_alone", lambda sched: False)
    assert EX.end_before_room(10560, None, 16384) is False
    monkeypatch.setattr(EX, "_sched_alone", lambda sched: True)
    assert EX.end_before_room(None, None, 16384) is False and EX.end_before_room(10560, None, 0) is False and EX.end_before_room(0, None, 16384) is False
    monkeypatch.setenv(EX.TAIL_END_ENV, "0")
    assert EX.end_before_room(10560, None, 16384) is False
    monkeypatch.delenv(EX.TAIL_END_ENV)
    # (126c)'s switch: a forced episode of ONE piece that may take the rest as a stage pass keeps it
    monkeypatch.setenv(EX.LAST_PASS_STAGE_ENV, "1")
    monkeypatch.setenv(HR.PIECES_ENV, "1")
    assert EX._pass_pipeline() == (1, True) and EX.end_before_room(10560, None, 16384) is False
    monkeypatch.delenv(EX.LAST_PASS_STAGE_ENV)
    monkeypatch.delenv(HR.PIECES_ENV)
    assert len(ended) == 1
    # the hook asks it first of all: before the READY of a new attempt, before the width, before the room
    src = inspect.getsource(SHK.chunk_fit_width)
    assert src.index("end_before_room(") < src.index("ready_before_room(") < src.index("fit.decide(") < src.index("fit.room(")


def test_139_the_hosts_finite_probe_reads_what_the_5090_hands_on_not_every_layer(monkeypatch):
    """Z1C47: 31 "HOST-FINITE layers=[k,k+1)" lines an episode -- 60 reads of the card over a 16k piece, one pair per layer."""
    monkeypatch.delenv(EX.FINITE_EVERY_ENV, raising=False)
    stages = [SimpleNamespace(card=EX.HOST, l0=0, l1=30), SimpleNamespace(card="3080b", l0=30, l1=39), SimpleNamespace(card="3080a", l0=39, l1=48)]
    run = SimpleNamespace(plan=SimpleNamespace(stages=stages))
    assert [l for l in range(30) if EX._finite_probe_here(run, l, l + 1)] == [29], "only the layer that ends the 5090's segment"
    assert run._finite_host_end == 30
    assert EX._finite_probe_here(run, 0, 30), "a call over the whole segment (the form before (54)) is probed as before"
    monkeypatch.setenv(EX.FINITE_EVERY_ENV, "1")
    assert all(EX._finite_probe_here(run, l, l + 1) for l in range(30))
    monkeypatch.delenv(EX.FINITE_EVERY_ENV)
    assert EX._finite_probe_here(SimpleNamespace(plan=None), 3, 4), "an unreadable plan: every layer, as before"
