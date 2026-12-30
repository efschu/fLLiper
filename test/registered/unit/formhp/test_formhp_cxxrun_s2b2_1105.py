"""cxx-dauerschleife-1105 S2b parts (2)-(4) (FORMHP-CXXRUN): the WHOLE DFlash round as one RUN program (formhp_df_run), the DFlash
worker's RUN contract over the REAL ``Scheduler.event_loop_overlap``, and the §3b instruments under RUN.

CPU world: a host-simulated card (real engine library / steady gate / result ring / RunDriver / DfRun / full_round_body / run_plan
shapes). The recorded parts are stand-ins with the REAL data flow of the round: the PREP reads the prep statics (seq_lens, bonus,
request rows) and writes the verify graph's input, the VERIFY (nested graph op) computes the round's tokens from that input only, the
TAIL reads the tail statics (prefix_lens / seq_lens), writes out_tokens / commit / nsl / bonus32 / the persistent bonus64 / nsl64, the
FutureMap publish and reads its mapper epoch WORD (STAGE64 + H2D, round + base). Today's path = the armed tail command after Python
copied the live FutureMap values into the statics. The reference = a pure Python round function.

Pinned here:
  * (2b) K RUN rounds chained on the device (chain.* D2D first in the round) == the Python reference byte for byte; the epoch word
    of every RUN round == the mapper epoch Python books lagged; the window round word == the cursor round; the window's lagged host
    half ran once per round;
  * (3) the real event_loop_overlap: the worker offers a RUN only behind an engine tail round of an armed key with a PASSED prep key
    and an armed chain; token streams == reference; a new request ends the run at a boundary, today's path admits it with NO run
    active (PREFILLCLOCK stays on today's path), a new run picks up; the RUN end relays bonus / lengths so today's next round reads
    the right inputs; the card's idle gap does not depend on the scheduler's time with the RUN and does on today's path;
  * named refusals (grammar / logprob / hidden / sampling / ple_stage / adaptk / eager / key_unarmed / dcp_prebuild / no_chain /
    chain_dtype / side_read / swap_busy / mapper_bound / length / track_boundary) leave the KV untouched; the gate gets max_len =
    min(KV, max_new, track boundary - 1), reserve block x (lag + 1), the stop ids, the mapper bound;
  * (4) under RUN: FORMHP-DSTEP (rows = bs x block, run_period), DECODE-HOST-SPLIT tag=run, FORMHP-ROUNDGAP tag=run, the window drain
    per round (FORMHP-ROUND collector), FEATURE-EFFECT cxxloop-run = effective round minus the best round (formb-bestwerte.md);
  * the source wiring of the real worker (block prep extracted and recorded, live statics before the launch, reserve override).
"""

from __future__ import annotations

import os
os.environ.setdefault("FLLIPER_FORMHP_CENTRAL_PLACE", "0")   # formhp-central-1118: these pin the OLD planners (the bisect path)

import inspect
import logging
import threading
import time
import types

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")

from flliper.srt.speculative import formhp_df_run as dfr  # noqa: E402
from flliper.srt.speculative import formhp_round_loop as rl  # noqa: E402
from flliper.srt.speculative import formhp_round_run as rr  # noqa: E402
from flliper.srt.speculative import formhp_round_run_sched as rs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=90, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

V = 997
ROWS, BLOCK = 2, 8
EPOCH0 = 100
TKEY = (ROWS, False, 0, False, None)
DKEY = (ROWS, BLOCK, "g2")


W_NARROW = (3, 5)  # the frozen adaptive-K widths of the narrow world (seat 0 verifies 3 rows, seat 1 five)


def round_fn(bonus, length, rng=None, widths=None):
    """The reference round. ``rng``: the round RNG's device counter word (sampling: it moves the accept); ``widths``: a narrowed window."""
    toks, commit, nb, nl = [], [], [], []
    for r in range(len(bonus)):
        h = (int(bonus[r]) * 1103515245 + int(length[r]) * 12345 + r * 7 + 11) % (1 << 31)
        c = 1 + h % BLOCK if rng is None else 1 + (h + int(rng) * 7919) % BLOCK
        if widths is not None:
            c = min(c, int(widths[r]))
        t = [(h // 3 + 31 * j) % V for j in range(BLOCK)]
        toks.extend(t)
        commit.append(c)
        nb.append(t[c - 1])
        nl.append(int(length[r]) + c)
    return toks, commit, nb, nl


def ref_streams(n_rounds, bonus=(5, 9), length=(100, 200), sampling=False, narrow=False):
    bonus, length = list(bonus), list(length)
    out = [[] for _ in range(ROWS)]
    for k in range(n_rounds):
        toks, commit, bonus, length = round_fn(bonus, length, rng=k if sampling else None, widths=W_NARROW if narrow else None)
        for r in range(ROWS):
            out[r].extend(toks[r * BLOCK: r * BLOCK + commit[r]])
    return out


@pytest.fixture(scope="module")
def L():
    return rl.lib()


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for k, v in (("FLLIPER_FORMHP_CXXLOOP", "1"), ("FLLIPER_FORMHP_CXXLOOP_RUN", "1"), ("FLLIPER_FORMHP_CXXRUN_FULL", "1"),
                 ("FLLIPER_FORMHP_CXXRUN_GRANT", "12")):
        monkeypatch.setenv(k, v)
    rr.reset_for_tests()
    rs.reset_for_tests()
    yield
    rr.reset_for_tests()
    rs.reset_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------
# the simulated card + worker
# ---------------------------------------------------------------------------------------------------------------------------------
class Req:
    def __init__(self, rid, pool_idx, length, max_tokens):
        self.rid, self.req_pool_idx = rid, pool_idx
        self.kv_committed_len = length
        self.kv_allocated_len = length + 2 * BLOCK
        self.origin_input_ids = [0] * length
        self.sampling_params = types.SimpleNamespace(max_new_tokens=None, stop_token_ids=None, ignore_eos=False)
        self.eos_token_ids = None
        self.tokenizer = None
        self.cache_protected_len = 0
        self.out = []
        self.max_tokens = max_tokens
        self.aborted = None

    def finished(self):
        return self.aborted is not None or len(self.out) >= self.max_tokens

    def set_finish_with_abort(self, msg):
        self.aborted = msg


class FakeNDI:
    """Today's relayed next draft input (the chain mark + future slots gate_consume checks; the KV reservation the offer makes)."""

    def __init__(self, mark=None, bonus_tokens=None, new_seq_lens=None):
        self.formhp_chain_mark = mark
        self.future_indices = None
        self.reserves = []
        self.bonus_tokens, self.new_seq_lens = bonus_tokens, new_seq_lens

    def prepare_for_decode(self, batch, reserve_override=None):
        self.reserves.append(reserve_override)
        for req in batch.reqs:
            req.kv_allocated_len = max(req.kv_allocated_len, req.kv_committed_len + int(reserve_override or 2 * BLOCK))


class FMode:
    name = "DECODE"

    def is_decode(self):
        return True

    def is_extend(self):
        return False

    def is_idle(self):
        return False


class Batch:
    def __init__(self, reqs):
        self.reqs = reqs
        self.forward_mode = FMode()
        self.has_grammar = False
        self.return_logprob = False
        self.return_hidden_states = False
        self.is_extend_in_batch = False
        self.req_pool_indices = torch.tensor([r.req_pool_idx for r in reqs], dtype=torch.int64)
        self.spec_info = FakeNDI()
        self.spec_info.future_indices = self.req_pool_indices

    def copy(self):
        return self

    def batch_size(self):
        return len(self.reqs)

    def __bool__(self):
        return True


from flliper.srt.speculative.dflash_solo_pool import DraftKVSlotMapper  # noqa: E402

#: §13.5 the profile's mapper: the REAL draft-window mapper in sync-free mode (CPU: "immediate" snapshots), 10_000 free slots
MAPPER_SLOTS = 10_001


class Mapper(DraftKVSlotMapper):
    """The real mapper (sync-free, CPU) with call counters; its epoch starts at EPOCH0 like a warmed process."""

    def __init__(self, slots: int = MAPPER_SLOTS, globals_: int = 1 << 15):
        super().__init__(globals_, slots, ctx_cap=4096, device=torch.device("cpu"), sync_free=True)
        self._epoch = EPOCH0
        self.polls = self.drains = self.exacts = 0

    def _drain_pending(self):
        self.drains += 1
        return super()._drain_pending()

    def _poll_snapshot(self):
        self.polls += 1
        return super()._poll_snapshot()

    def _exact_section(self, body, *a, **k):
        self.exacts += 1
        return super()._exact_section(body, *a, **k)


def _fill_mapper(m, n_retained, n_live):
    """Map ``n_retained`` prefill rows (a prefill forward's epoch, older) and ``n_live`` decode-window rows (the last decode round's
    epoch) through the REAL translate path -> (retained globals, live globals)."""
    g_ret = torch.arange(1, 1 + n_retained, dtype=torch.int64)
    g_live = torch.arange(1 + n_retained, 1 + n_retained + n_live, dtype=torch.int64)
    m.begin_round()
    if n_retained:
        m.translate_write(g_ret)
    m.begin_decode_round()
    if n_live:
        m.translate_write(g_live)
    return g_ret, g_live


class ChainState:
    def __init__(self):
        self.mode, self.pending, self.launched = "armed", None, 0


class _FakeWL:
    sim = False

    def __init__(self, dev_word):
        self.dev_word = dev_word
        self.replay_event = "replay-done"

    def engine_ops_pre(self, word_host, round_base, ring):
        return [rl.Op(rl.OP_STAGE64, a=word_host, b=round_base, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=ring, name="fwl.pre.stage"),
                rl.Op(rl.OP_H2D, a=self.dev_word, b=word_host, n=8, flags=rl.F_RING_B, ring_stride=8, user=ring, name="fwl.pre.round")]

    def engine_ops_post(self):
        return []


def _graph_runtime(wl, swap_state="IDLE"):
    from flliper.srt.formhp_graph_window import FormhpGraphRuntime as G

    class Cursor:
        def __init__(self):
            self.round, self.next_layer = 500, 0

        def advance_round(self):
            self.round += 1

    class Swap:
        """The cascade's contract the RUN relies on (formhp_swap_cascade.CascadeSwapDriver): tick() per round boundary; a job becomes
        commit-due every ``every`` ticks; the commit entry goes through the real ``_run_held`` (held while a RUN has rounds in flight)."""

        IDLE, STAGING_UP, COMMITTING = "IDLE", "STAGING_UP", "COMMITTING"

        def __init__(self):
            self.state, self.job, self.disabled = swap_state, None, None
            self.ticks, self.every, self.commits, self.skips = 0, 0, [], {}
            self.in_run = None  # () -> bool: is a RUN running with rounds in flight right now (the test's world)
            self.at_pause = None  # () -> bool: is a RUN waiting at a round-boundary pause right now (§14)
            self.pause_commits = 0

        def tick(self, grant=True):
            from flliper.srt.layers.moe.formhp_swap_cascade import CascadeSwapDriver

            self.ticks += 1
            if self.every and self.state == self.IDLE and self.ticks % self.every == 0:
                self.state = self.STAGING_UP
            if self.state == self.STAGING_UP:
                if CascadeSwapDriver._run_held(self):
                    return
                self.commits.append(bool(self.in_run and self.in_run()))
                self.pause_commits += bool(self.at_pause and self.at_pause())
                self.state = self.IDLE

    sw = Swap()
    rt = types.SimpleNamespace(_cursor=Cursor(), lanes=None, round_start=sw.tick, after_layer0=None, replay_done_event=None)
    f = types.SimpleNamespace(rt=rt, _wl=wl, _wl_tried=True, state=types.SimpleNamespace(dry=False), window=types.SimpleNamespace(zc=None),
                              rounds_replayed=0, stats=types.SimpleNamespace(_pending=False), drains=0, swap=sw)
    f.engine_round_ok = lambda: G.engine_round_ok(f)
    f.window_launcher = lambda: wl
    f.drain = lambda consume=True: setattr(f, "drains", f.drains + 1)
    f.check_peers_alive = lambda where: None
    f.check_tier_map_unmoved = lambda: None
    f.run_refusal = lambda: G.run_refusal(f)
    f.run_plan = lambda word_host, base, ring, L=None: G.run_plan(f, word_host, base, ring, L)
    f.run_lagged = lambda plan: G.run_lagged(f, plan)
    f.swap_driver = lambda: G.swap_driver(f)
    return f


class World:
    """Card + worker + DfRun. Today's path = ``run_round`` (the armed tail command of the same parts on the live inputs)."""

    def __init__(self, L, gpu_s=0.0, launch_s=0.0, max_tokens=60, dtype_bonus=torch.int64, track=False, interval=0, py_after_end=False,
                 ple=False, sampling=False, narrow=False, swap_every=0, mapper_slots=None, snapshot_lag=False, starts=(100, 200)):
        from flliper.srt.speculative import formhp_cxx_tail as ct

        self.L = L
        self.gpu_s, self.launch_s = gpu_s, launch_s
        self.ring = ct.ResultRing(block=BLOCK, ring=8, backend="mmap")
        self.drv = rl.HostSimDriver()
        self.eng = rl.Engine(self.drv, ring=8, L=L, spin_timeout_ns=int(10e9))
        i64 = dict(dtype=torch.int64)
        # prep statics (formhp_df_full order) + the verify graph's input
        self.d_sl, self.d_rpi, self.d_bonus = torch.zeros(ROWS, **i64), torch.zeros(ROWS, **i64), torch.zeros(ROWS, dtype=dtype_bonus)
        self.blk = torch.zeros(ROWS, 2, **i64)
        self.vtok = torch.zeros(ROWS * BLOCK, **i64)
        self.vcommit = torch.zeros(ROWS, dtype=torch.int32)
        # tail statics (formhp_cxx_tail order) + outputs
        self.t_pl, self.t_slpv, self.t_rpi, self.t_sl = (torch.zeros(ROWS, **i64) for _ in range(4))
        self.out = torch.zeros(ROWS * BLOCK, **i64)
        self.commit = torch.zeros(ROWS, dtype=torch.int32)
        self.nsl = torch.zeros(ROWS, **i64)
        self.bonus32 = torch.zeros(ROWS, dtype=torch.int32)
        self.bonus64 = torch.zeros(ROWS, **i64)
        self.nsl64 = torch.zeros(ROWS, **i64)
        self.fm = types.SimpleNamespace(new_seq_lens_buf=torch.zeros(8, **i64), output_tokens_buf=torch.zeros(8, **i64), _publish_fresh=False)
        # the tail's mapper epoch word (Recorder.program shape: STAGE64 round + base -> pinned ring -> H2D)
        self.word_ring = np.zeros(8, dtype=np.uint64)
        self.epoch_dev = torch.zeros(1, **i64)
        self.dev_word = np.zeros(1, dtype=np.int64)
        self.epochs, self.words, self.stamps, self.mismatch = [], [], [], []
        self.verify_runs = 0
        self.track, self.interval = track, interval
        # the normal case of the NF boot profile (design rules §3d): autonomous PLE stage, sampling with the round RNG, adaptive K
        self.ple, self.sampling, self.narrow = ple, sampling, narrow
        self.rng = torch.zeros(1, **i64)              # FORMHP-ROUND-RNG's device counter word (the recorded tail advances it)
        self.vh = torch.zeros(ROWS, **i64)
        self.mask = torch.ones(ROWS * BLOCK, dtype=torch.int8)  # the Form B verify row mask (all ones at rest)
        self.dtok = torch.zeros(ROWS, BLOCK, **i64)   # the worker's draft block buffer = the verify row
        self.ctxt = torch.zeros(8, 2, **i64)          # the PLE n-gram context table [mamba slot, 2]
        self.mmap = torch.tensor([0, 0, 0, 6, 0, 7, 0, 0], **i64)  # request row -> mamba slot
        self.flag, self.seq_t = torch.zeros(1, **i64), torch.zeros(1, **i64)
        self.windows = torch.zeros(64, **i64)
        self.expect = torch.full((1,), -1, **i64)
        self.ple_seen, self.py_seq = [], []
        # track crossing (§13): the key's static track rows, the crossings the recorded commit wrote (row, slot, boundary)
        self.t_track = torch.zeros(ROWS, **i64)
        self.track_writes = []
        self.host_crossings = []
        ex_prep = self.drv.register(self._prep)
        ex_ver = self.drv.register(self._verify)
        ex_tail = self.drv.register(self._tail)
        self.prep_ops = [rl.Op(rl.OP_GRAPH, a=ex_prep, name="seg.prep")]
        self.verify_ops = [rl.Op(rl.OP_GRAPH, a=ex_ver, name="graph.verify")]
        wr = int(self.word_ring.ctypes.data)
        tail = rl.Program(keep=[self])
        tail.add(rl.Op(rl.OP_STAGE64, a=wr, b=0, flags=rl.F_RING_A | rl.F_ROUND_VALUE, ring_stride=8, user=8, name="stage.epoch"))
        tail.add(rl.Op(rl.OP_H2D, a=int(self.epoch_dev.data_ptr()), b=wr, n=8, flags=rl.F_RING_B, ring_stride=8, user=8, name="h2d.epoch"))
        tail.add(rl.Op(rl.OP_GRAPH, a=ex_tail, name="seg.tail"))
        # §13.3: the chained draft of round R+1 as its own recorded span (the real tail marks it: chain_begin / chain_end), inputs = the
        # accept's bonus (int32, like the accept slot) and new lengths; it writes the worker's draft block the next verify reads
        self.ch_bonus = torch.zeros(ROWS, dtype=torch.int32)
        self.ch_nsl = torch.zeros(ROWS, **i64)
        self.draft = torch.zeros(ROWS, **i64)
        self.chain_epochs = []
        ex_chain = self.drv.register(self._chain)
        tail.add(rl.Op(rl.OP_GRAPH, a=ex_chain, name="seg.chain"))
        for op in self.ring.ops(self.out, self.commit, self.bonus32, self.nsl, ROWS):
            tail.add(op)
        # today's armed path as ONE command: the FutureMap resolve + the statics copy (run_batch / _foreach_copy_, device side), the
        # recorded parts, and the scheduler's relay stash of the next draft input's bonus -- all in stream order, like the forward stream
        ex_res = self.drv.register(self._resolve)
        ex_rel = self.drv.register(self._relay_stash)
        self.done = set()  # today's rounds whose stream work ran (the copy_done event of the real overlap result)
        # today's PLE post (begin_ple_verify_stage -> post / arm, stream order) and AK arm, and the disarm behind the verify
        ex_pyple = self.drv.register(self._py_ple)
        ex_pyak = self.drv.register(self._py_ak)
        ex_pydis = self.drv.register(self._py_disarm)
        ex_pydraft = self.drv.register(self._py_draft)
        cmd = rl.Program(keep=[self])
        for op in [rl.Op(rl.OP_GRAPH, a=ex_res, name="py.resolve"), *self.prep_ops, rl.Op(rl.OP_GRAPH, a=ex_pydraft, name="py.draft"),
                   rl.Op(rl.OP_GRAPH, a=ex_pyple, name="py.ple"),
                   rl.Op(rl.OP_GRAPH, a=ex_pyak, name="py.ak"), *self.verify_ops, rl.Op(rl.OP_GRAPH, a=ex_pydis, name="py.disarm"),
                   *tail.ops, rl.Op(rl.OP_GRAPH, a=ex_rel, name="py.relay")]:
            cmd.add(op)
        self.eng.set_program(1, cmd)
        self.te = types.SimpleNamespace(key=TKEY, state="armed", program=tail, rec=None, selector_after=("sel", "q") if sampling else None,
                                        outs=(self.out, self.commit, self.nsl, self.bonus32, self.bonus64, self.nsl64),
                                        statics=[self.t_pl, self.t_slpv, self.t_rpi, self.t_sl] + ([self.t_track] if track else []),
                                        static_names=["prefix_lens", "seq_lens_pre_verify", "req_pool_indices", "seq_lens"]
                                        + (["mamba_track_indices"] if track else []))
        self.tkey = (ROWS, track, interval, bool(narrow), ("top_p", 0.9) if sampling else None)
        self.ct = types.SimpleNamespace(engine=self.eng, ring=self.ring, entries={self.tkey: self.te}, last_engine_key=None, last_fm=None, rank=0,
                                        _ensure_engine=lambda: True)
        self.te.lead = {"words": 2, "i0": 3, "i1": 4, "bonus": self.ch_bonus, "nsl": self.ch_nsl}  # [stage, h2d, seg.tail, seg.chain, ..]
        self.de = types.SimpleNamespace(state="pass", prep=self.prep_ops, verify=self.verify_ops, keep=[], rec=None,
                                        statics=[self.d_sl, self.d_rpi, self.d_bonus], static_names=["seq_lens", "req_pool_indices", "bonus_tokens"])
        self.dff = types.SimpleNamespace(entry=lambda k: self.de if k == DKEY else None, entries={DKEY: self.de})
        self.wl = _FakeWL(int(self.dev_word.ctypes.data))
        self.g = _graph_runtime(self.wl)
        self.m = Mapper(mapper_slots or MAPPER_SLOTS)
        if snapshot_lag:
            # the CUDA mapper's snapshot under rounds in flight: the poll queues a copy and harvests it only later -- the bound stays low
            self.m._poll_snapshot = lambda: setattr(self.m, "polls", self.m.polls + 1)
        # the D group's real profile (230cy front.log + pdflip form defaults): FLLIPER_DFLASH_PLAN_SYNC_FREE on, the verify without a prebuilt
        # weighted-DCP index (no uneven DCP) -- each round reports that (dflash_worker_v2 ``_cxxrun_dcp``)
        self.w = types.SimpleNamespace(block_size=BLOCK, _solo_pool_mapper=self.m, _plan_sync_free=True, _selector_sample=None, _fwd_seq=7,
                                       model_runner=types.SimpleNamespace(req_to_token_pool=types.SimpleNamespace(req_to_token=torch.zeros(8, 4096))))
        self.w.__dict__["_draft_chain"] = ChainState()
        self.ak_rt = types.SimpleNamespace(arm=types.SimpleNamespace(masks=[self.mask], rows=ROWS * BLOCK, armed=False), narrowed=False)
        self.run = dfr.DfRun(self.w, lambda: self.ct, lambda: self.dff, lambda: self.g, side_read_fn=lambda: False, reserve_fn=lambda b: 2 * b,
                             ak_fn=lambda: self.ak_rt, track_fn=self._track_rows)
        self.g.swap.every = int(swap_every)
        # §14: "a round in flight" = a RUN whose engine is not waiting at a round-boundary pause (at a pause every issued round is
        # published and the paused round has issued nothing)
        self.g.swap.at_pause = lambda: self.run.cur is not None and self.run.cur.ent.driver.paused_round() is not None
        self.g.swap.in_run = lambda: self.run.cur is not None and (
            self.run.cur.ent.driver.paused_round() is None
            or int(self.run.cur.ent.driver.consumed.value) < int(self.run.cur.ent.driver.paused_round()))
        if sampling:
            self.w._selector_sample = ("sel", "q")  # the DFlash2 selector sample of every sampling round
        import os as _os

        from flliper.srt.models import qwen4_exp_ple_decode_pread as _pread
        from flliper.srt.speculative import formhp_ple_run as _pr

        self._pread = _pread
        self._gate_seq0 = _pread._GATE_SEQ
        _pread._GATE_SEQ = 0
        rfd, wfd = _os.pipe()
        _os.set_blocking(rfd, False)
        self.pipe_r, self.pipe_w = rfd, _os.fdopen(wfd, "wb", buffering=0)
        st = types.SimpleNamespace(autonomous=True, active=True, params=lambda: types.SimpleNamespace(ngram_size=3, heads_per_ngram=2),
                                   _ctx_cap=64, capacity=4096, _ensure_auto=lambda: True, _mbox=((self.flag, self.windows), None),
                                   _seq_on=lambda d, p: self.seq_t, _gate_dev={"cpu": (self.expect,)},
                                   _workers=types.SimpleNamespace(_procs=[types.SimpleNamespace(stdin=self.pipe_w)]))
        self.ple_stage = types.SimpleNamespace(autonomous=True, stagers=(st,))
        pool = types.SimpleNamespace(get_mamba_indices=lambda rows: self.mmap[rows], get_ngram_context=lambda idx: self.ctxt.index_select(0, idx))
        self.w.target_worker = types.SimpleNamespace(model_runner=types.SimpleNamespace(req_to_token_pool=pool))
        self.w._draft_block_tokens_buf = self.dtok
        self.run._pler = _pr.PleRun(record=lambda fn: ([rl.Op(rl.OP_GRAPH, a=self.drv.register(fn), name="ple.post")], []),
                                    driver=lambda: (0, 0, 0), L=L)
        self.w.cxxrun_offer = self.run.offer
        self.w.cxxrun_result = self.run.result
        self.w.cxxrun_end = self.run.end
        self.w.cxxrun_cancel = self.run.cancel
        self.w.cxxrun_boundary = self.run.boundary
        self.runs = []
        self.py_rounds = []
        self.starts = tuple(starts)
        self.reqs = [Req(0, 3, starts[0], max_tokens), Req(1, 5, starts[1], max_tokens)]
        self.change_to, self.changed = None, False
        self.reqs_all = list(self.reqs)
        for i, r in enumerate(self.reqs):  # the ping-pong track slots of each request and its next index (the host flips it)
            r.track_slots, r.next_track = [10 + 2 * i, 11 + 2 * i], 0
        self.batch = Batch(self.reqs)
        self.fm.new_seq_lens_buf[3], self.fm.new_seq_lens_buf[5] = starts
        self.fm.output_tokens_buf[3], self.fm.output_tokens_buf[5] = 5, 9
        import flliper.srt.speculative.draft_worker_common as _dwc

        self._mk_orig = _dwc.make_draft_input_v2
        _dwc.make_draft_input_v2 = lambda bonus_tokens, new_seq_lens: FakeNDI(None, bonus_tokens.clone(), new_seq_lens.clone())
        orig_end = self.run.end

        self._skip_next = [False]

        def _side():  # py_after_end: the first offer behind each RUN end is refused (a named refusal) -> today's round runs
            v, self._skip_next[0] = self._skip_next[0], False
            return v

        self.run.side_read_fn = _side

        def _end(batch, end):
            self.runs.append(end)
            self._skip_next[0] = bool(py_after_end)
            return orig_end(batch, end)

        self.w.cxxrun_end = _end

    # -- the card's parts (device-resident data flow) --
    def _prep(self):
        self.blk[:, 0].copy_(self.d_bonus.to(torch.int64))
        self.blk[:, 1].copy_(self.d_sl)
        self.dtok.copy_((self.blk[:, :1] + 7 * torch.arange(BLOCK).unsqueeze(0)) % V)  # block prep + the chained draft: the verify row

    def _ple_window(self):
        rows = self.t_rpi
        return torch.cat([self.ctxt.index_select(0, self.mmap[rows]), self.dtok], dim=1).reshape(-1)

    def _ple_check(self):
        """At the verify: the gate's expect, the post's seq and flag name ONE round, the mailbox holds [history | verify row]."""
        e, f, q = int(self.expect[0]), int(self.flag[0]), int(self.seq_t[0])
        win = self._ple_window()
        if not (e == f == q and e > 0 and torch.equal(self.windows[: win.numel()], win)):
            self.mismatch.append(("ple post", e, f, q))
        self.ple_seen.append(e)

    def _py_ple(self):
        if not self.ple:
            return
        seq = self.py_seq.pop(0)
        self.expect.fill_(seq)
        self.seq_t.fill_(seq)
        win = self._ple_window()
        self.windows[: win.numel()].copy_(win)
        self.flag.copy_(self.seq_t)

    def _py_ak(self):
        if self.narrow:
            from flliper.srt.speculative import formhp_verify_rowmask as rowmask

            rowmask.fill_host_mask(self.mask, W_NARROW, BLOCK)

    def _py_disarm(self):
        if self.ple:
            self.expect.fill_(-1)

    @staticmethod
    def _draft_of(bonus, length):
        return (bonus.to(torch.int64) * 31 + length * 7) % V

    def _chain(self):
        """The chained draft of the next round (or, as the LEAD, of this round): from the span's inputs only."""
        self.draft.copy_(self._draft_of(self.ch_bonus, self.ch_nsl))
        self.chain_epochs.append(int(self.epoch_dev[0]))

    def _py_draft(self):
        self.draft.copy_(self._draft_of(self.blk[:, 0], self.blk[:, 1]))  # today's host draft at the round start

    def _verify(self):
        t0 = time.perf_counter()
        self.verify_runs += 1
        if self.gpu_s:
            time.sleep(self.gpu_s)
        if self.ple:
            self._ple_check()
        if not torch.equal(self.draft, self._draft_of(self.blk[:, 0], self.blk[:, 1])):
            self.mismatch.append(("stale draft", self.draft.tolist(), self.blk.tolist()))
        if not torch.equal(self.d_rpi, self.batch.req_pool_indices):  # the verify's KV rows are the batch's request rows
            self.mismatch.append(("request rows", self.d_rpi.tolist(), self.batch.req_pool_indices.tolist()))
        toks, commit, _nb, _nl = round_fn(self.blk[:, 0].tolist(), self.blk[:, 1].tolist())
        self.vh.copy_(torch.tensor([(int(b) * 1103515245 + int(l) * 12345 + r * 7 + 11) % (1 << 31)
                                    for r, (b, l) in enumerate(zip(self.blk[:, 0].tolist(), self.blk[:, 1].tolist()))]))
        self.vtok.copy_(torch.tensor(toks, dtype=torch.int64))
        self.vcommit.copy_(torch.tensor(commit, dtype=torch.int32))
        self.stamps.append((t0, time.perf_counter()))

    def _tail(self):
        if not torch.equal(self.t_sl, self.t_pl):
            self.mismatch.append(("tail.seq_lens", self.t_sl.tolist(), self.t_pl.tolist()))
        if not torch.equal(self.blk[:, 1], self.t_pl):
            self.mismatch.append(("prep vs tail lengths", self.blk[:, 1].tolist(), self.t_pl.tolist()))
        c = self.vcommit
        if self.sampling:  # the sampling accept draws from the round RNG word, which the recorded tail advances on the device
            c = (1 + (self.vh + int(self.rng[0]) * 7919) % BLOCK).to(torch.int32)
            self.rng += 1
        if self.narrow:  # the narrowed accept: at most w_s rows per seat (the live mask), then the mask back to all ones
            live = self.mask.view(ROWS, BLOCK).to(torch.int32).sum(dim=1)
            c = torch.minimum(c.to(torch.int32), live)
            self.mask.fill_(1)
        if self.ple:
            if int(self.expect[0]) != -1:
                self.mismatch.append(("ple not disarmed", int(self.expect[0])))
        self.out.copy_(self.vtok)
        self.commit.copy_(c)
        idx = torch.arange(ROWS) * BLOCK + c.to(torch.int64) - 1
        nb = self.vtok[idx]
        self.nsl.copy_(self.t_pl + c.to(torch.int64))
        self.bonus32.copy_(nb.to(torch.int32))
        self.bonus64.copy_(nb)
        self.nsl64.copy_(self.nsl)
        self.ch_bonus.copy_(nb.to(torch.int32))
        self.ch_nsl.copy_(self.nsl)
        if self.track and self.interval:  # the recorded commit: a crossing writes the checkpoint into the static's track row
            for r in range(ROWS):
                a, b = int(self.t_pl[r]), int(self.nsl[r])
                if a // self.interval != b // self.interval:
                    self.track_writes.append((r, int(self.t_track[r]), b // self.interval * self.interval))
        if self.ple:  # the accept commits the n-gram history (the next round's windows start from it)
            slots = self.mmap[self.t_rpi]
            self.ctxt[slots] = torch.stack([self.ctxt[slots][:, 1], nb], dim=1)
        self.fm.new_seq_lens_buf[self.t_rpi] = self.nsl  # the recorded publish (static request rows)
        self.epochs.append(int(self.epoch_dev[0]))
        self.words.append(int(self.dev_word[0]))

    def _track_rows(self, batch):
        return torch.tensor([r.track_slots[r.next_track] for r in batch.reqs], dtype=torch.int64)

    def _resolve(self):
        rpi = self.batch.req_pool_indices
        live_sl, live_bonus = self.fm.new_seq_lens_buf[rpi].clone(), self.fm.output_tokens_buf[rpi].clone()
        torch._foreach_copy_([self.d_sl, self.d_rpi, self.d_bonus, self.t_pl, self.t_slpv, self.t_rpi, self.t_sl],
                             [live_sl, rpi, live_bonus.to(self.d_bonus.dtype), live_sl, live_sl, rpi, live_sl])
        if self.track:
            self.t_track.copy_(self._track_rows(self.batch))  # today's verify prep rebuilds the track rows from the requests

    def _relay_stash(self):
        self.fm.output_tokens_buf[self.batch.req_pool_indices] = self.bonus64
        self.done.add(int(self.epoch_dev[0]))

    # -- today's path (the armed tail command; the live inputs go into the statics first) --
    def run_round(self, batch):
        from flliper.srt.speculative import dflash_draft_chain as _dc

        if self.launch_s:
            time.sleep(self.launch_s)
        self.w._fwd_seq += 1
        rpi = batch.req_pool_indices
        if self.ple:  # today's _post_verify_round: the process round counter + one ROUND message per worker
            self._pread._GATE_SEQ += 1
            seq = self._pread._GATE_SEQ
            self.py_seq.append(seq)
            from flliper.srt.speculative import formhp_ple_run as _pr

            msg = bytearray(_pr.round_message(ROWS, 2 + BLOCK))
            msg[_pr.SEQ_OFF:_pr.SEQ_OFF + 8] = int(seq).to_bytes(8, "little")
            self.pipe_w.write(bytes(msg))
        epoch = self.m._epoch
        st = getattr(self, "tail_stage", None)
        if st is not None:
            # S5 (regression-boots-1105.md): the REAL tail stage's per-round decision on today's path (its key derivation stubbed by the
            # test) -- an unarmed key must cost ~nothing here; the test measures CxxTail's own x_cxx_ms by kind
            got = st.round(types.SimpleNamespace(batch=batch, bs=ROWS), lambda *a: None)
            assert got is None or st._round_kind == "test"
        res = self.eng.run_command(1, epoch)
        assert res.status == rl.DONE
        self.m._epoch = epoch + 1
        self.m._alloc_ub_total += 2 * ROWS * BLOCK
        self.ct.last_engine_key, self.ct.last_fm = self.tkey, self.fm
        self.w._cxxrun_prev = (DKEY, None)
        self.w._cxxrun_dcp = False
        self.w._cxxrun_ple = self.ple_stage if self.ple else None
        self.w._cxxrun_ak = list(W_NARROW) if self.narrow else None
        self.g.rt._cursor.advance_round()
        self.g.swap.tick()  # today's round start (FormhpHostRuntime.round_start in before_replay)
        tok = _dc.ChainToken(fwd_seq=int(self.w._fwd_seq), bs=ROWS, rows=_dc.batch_rows(batch.reqs), future_slots=rpi, prot=_dc.batch_prot(batch.reqs),
                             outs_of=self.te)          # qwen-1224: as the tail's own round writes it (CxxTail._chain_token): these outputs hold the rows' lengths
        self.w._draft_chain.pending = tok
        self.py_rounds.append(epoch)
        return types.SimpleNamespace(round=epoch, run=False, next_draft_input=FakeNDI(tok))

    def close(self):
        import flliper.srt.speculative.draft_worker_common as _dwc

        _dwc.make_draft_input_v2 = self._mk_orig
        self._pread._GATE_SEQ = self._gate_seq0
        try:
            self.drv.drain()  # the sim stream may still run a command's ring copies: never unmap the ring under it
        except Exception:  # noqa: BLE001
            pass
        self.eng.close()
        self.ring.close()


class StubScheduler:
    def __init__(self, world, sched_s=0.0, inject_at=None):
        self.world = world
        self.model_worker = world.w
        self.gracefully_exit = False
        self._engine_paused = False
        self._formhp_solo = False
        self.enable_unified_memory = False
        self.idle_sleeper = None
        self._pending_spill_batch = None
        self.last_batch = None
        self.running_batch = None
        self.is_generation = True
        self.waiting_queue = []
        self.sched_s = sched_s
        self.reqs = world.reqs
        self.batch = world.batch
        self.inject_at = inject_at
        self.injected = False
        self.admitted_during_run = []
        self.processed = []
        self.request_receiver = types.SimpleNamespace(recv_requests=self._recv)

    def _recv(self):
        if self.inject_at is not None and not self.injected and sum(len(r.out) for r in self.reqs) >= self.inject_at:
            self.injected = True
            return ["new-req"]
        return []

    def process_input_requests(self, recv):
        self.waiting_queue.extend(recv)

    def _pdflip_d_ext_commit(self):
        pass

    def _dual_group_lane_tick(self):
        pass

    def _pdflip_d_ext_poll(self):
        pass

    def _pdflip_d_ext_resolve(self, batch):
        pass

    def _apply_war_barrier(self):
        pass

    def _pdflip_post_wake_pass_log(self, batch):
        pass

    def is_disable_overlap_for_batch(self, batch, last_batch=None):
        return False

    def _idle_quiet_skip(self, recv):      # nemochonk-1224: the loop asks this since formhp-z4d-1114, and every test over the loop died of its absence unseen; without an idle sleeper the real one skips nothing
        from flliper.srt.managers.scheduler import Scheduler

        return Scheduler._idle_quiet_skip(self, recv)

    def _run_active(self):
        st = self.__dict__.get("_cxxrun")
        return bool(st is not None and st.active())

    def get_next_batch_to_run(self, running_batch=None, last_batch=None):
        if self.waiting_queue:
            self.admitted_during_run.append(self._run_active())  # its prefill (PREFILLCLOCK) runs on today's path only
            self.waiting_queue.clear()
        w = self.world
        if getattr(w, "change_to", None) and self.reqs[0].finished() and not w.changed:
            # §13.3 batch change: request 0 finished, request C is admitted into its row (its prefill published its lengths + bonus);
            # a NEW batch object with new rows -- the chained block of the old batch does not fit it
            c = w.change_to
            w.changed = True
            w.fm.new_seq_lens_buf[c.req_pool_idx] = c.kv_committed_len
            w.fm.output_tokens_buf[c.req_pool_idx] = c.first_bonus
            self.reqs = [c, self.reqs[1]]
            w.reqs_all.append(c)
            nb = Batch(self.reqs)
            w.batch, self.batch = nb, nb
        b = None if any(r.finished() for r in self.reqs) else self.batch
        return types.SimpleNamespace(running_batch=b, batch_to_run=b)

    def run_batch(self, batch):
        res = self.world.run_round(batch)
        self._relay_forward_payload(batch.req_pool_indices, res)
        batch.spec_info = res.next_draft_input
        batch.spec_info.future_indices = batch.req_pool_indices
        return res

    def _relay_forward_payload(self, fi, result):
        ndi = result.next_draft_input
        if ndi.bonus_tokens is None:
            return  # today's armed command: its relay stash is the command's own last stream op (py.relay)
        self.world.fm.output_tokens_buf[fi] = ndi.bonus_tokens.to(torch.int64)  # the RUN end's relay (all RUN rounds ran)

    def process_batch_result(self, batch, result):
        w = self.world
        if getattr(result, "run", None) is False:
            t_end = time.monotonic() + 10.0
            while result.round not in w.done:  # copy_done (the seq word is primed by a RUN start: not a completion signal)
                assert time.monotonic() < t_end
                time.sleep(0.0002)
            toks = w.ring.tokens(result.round, ROWS).tolist()
            commit = w.ring.commit(result.round, ROWS).tolist()
            rnd, run = result.round, False
        else:
            toks, commit = result.next_token_ids.tolist(), result.accept_lens.tolist()
            rnd, run = None, True
        for i, req in enumerate(batch.reqs):
            if req.finished():
                continue
            req.out.extend(toks[i * BLOCK: i * BLOCK + commit[i]][: req.max_tokens - len(req.out)])
            before = req.kv_committed_len
            req.kv_committed_len += commit[i]
            iv = getattr(w, "interval", 0)
            if getattr(w, "track", False) and iv and before // iv != req.kv_committed_len // iv:
                w.host_crossings.append((i, req.track_slots[req.next_track], req.kv_committed_len // iv * iv))
                req.next_track = 1 - req.next_track  # _mamba_check_track_boundary: the ping-pong index flips after the crossing
        self.processed.append((rnd, run, tuple(toks[:2])))
        if self.sched_s:
            time.sleep(self.sched_s)

    def launch_batch_sample_if_needed(self, batch_result, batch):
        pass

    def on_idle(self):
        self.gracefully_exit = True

    def _dispatch_concurrent_spill(self, b):
        pass


def _loop(L, monkeypatch, run_on=True, sched_s=0.0, inject_at=None, **kw):
    from flliper.srt.managers.scheduler import Scheduler

    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1" if run_on else "0")
    w = World(L, **kw)
    s = StubScheduler(w, sched_s=sched_s, inject_at=inject_at)
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    w.close()
    return s, w


def _pipe_seqs(w):
    import os as _os

    from flliper.srt.speculative import formhp_ple_run as _pr

    raw = b""
    try:
        while True:
            chunk = _os.read(w.pipe_r, 65536)
            if not chunk:
                break
            raw += chunk
    except BlockingIOError:
        pass
    msgs = [_pr.REQ.unpack(raw[i:i + _pr.REQ.size]) for i in range(0, len(raw) - _pr.REQ.size + 1, _pr.REQ.size)]
    assert len(raw) % _pr.REQ.size == 0
    return msgs


def _check_streams(w):
    n = sum(1 for _ in w.epochs)
    ref = ref_streams(n, length=w.starts, sampling=w.sampling, narrow=w.narrow)
    for i, req in enumerate(w.reqs):
        assert req.out == ref[i][: len(req.out)], f"request {i} differs from the reference"


# ---------------------------------------------------------------------------------------------------------------------------------
# (2b) + (3): the whole round as a RUN over the real event_loop_overlap
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("py_after_end", [False, True])
def test_whole_round_run_over_the_real_event_loop_equals_the_reference(L, monkeypatch, caplog, py_after_end):
    """py_after_end False: back-to-back RUNs (a grant end restarts at once, no Python round between); True: one today's round after
    every RUN end (the relay of the last RUN round's bonus / lengths must reach it)."""
    caplog.set_level(logging.INFO)
    s, w = _loop(L, monkeypatch, inject_at=70, max_tokens=160, py_after_end=py_after_end)
    _check_streams(w)
    assert not w.mismatch, w.mismatch[:3]
    run_rounds = [p for p in s.processed if p[1]]
    assert len(run_rounds) >= 0.7 * len(s.processed), (len(run_rounds), len(s.processed))
    # rounds: one epoch per round, consecutive, none twice (RUN rounds included) -- the mapper epoch Python books == the engine round
    assert w.epochs == list(range(EPOCH0, EPOCH0 + len(w.epochs))), w.epochs[:20]
    assert w.m._epoch == EPOCH0 + len(w.epochs)
    assert w.m._alloc_ub_total == 2 * ROWS * BLOCK * len(w.epochs)
    # the window: the round word of every RUN round == the cursor round; the lagged host half once per RUN round
    assert w.g.drains == len(run_rounds) and w.g.rounds_replayed == len(run_rounds)
    assert w.g.rt._cursor.round == 500 + len(w.epochs)
    run_eps = [e for e, wd in zip(w.epochs, w.words) if e not in w.py_rounds]
    run_words = [wd for e, wd in zip(w.epochs, w.words) if e not in w.py_rounds]
    assert run_words == [500 + (e - EPOCH0) for e in run_eps]
    whys = [(e.why, tuple(e.events)) for e in w.runs]
    assert ("boundary", ("new_request",)) in whys, whys
    assert any(e.why == "grant" for e in w.runs), whys
    assert s.admitted_during_run and not any(s.admitted_during_run)  # admission (prefill) only on today's path
    assert all(e.error is None for e in w.runs)
    assert w.verify_runs == len(w.epochs)  # the verify ran exactly once per round
    assert any("FORMHP-CXXRUN stage=run ON" in m for m in caplog.messages)
    if py_after_end:
        assert len(w.py_rounds) >= len(w.runs), (len(w.py_rounds), len(w.runs))  # a today's round behind every RUN end


def _card_idle_attempt(L, monkeypatch, gpu, launch):
    res = {}
    for run_on in (True, False):
        for sched in (0.0, 0.015):
            s, w = _loop(L, monkeypatch, run_on=run_on, sched_s=sched, gpu_s=gpu, launch_s=launch, max_tokens=90)
            _check_streams(w)
            st = w.stamps[3:-2]
            gaps = sorted(st[i + 1][0] - st[i][1] for i in range(len(st) - 1))
            res[(run_on, sched)] = (gaps[len(gaps) // 2], (st[-1][1] - st[0][0]) / len(st))
    return res


def _card_idle_holds(res, gpu):
    (g0, _p0), (g1, p1) = res[(True, 0.0)], res[(True, 0.015)]
    (c0, _q0), (c1, q1) = res[(False, 0.0)], res[(False, 0.015)]
    return (g0 < 0.004 and g1 < 0.004 and abs(g1 - g0) < 0.003 and p1 < gpu + 0.006) and (c1 - c0 > 0.004 and q1 > gpu + 0.004)


def test_card_idle_does_not_depend_on_the_scheduler_with_the_run(L, monkeypatch):
    # item 12 / builder 06.11. (flaky in multi-file batteries on a shared box: 24 slots, other sessions' load): the claim is a WALL-CLOCK measurement of a
    # real engine thread; load only ADDS gaps and thread delays, so the measurement is repeated until the (unchanged) bounds hold -- polling on the
    # condition, not on a fixed time. A real defect (the card waiting for the scheduler) fails every attempt; the bounds are the same as before.
    gpu, launch = 0.020, 0.012
    for attempt in range(4):
        res = _card_idle_attempt(L, monkeypatch, gpu, launch)
        print("CXXRUN-S2B2-GAPS", attempt, {k: (round(v[0] * 1e3, 2), round(v[1] * 1e3, 2)) for k, v in res.items()})
        if _card_idle_holds(res, gpu):
            break
    (g0, _p0), (g1, p1) = res[(True, 0.0)], res[(True, 0.015)]
    (c0, _q0), (c1, q1) = res[(False, 0.0)], res[(False, 0.015)]
    assert g0 < 0.004 and g1 < 0.004 and abs(g1 - g0) < 0.003, res
    assert p1 < gpu + 0.006, res
    assert c1 - c0 > 0.004 and q1 > gpu + 0.004, res


@pytest.mark.parametrize("hold", [1, 0])
def test_hold_prev_keeps_round_f_minus_1_slot_until_round_f_is_consumed(L, hold):
    """The ordering the start must keep: today's path pops round F-1's result AFTER the RUN started (it reads its ring slot); the
    engine must not reuse that slot (round F + ring - 1 writes slot (F-1) % ring) before round F is consumed. hold_prev=1: it waits;
    hold_prev=0 (the mutant direction): round F+7 overwrites the slot while nobody consumed anything."""
    w = World(L)
    try:
        offer = None
        _armed(w)
        F = w.m._epoch
        w.drv.drain()
        marker = w.ring.tokens(F - 1, ROWS).clone()
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        drv, pid, F2, grant = offer
        assert F2 == F
        drv.on_round = lambda o: None
        drv.grant(100)
        assert drv.start(pid, F, grant=20, hold_prev=hold)
        # nobody consumes. item 12 (flaky on the loaded test box): a fixed 300 ms is no guarantee that the engine thread ran 8 rounds -- the mutant direction (hold_prev=0) POLLS for the
        # overwrite (bounded 10 s); the held direction waits the same 300 ms and still must not have advanced past F + 7
        if hold:
            time.sleep(0.3)
        else:
            t_end = time.monotonic() + 10.0
            while time.monotonic() < t_end and (w.eng.next_round() < F + 8 or torch.equal(w.ring.tokens(F - 1, ROWS), marker)):
                time.sleep(0.005)      # next_round counts when the round is QUEUED; the sim stream writes the slot a moment later: poll the slot too
        nxt = w.eng.next_round()
        same = torch.equal(w.ring.tokens(F - 1, ROWS), marker)
        if hold:
            assert nxt <= F + 7 and same, (nxt, F)
        else:
            assert nxt >= F + 8 and not same, (nxt, F)
        end = drv.finish(timeout_s=30.0)
        assert end.error is None
        w.run.end(w.batch, end)
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# the NORMAL case of the NF boot profile inside the RUN (230cx: by=ple_stage / by=sampling were refusals of the normal case)
# ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("feat", ["ple", "sampling", "narrow", "all"])
def test_normal_case_ple_sampling_adaptk_run_inside_the_run(L, monkeypatch, caplog, feat):
    """The real event_loop_overlap with the autonomous PLE stage (the RUN posts the round's windows + seq + flag + expect itself, the
    native note announces the affine round number, the disarm after the verify), sampling (the selector sample present, the accept moved
    by the round RNG word the recorded tail advances on the device) and a narrowed adaptive-K window (the frozen row mask H2D per round,
    the accept resets it) -- tokens equal the reference byte for byte, today's rounds between the RUNs number on without a gap."""
    caplog.set_level(logging.INFO)
    kw = dict(ple=feat in ("ple", "all"), sampling=feat in ("sampling", "all"), narrow=feat in ("narrow", "all"))
    s, w = _loop(L, monkeypatch, inject_at=70, max_tokens=160, py_after_end=True, **kw)
    try:
        _check_streams(w)
        assert not w.mismatch, w.mismatch[:3]
        run_rounds = [p for p in s.processed if p[1]]
        assert len(run_rounds) >= 0.6 * len(s.processed), (len(run_rounds), len(s.processed))
        assert w.epochs == list(range(EPOCH0, EPOCH0 + len(w.epochs)))
        msgs = [m for m in caplog.messages if "OFF by=" in m]
        assert not any(f"by={x}" in m for m in msgs for x in ("ple", "sampling", "adaptk")), msgs
        if kw["ple"]:
            notes = _pipe_seqs(w)
            seqs = [m[1] for m in notes]
            assert all(m[0] == 5 and m[3] == ROWS and (m[4] & 0xFFFF) == 2 + BLOCK and (m[4] >> 32) == 0 for m in notes)
            assert seqs == list(range(1, len(w.epochs) + 1)), seqs[:20]   # one announcement per round, RUN and today's, no gap
            assert w.ple_seen == seqs                                     # the round the gate expects == the announced round
        if kw["sampling"]:
            assert int(w.rng[0]) == len(w.epochs)                         # one RNG step per round, on the device
        # formhp-cxxnopy-1105: every decode round outside the RUN is a named DEFECT -- here only the warm-up's first round (no verify
        # start seen yet) and the test's own injected refusal behind each RUN end
        dfx = [m for m in caplog.messages if "DEFECT not_in_run" in m]
        assert dfx and all(("reason=key_unarmed" in m or "reason=side_read" in m) for m in dfx), dfx[:3]
        assert any(f"runs_{t}" in w.run.counts for t in ("ple", "sampling", "ak") if kw[{"ak": "narrow"}.get(t, t)])
    finally:
        import os as _os

        _os.close(w.pipe_r)
        w.pipe_w.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# (3) the offer: named refusals, gate parameters, KV reservation
# ---------------------------------------------------------------------------------------------------------------------------------
def _armed(w):
    """The state right after an armed engine tail round of the batch (what the offer requires). The refusal tests pin the SAME-batch
    path: the key has no lead span here (the lead path -- a changed batch -- has its own test)."""
    w.te.lead = None
    w.run_round(w.batch)
    w.batch.spec_info = FakeNDI(w.w._draft_chain.pending)
    w.batch.spec_info.future_indices = w.batch.req_pool_indices


@pytest.mark.parametrize("mut,why", [
    (lambda w: setattr(w.batch, "has_grammar", True), "grammar"),
    (lambda w: setattr(w.batch, "return_logprob", True), "logprob"),
    (lambda w: setattr(w.batch, "return_hidden_states", True), "hidden"),
    (lambda w: setattr(w.w, "_cxxrun_prev", (DKEY, "sampling_adjust")), "sampling_adjust"),
    (lambda w: setattr(w.w, "_cxxrun_prev", (DKEY, "ple_host")), "ple_host"),
    (lambda w: setattr(w.w, "_cxxrun_prev", (DKEY, "eager")), "eager"),
    (lambda w: setattr(w.w, "_cxxrun_prev", None), "key_unarmed"),
    (lambda w: setattr(w.ct, "last_engine_key", None), "key_unarmed"),
    (lambda w: setattr(w.te, "state", "warm"), "key_unarmed"),
    (lambda w: setattr(w.te, "fingerprint", (0, 10 ** 9)), "key_unarmed"),  # a recorded buffer re-allocated since the tail's check
    (lambda w: setattr(w.w, "_cxxrun_prev", ((ROWS, BLOCK, "other"), None)), "key_unarmed"),
    (lambda w: setattr(w.w, "_cxxrun_dcp", True), "dcp_prebuild"),
    (lambda w: setattr(w.w._draft_chain, "pending", None), "no_chain"),
    (lambda w: setattr(w.w._draft_chain, "mode", "selftest"), "no_chain"),
    (lambda w: setattr(w.w, "_fwd_seq", w.w._fwd_seq + 1), "no_chain"),
    (lambda w: setattr(w.batch, "spec_info", FakeNDI()), "no_chain"),
    (lambda w: setattr(w.run, "side_read_fn", lambda: True), "side_read"),
    # §13.5: a low bound is no refusal (boundary exact read / reclaim); only an EXHAUSTED pool is (every slot live this round)
    (lambda w: (_fill_mapper(w.m, 0, MAPPER_SLOTS - 1), setattr(w.m, "_epoch", w.m._epoch + 1),
                w.m._slot_epoch.fill_(w.m._epoch), setattr(w.m, "_host_free_lb", 0)), "mapper_bound"),
    (lambda w: setattr(w.reqs[1].sampling_params, "max_new_tokens", 0), "length"),  # §18: a row AT its max_new end (near it: runs into it)
    (lambda w: setattr(w.w.model_runner.req_to_token_pool, "req_to_token", torch.zeros(8, 230)), "length"),
])
def test_named_refusals_leave_the_kv_untouched(L, mut, why, caplog):
    caplog.set_level(logging.INFO)
    w = World(L)
    try:
        _armed(w)
        alloc = [r.kv_allocated_len for r in w.reqs]
        mut(w)
        got = w.run.offer(w.batch)
        assert got == why, got
        assert [r.kv_allocated_len for r in w.reqs] == alloc and w.run.cur is None
        assert any(f"stage=run OFF by={why}" in m for m in caplog.messages)
    finally:
        w.close()


def test_chain_dtype_and_track_boundary_refusals(L):
    w = World(L, dtype_bonus=torch.int32)
    try:
        _armed(w)
        assert w.run.offer(w.batch) == "chain_dtype"
    finally:
        w.close()
    w = World(L, track=True, interval=256)
    try:
        _armed(w)  # §13: right below a track boundary the run is OFFERED (one crossing per run); the gate stops before the second
        w.reqs[1].kv_committed_len = 256 - 8 - 2 * BLOCK
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        assert int(offer[0].gate.max_len[1]) <= 511 and int(offer[0].gate.max_len[1]) > 256
        w.run.cancel(w.batch)
    finally:
        w.close()


def test_offer_gate_parameters_and_kv_reservation(L):
    w = World(L, track=True, interval=256)
    try:
        _armed(w)
        w.reqs[0].sampling_params.max_new_tokens = 150
        w.reqs[0].sampling_params.stop_token_ids = [7, 11]
        w.reqs[1].eos_token_ids = [2]
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        drv, pid, F, grant = offer
        assert F == w.m._epoch and dfr.RUN_PID_BEGIN <= pid < dfr.RUN_PID_END and grant == 12
        lag = drv.lag
        rd = 2 * BLOCK
        assert w.batch.spec_info.reserves == [rd + (grant + lag) * BLOCK]
        c0, c1 = w.reqs[0].kv_committed_len, w.reqs[1].kv_committed_len
        tb1 = (c1 // 256 + 2) * 256 - 1  # §13: the first boundary may be crossed, the second not
        # §18: max_new_tokens is a logical end -- the gate ends the run in the round whose lagged length reaches it (end + reserve - 1)
        assert list(drv.gate.max_len)[:2] == [min(w.reqs[0].kv_allocated_len, 100 + 150 + BLOCK * (lag + 1) - 1,
                                                  (c0 // 256 + 2) * 256 - 1),
                                              min(w.reqs[1].kv_allocated_len, tb1)]
        assert int(drv.gate.reserve) == BLOCK * (lag + 1) and int(drv.gate.mapper_per_round) == 2 * ROWS * BLOCK
        assert int(drv.gate.mapper_lb) == w.m._host_free_lb and w.m.drains >= 1
        assert [int(drv.gate.stop_ids[i]) for i in range(int(drv.gate.n_stop))] == [7, 11, 2]
        names = [op.name for op in drv.programs[pid].ops]
        i_chain = names.index("chain.prep.seq_lens")
        assert names[:4] == ["run.pause", "run.backpressure", "run.lag", "gate.steady"]  # §14: the boundary pause first
        assert names.index("fwl.pre.round") < i_chain < names.index("seg.prep") < names.index("graph.verify") < names.index("seg.tail")
        assert names[-1] == "ring.seq"
        assert {"chain.prep.bonus_tokens", "chain.prep.req_pool_indices", "chain.tail.prefix_lens", "chain.tail.seq_lens_pre_verify",
                "chain.tail.seq_lens"} <= set(names)
        assert not any(op.kind in (rl.OP_SYNC,) for op in drv.programs[pid].ops)
        w.run.cancel(w.batch)
        assert w.run.cur is None
    finally:
        w.close()


def test_engine_error_disables_the_run_and_aborts_the_batch_by_name(L):
    w = World(L)
    try:
        _armed(w)
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str)
        end = rr.RunEnd(status="error", why="-", why_row=-1, why_value=0, events=[], first_round=offer[2], rounds=1, next_round=offer[2] + 1,
                        error="op 7 (seg.tail) code 77")
        assert w.run.end(w.batch, end) is None
        assert all(r.aborted and "engine error" in r.aborted for r in w.reqs)
        _armed(w)
        assert w.run.offer(w.batch) == "disabled"
    finally:
        w.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# (4) the §3b instruments under RUN
# ---------------------------------------------------------------------------------------------------------------------------------
def test_standard_instruments_keep_writing_under_run(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    from flliper.srt import feature_effect as fe
    from flliper.srt import formhp_dstep as ds
    from flliper.srt import formhp_roundgap as rg
    from flliper.srt.managers.scheduler_components import decode_host_split as h58

    fe.reset_for_tests()
    rg.reset_for_tests()
    monkeypatch.setattr(rg, "EVERY", 4)
    ds.install(every=4)
    split = h58.DecodeHostSplit(rank=0, period=4, probe=object())
    split.probe = None
    h58.register_active(split)
    try:
        s, w = _loop(L, monkeypatch, max_tokens=120)
        _check_streams(w)
        run_rounds = [p for p in s.processed if p[1]]
        assert len(run_rounds) >= 8
        msgs = caplog.messages
        dl = [m for m in msgs if m.startswith("FORMHP-DSTEP") and "run_period_ms=" in m]
        assert dl, "FORMHP-DSTEP silent under RUN"
        assert any(f"rows={ROWS * BLOCK}" in m for m in dl), dl[:2]
        assert any("DECODE-HOST-SPLIT rank=0 tag=run" in m for m in msgs), "DECODE-HOST-SPLIT silent under RUN"
        assert any("FORMHP-ROUNDGAP tag=run" in m for m in msgs), "FORMHP-ROUNDGAP silent under RUN"
        assert w.g.drains == len(run_rounds)  # the window's drain -> FORMHP-ROUND collector, once per RUN round
        f = fe._FEATURES[rr.FE_NAME]
        assert f.samples.get(f"period_ms_bs{ROWS}") and f.samples.get("metric") and f.samples.get("host_ms")
        best = rr.best_round_ms(ROWS)
        assert abs(f.samples["metric"][0] - (f.samples[f"period_ms_bs{ROWS}"][0] - best)) < 1e-9
        verdict, text, _ = rr._fe_verdict(f, 60.0)
        assert f"vs best {best:.1f}" in text and verdict in ("OK", "BELOW_BEST")
        assert rr.best_round_ms(1) == 17.5 and rr.best_round_ms(6) == 37.9
    finally:
        h58.register_active(None)
        ds._ACTIVE = None


# ---------------------------------------------------------------------------------------------------------------------------------
# DfFull: the block prep in the prep self-test (extra statics + compare buffers)
# ---------------------------------------------------------------------------------------------------------------------------------
def test_prep_selftest_takes_the_block_prep_statics_and_compares_its_buffers(L, monkeypatch):
    from flliper.srt.speculative import formhp_df_full as dff
    from flliper.srt.speculative import formhp_record_reads as rrd
    from flliper.srt.speculative import formhp_round_record as rrec

    class FakeRec:
        def __init__(self, name, round_no, ring, **_k):
            self.prog, self.words = rl.Program(), []

        def __enter__(self):
            rrec._TLS.rec = self
            return self

        def __exit__(self, *e):
            rrec._TLS.rec = None
            return False

        def program(self):
            p = rl.Program()
            for op in self.prog.ops:
                p.add(op)
            return p

        def describe(self):
            return "fake"

        def undo_host_sets(self):
            pass

    class NoFence:
        def __enter__(self):
            return self

        def __exit__(self, *e):
            return False

    monkeypatch.setattr(rrec, "Recorder", FakeRec)
    monkeypatch.setattr(rrd, "HostInputFence", NoFence)
    monkeypatch.setattr(dff, "_SNAP_DEVICE", "cpu")
    dff._PENDING.clear()
    for baked in (False, True):
        drv = rl.HostSimDriver()
        eng = rl.Engine(drv, ring=8, L=L, spin_timeout_ns=int(5e9))
        runner = types.SimpleNamespace(buffers=types.SimpleNamespace(x=torch.zeros(2, dtype=torch.int64)), attn_backend=None)
        blk = torch.zeros(2, dtype=torch.int64)  # the worker's block ids buffer (the block prep writes it)
        batch = types.SimpleNamespace(seq_lens=torch.tensor([10, 20]), req_pool_indices=torch.tensor([0, 1]))
        di = types.SimpleNamespace(bonus_tokens=torch.tensor([5, 6]))
        st = dff.DfFull(types.SimpleNamespace(), lambda: eng)
        st.warmup = 1

        def record_fn():
            rec = rrec.active()
            b, sl = di.bonus_tokens, batch.seq_lens  # the statics while recording
            src = (b.clone(),) if baked else (b,)
            rec.prog.add(rl.Op(rl.OP_GRAPH, a=drv.register(lambda: (blk.copy_(src[0]), runner.buffers.x.copy_(sl))), name="seg.blockprep"))
            rec.prog.add(rl.Op(rl.OP_GRAPH, a=drv.register(lambda: None), name="graph.verify"))

        for k in range(5):
            batch.seq_lens = torch.tensor([10 + k, 20 + k])
            di.bonus_tokens = torch.tensor([5 + k, 6 + k])
            blk.copy_(di.bonus_tokens)  # Python's block prep
            runner.buffers.x.copy_(batch.seq_lens)  # Python's load_batch
            if st.pending is not None:
                st.set_live([batch.seq_lens, batch.req_pool_indices, di.bonus_tokens], [("worker.block_ids", blk)])
            p = dff.active_for(runner)
            if p is not None:
                p.after_load(runner, batch)
            assert torch.equal(blk, di.bonus_tokens)  # the replay reads Python's bytes either way
            st.after_verify(DKEY, batch, runner, record_fn, 0, extra_items=[(di, "bonus_tokens")])
        e = st.entries[DKEY]
        if baked:
            assert e.state == "dead" and "worker.block_ids" in e.dead, e.dead
        else:
            assert e.state == "pass" and e.static_names == ["seq_lens", "req_pool_indices", "bonus_tokens"], (e.state, e.dead)
            assert st.entry(DKEY) is e and e.pid == dff.PREP_PID_BEGIN
        eng.close()
        dff._PENDING.clear()


# ---------------------------------------------------------------------------------------------------------------------------------
# source wiring of the real worker
# ---------------------------------------------------------------------------------------------------------------------------------
def test_source_wiring_of_the_real_worker():
    from flliper.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    for name in ("cxxrun_offer", "cxxrun_result", "cxxrun_end", "cxxrun_cancel", "cxxrun_boundary"):
        assert callable(getattr(DFlashWorkerV2, name, None)), name
    src = inspect.getsource(DFlashWorkerV2.forward_batch_generation)
    i_def = src.index("def _block_prep():")
    i_call = src.index("        _block_prep()\n")
    i_dcp = src.index("dcp_verify_prebuilt = (")
    assert i_def < i_call < i_dcp
    rec = src[src.index("def _dff_record():"):src.index("_dff.after_verify(")]
    assert rec.index("_block_prep()") < rec.index("draft_tokens[:, 0].copy_(block_ids[:, 0])") < rec.index("_verify_prep(rebuild_track=False)")
    assert '_dff_extra = [(draft_input, "bonus_tokens")]' in src and "extra_items=_dff_extra" in src
    assert src.index("_dff_pre.set_live(") < src.index("target_out = self.target_worker.forward_batch_generation(")
    assert 'self.__dict__["_cxxrun_prev"] = (_dff_key, _dff_by)' in src
    assert "if rebuild_track:\n                prepare_mamba_track_for_verify(batch)" in src
    assert "reserve_override" in inspect.signature(DFlashDraftInputV2.prepare_for_decode).parameters
    ssrc = inspect.getsource(rs.try_start)
    assert "hold_prev=1" in ssrc and "_forward_ctx(sched)" in ssrc
    lsrc = inspect.getsource(rs.loop_step)
    assert "_relay_end(sched, batch, ndi)" in lsrc                                   # 230v7j: the relay lives in _relay_end (the batch the outputs belong to)
    rsrc = inspect.getsource(rs._relay_end)
    assert "relay(fi, _relay_result(ndi))" in rsrc and "batch.spec_info = ndi" in rsrc


# ---------------------------------------------------------------------------------------------------------------------------------
# formhp-cxxnopy-1105: a Python round is a DEFECT, never silent --------------------------------------------------------------------------------------------------------------------------------
# -
def test_python_round_is_a_named_defect_with_feature_effect(caplog):
    from flliper.srt import feature_effect as fe
    from flliper.srt.speculative import formhp_cxx_tail as ct

    fe.reset_for_tests()
    ct.reset_defect_for_tests()
    t = ct.CxxTail(types.SimpleNamespace(block_size=BLOCK))
    caplog.set_level(logging.INFO)
    t._no("chain_not_armed")
    t._no("chain_not_armed")
    t._no("warmup")
    lines = [m for m in caplog.messages if "FORMHP-CXXLOOP DEFECT python_round" in m]
    assert len(lines) == 2 and "reason=chain_not_armed n=1 total=1" in lines[0] and "reason=warmup n=1 total=3" in lines[1], lines
    f = fe._FEATURES[ct.PY_FE]
    from flliper.srt.speculative import formhp_pyshare as _ps   # formhp-pyshare-1109: the share is COUNTED (py_live), folded by the FE collector

    _ps._fold()
    assert f.counters.get("py_live") == 3.0 and f.hyp.target == 0.0
    ct.reset_defect_for_tests()


# ---------------------------------------------------------------------------------------------------------------------------------
# §13: track crossings and the swap cascade INSIDE the RUN (230bw / 989c: both the normal case) -- 0 rounds outside the RUN
# ---------------------------------------------------------------------------------------------------------------------------------
def _not_in_run(caplog):
    return [m for m in caplog.messages if "DEFECT not_in_run" in m and "reason=key_unarmed" not in m]


def test_track_crossings_run_inside_the_run_and_write_the_right_ping_pong_row(L, monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    s, w = _loop(L, monkeypatch, max_tokens=160, track=True, interval=32)
    try:
        _check_streams(w)
        assert not w.mismatch
        assert w.host_crossings and w.track_writes == w.host_crossings, (w.track_writes[:6], w.host_crossings[:6])
        run_rounds = [p for p in s.processed if p[1]]
        assert len(run_rounds) >= 0.8 * len(s.processed), (len(run_rounds), len(s.processed))
        assert not _not_in_run(caplog), _not_in_run(caplog)[:3]
        assert not any("by=track_boundary" in m for m in caplog.messages)
    finally:
        import os as _os

        _os.close(w.pipe_r)
        w.pipe_w.close()


@pytest.mark.parametrize("below", range(1, 2 * BLOCK + 2))
def test_a_run_that_begins_just_below_a_track_point_leaves_the_state_the_host_hands_on(L, monkeypatch, caplog, below):
    """nemochonk-1224 (the lists of 24 marks at 208 000 tokens, D log 24.12.): an answer began 5 tokens below a multiple of 256 and ended 3 behind the next one. The bound counted from the
    length the card may have reached (host + one block), so it passed over the point at 5 and the RUN crossed TWO: the card wrote both states into the one row the RUN was started with, the host
    turned its two rows twice and handed the tree the other one -- the state at the prompt's last page, a question and a whole answer old, under the name of the last point. The next question went
    on from there and copied older lines of its own lists. For every start below a point: the row the card wrote is the row the host hands on."""
    caplog.set_level(logging.INFO)
    s, w = _loop(L, monkeypatch, max_tokens=160, track=True, interval=32, starts=(256 - below, 320 - 1 - below))
    try:
        _check_streams(w)
        assert not w.mismatch
        for i, r in enumerate(w.reqs):
            card, host = ([x[1:] for x in xs if x[0] == i] for xs in (w.track_writes, w.host_crossings))
            assert len(host) > 1 and card[: len(host)] == host, (i, card, host)
            handed = r.track_slots[1 - r.next_track]                                     # what a finished request gives the tree (get_mamba_ping_pong_keep_idx)
            assert host[-1][0] == handed and all(slot != handed for slot, _at in card[len(host):])      # rounds behind the end write the row nobody gets
        run_rounds = [p for p in s.processed if p[1]]
        assert len(run_rounds) >= 0.8 * len(s.processed), (len(run_rounds), len(s.processed))
        assert not _not_in_run(caplog), _not_in_run(caplog)[:3]
    finally:
        import os as _os

        _os.close(w.pipe_r)
        w.pipe_w.close()


@pytest.mark.parametrize("pause", ["1", "0"])
def test_swap_cascade_ticks_inside_the_run_and_commits_only_at_run_boundaries(L, monkeypatch, caplog, pause):
    """§14 pause=1 (default): the held commit flips at a PAUSED round boundary inside the run (no round in flight, the run goes on);
    pause=0: the §13 way (the run ends at the boundary, end() commits)."""
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_PAUSE", pause)
    reqs = []
    real_rp = rr.RunDriver.request_pause

    def rp(self):
        got = real_rp(self)
        reqs.append((got, int(self.engine.next_round()), self.running, int(self.gate.stop_round)))
        return got

    monkeypatch.setattr(rr.RunDriver, "request_pause", rp)
    s, w = _loop(L, monkeypatch, max_tokens=160, swap_every=5)
    pauses = sum(int(e.driver.pause.waits) for e in w.run.entries.values())
    try:
        _check_streams(w)
        sw = w.g.swap
        assert sw.commits and not any(sw.commits), sw.commits      # commits happened, never with a round in flight
        assert sw.skips.get("run_hold", 0) >= 1                      # held inside a run ...
        if pause == "1":
            assert reqs and pauses >= 2, (reqs, pauses)
            assert not any("swap" in e.events for e in w.runs), [e.events for e in w.runs]  # ... and NO run ended for it
            assert w.run.counts.get("run_boundary_commits", 0) >= 2, w.run.counts
            assert sw.pause_commits >= 2, (sw.pause_commits, sw.commits)  # the flips happened AT the pauses, inside the runs
            assert s.__dict__["_cxxrun"].boundaries >= 2
            assert any("stage=run boundary commit n=1" in m for m in caplog.messages)
        else:
            assert any("swap" in e.events for e in w.runs), [e.events for e in w.runs]  # ... which then ended at a boundary
        run_rounds = [p for p in s.processed if p[1]]
        assert len(run_rounds) >= 0.8 * len(s.processed), (len(run_rounds), len(s.processed))
        assert not _not_in_run(caplog), _not_in_run(caplog)[:3]
        assert not getattr(sw, "_run_hold_commit", False)
    finally:
        import os as _os

        _os.close(w.pipe_r)
        w.pipe_w.close()


def test_real_cascade_commit_entries_are_held_during_a_run():
    """formhp_swap_cascade.CascadeSwapDriver._commit / _commit_part return before touching ANY state while a RUN holds them."""
    from flliper.srt.layers.moe.formhp_swap_cascade import CascadeSwapDriver

    for fn in (CascadeSwapDriver._commit_body, CascadeSwapDriver._commit_part):   # p1cascade wrapped _commit around _commit_body: the HOLD lives in the body
        fake = types.SimpleNamespace(_run_hold_commit=True, skips={}, job=None)  # no state: any further step would raise (p1cascade's _commit READS self.job first)
        fn(fake)
        assert fake._run_commit_wanted is True and fake.skips["run_hold"] == 1



def test_plan_sync_free_alone_is_no_dcp_refusal(L):
    """§13 (230cy: by=dcp_prebuild every round): the profile's PLAN_SYNC_FREE without a prebuilt index is the normal case -- offered."""
    w = World(L)
    try:
        _armed(w)
        assert w.w._plan_sync_free is True and w.w._cxxrun_dcp is False
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        w.run.cancel(w.batch)
    finally:
        w.close()


def test_cxxwarm_runs_on_the_skip_server_warmup_path(monkeypatch):
    """§12.3 / §13 (230cy): the Form B group D boots with --skip-server-warmup -- CXXWARM runs there too, before READY; a BOOT FAIL kills."""
    from flliper.srt.entrypoints import http_server as hs

    st = types.SimpleNamespace(server_status=None)
    monkeypatch.setattr(hs, "_global_state", types.SimpleNamespace(tokenizer_manager=st))
    killed = []
    monkeypatch.setattr(hs, "kill_process_tree", lambda pid: killed.append(pid))
    sa = types.SimpleNamespace(checkpoint_engine_wait_weights_before_ready=False, skip_server_warmup=True, delete_ckpt_after_loading=False,
                               debug_tensor_dump_input_file=None)
    calls = []
    monkeypatch.setattr(hs, "_formhp_cxxwarm_standalone", lambda a: calls.append(a) or True)
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    hs._wait_and_warmup(sa)
    assert calls == [sa] and st.server_status == hs.ServerStatus.Up and not killed
    st.server_status = None
    monkeypatch.setattr(hs, "_formhp_cxxwarm_standalone", lambda a: False)
    hs._wait_and_warmup(sa)
    assert killed and st.server_status is None



def ref_row(bonus, length, r, n=400):
    out = []
    for _ in range(n):
        h = (int(bonus) * 1103515245 + int(length) * 12345 + r * 7 + 11) % (1 << 31)
        c = 1 + h % BLOCK
        t = [(h // 3 + 31 * j) % V for j in range(BLOCK)]
        out.extend(t[:c])
        bonus, length = t[c - 1], length + c
    return out


def test_batch_change_first_round_runs_in_the_run_with_the_lead_draft(L, monkeypatch, caplog):
    """§13.3: request 0 finishes, request C takes its row (new batch object, new rows): the first round of the new batch runs INSIDE a
    RUN -- the lead (the recorded chained-draft span) drafts it from the batch's own FutureMap rows, the statics take the new rows --
    and every token equals the per-request reference; no round outside the RUN."""
    from flliper.srt.managers.scheduler import Scheduler

    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXLOOP_RUN", "1")
    w = World(L, max_tokens=160)
    w.reqs[0].max_tokens = 40
    c = Req(2, 7, 150, 120)
    c.first_bonus = 13
    c.track_slots, c.next_track = [20, 21], 0
    w.change_to = c
    s = StubScheduler(w)
    th = threading.Thread(target=Scheduler.event_loop_overlap, args=(s,), daemon=True)
    th.start()
    th.join(120.0)
    assert not th.is_alive(), "event_loop_overlap did not finish"
    w.close()
    try:
        assert w.changed and c.out, "the change never happened"
        assert not w.mismatch, w.mismatch[:3]                                  # the round after the change drafted from the right inputs
        r0, r1 = w.reqs_all[0], w.reqs_all[1]
        assert r0.out == ref_row(5, 100, 0)[: len(r0.out)]
        assert r1.out == ref_row(9, 200, 1)[: len(r1.out)]
        assert c.out == ref_row(13, 150, 0)[: len(c.out)], (c.out[:8], ref_row(13, 150, 0)[:8])
        assert w.run.counts.get("lead_runs", 0) >= 1
        assert not _not_in_run(caplog), _not_in_run(caplog)[:3]
        assert w.epochs == sorted(w.epochs) and len(set(w.epochs)) == len(w.epochs)   # epochs strictly increasing (one skipped: the lead's)
        assert len(set(w.chain_epochs)) == len(w.chain_epochs), w.chain_epochs     # the lead drafted one epoch back, never on a round's own
    finally:
        import os as _os

        _os.close(w.pipe_r)
        w.pipe_w.close()


# ---------------------------------------------------------------------------------------------------------------------------------
# §13.5 (order 05.11.): a refusal that makes a Python round only for real special cases -- mapper bound, short grants, KV pressure
# ---------------------------------------------------------------------------------------------------------------------------------
def test_low_mapper_bound_is_an_exact_read_at_the_boundary_not_a_python_round(L, monkeypatch, caplog):
    """The CUDA mapper's bound only lags low under a RUN (upper-bound bookings, no snapshot harvest): the gate ends the run on it
    (``mapper``), the next offer reads the exact count at the boundary and starts the next RUN in the same iteration."""
    caplog.set_level(logging.INFO)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXRUN_MAPPER_EXACT", "0")  # §17 off: the pre-§17 behaviour (test_formhp_cxxrun_s17 covers on)
    s, w = _loop(L, monkeypatch, max_tokens=160, mapper_slots=2 * ROWS * BLOCK * 6 + 1, snapshot_lag=True)
    _check_streams(w)
    assert not w.mismatch, w.mismatch[:3]
    st = s.__dict__["_cxxrun"]
    assert "mapper_bound" not in st.fallbacks, st.fallbacks
    assert sum(1 for e in w.runs if e.why == "mapper") >= 3, [(e.why, e.rounds) for e in w.runs]
    assert w.run.counts.get("mapper_exact", 0) >= 3 and w.m.exacts >= 3
    run_rounds = [p for p in s.processed if p[1]]
    assert len(run_rounds) >= 0.7 * len(s.processed), (len(run_rounds), len(s.processed))
    assert any("stage=run boundary mapper_exact n=1" in m for m in caplog.messages)


def test_boundary_reclaim_takes_retained_rows_and_keeps_the_live_windows(L):
    """Exact count short too: the boundary runs the mapper's own LRU reclaim (shortfall, sweep S // 8). After RUN rounds the live
    windows carry the last RUN round's epoch; result() books it as the decode epoch, so they go LAST (never inside the sweep)."""
    w = World(L, mapper_slots=2049)  # sweep S // 8 = 256 > the 150 retained rows: a stale decode epoch would sweep the live windows
    try:
        m = w.m
        g_ret, g_live = _fill_mapper(m, 150, 100)
        _armed(w)
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        drv, pid, F, grant = offer
        # the RUN's rounds touch the live windows with their epoch (the recorded translate); consume three of them
        for r in range(F, F + 3):
            m._slot_epoch[m.map[g_live].long()] = r
            out = types.SimpleNamespace(round=r, tokens=torch.zeros(ROWS, BLOCK, dtype=torch.int64),
                                        commit=torch.ones(ROWS, dtype=torch.int32), nsl=torch.zeros(ROWS, dtype=torch.int64))
            try:
                w.run.result(w.batch, out)
            except Exception:  # noqa: BLE001 -- the result object of the bare world; the mapper bookkeeping ran first
                pass
        assert m._decode_epoch == F + 2 and m._epoch == F + 3
        w.run.cancel(w.batch)
        m._host_free_lb = 0  # the lagging bound
        need = 2 * ROWS * BLOCK * (w.run.lag + 1)
        why = w.run._mapper_boundary(m, need + int(m._counters[0]))  # exact count short by `need`
        assert why == "", why
        assert int((m.map[g_live] >= 0).sum()) == 100, "a live window row was reclaimed"
        assert int((m.map[g_ret] < 0).sum()) >= need
        assert w.run.counts.get("mapper_reclaim") == 1 and m._host_free_lb == int(m._counters[0])
    finally:
        w.close()


def test_short_grants_run_instead_of_refusing(L):
    """Near the req_to_token row end the grant shrinks down to ONE round (MIN_GRANT 1) -- a RUN, not a Python round."""
    assert dfr.MIN_GRANT == 1
    w = World(L)
    try:
        _armed(w)
        rd = 2 * BLOCK
        lag = w.run.lag
        c = max(r.kv_committed_len for r in w.reqs)
        width = c + rd + (lag + 2) * BLOCK  # room for exactly 2 granted rounds (+ lag)
        w.w.model_runner.req_to_token_pool.req_to_token = torch.zeros(8, width)
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        assert offer[3] in (1, 2), offer[3]
        w.run.cancel(w.batch)
    finally:
        w.close()


def test_kv_pressure_shrinks_the_grant_instead_of_refusing(L):
    """prepare_for_decode fails for the full grant's reservation: the offer retries with the grant the pool can pay now."""
    w = World(L)
    try:
        _armed(w)
        rd, lag = 2 * BLOCK, w.run.lag
        pay = sum(max(0, r.kv_committed_len + rd + (3 + lag) * BLOCK - r.kv_allocated_len) for r in w.reqs)
        alloc = types.SimpleNamespace(page_size=1, available_size=lambda: pay, free_group=())
        w.batch.token_to_kv_pool_allocator = alloc

        def install(ndi):
            real = ndi.prepare_for_decode

            def prep(batch, reserve_override=None):
                need = sum(max(0, r.kv_committed_len + int(reserve_override) - r.kv_allocated_len) for r in batch.reqs)
                if need > pay:
                    ndi.reserves.append(("fail", reserve_override))
                    raise RuntimeError(f"KV cache is full: need {need} > {pay}")
                return real(batch, reserve_override)

            ndi.prepare_for_decode = prep
            return ndi

        ndi = install(w.batch.spec_info)
        offer = w.run.offer(w.batch)
        assert not isinstance(offer, str), offer
        assert offer[3] == 3, offer[3]
        assert ndi.reserves[0][0] == "fail" and ndi.reserves[-1] == rd + (3 + lag) * BLOCK
        assert w.run.counts.get("kv_short_grant") == 1
        assert int(offer[0].gate.max_len[0]) <= w.reqs[0].kv_allocated_len
        w.run.cancel(w.batch)
        # not even one round payable: the named refusal stays (today's round + its retract path)
        _armed(w)
        for r in w.reqs:
            r.kv_allocated_len = r.kv_committed_len
        install(w.batch.spec_info)
        pay = 0
        assert w.run.offer(w.batch) == "kv_reserve"
    finally:
        w.close()


def test_swap_commit_refusal_is_not_the_normal_case():
    """§13.5 count: the post-wait CPU-row copy (``_prerow``) ran 0 times in 989c (prerow=0/0, skips state:4743) and 230bw (0/0,
    state:41733) -- the offer's tick flips any pending part before the RUN; the refusal is left only for a tick that cannot advance."""
    src = inspect.getsource(dfr.DfRun.offer)
    i_tick, i_no = src.index("swap.tick()"), src.index('"swap_commit"')
    assert i_tick < i_no
