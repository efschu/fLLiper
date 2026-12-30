# SPDX-License-Identifier: Apache-2.0
"""v100-prefill-graph-1109 (PASS part): the V100 peer's prefill windows under CUDA graph pieces, never eager. CPU only: the kernels are a protocol stub, the
1Cat ops are small stand-ins of their documented contract (the Triton swiglu runs in the interpreter), the graphs are a recorder.

What these tests pin:
 (1) the ladder (x2 over max_decode_rows) and the bucket choice (ceil; several chunks -> 2048); the peer's restatement equals formhp_rows; the handshake key;
 (2) the PIECE plan: one graph per (layer, bucket), the order of a window = layer-major x chunk-minor = 48 * C replays of the SAME piece graph;
 (3) the expert pass at fixed width: ``prefill_into`` against ``_prefill`` with garbage in the padded rows, the static buffers (no allocation in the pass);
 (4) capture: biggest bucket first, ONE pool (the decode graphs' pool) for all pieces, never the PF2b stage's; a bucket that fails to capture is named;
 (5) the defect path: eager only named + counted (``eager_prefill``), the FEATURE-EFFECT line;
 (6) mutants M1..M4, M6p (pass level), M5p, M7 -- each a real source mutation that the named tests must catch (M5 / M6 proper live in the kernel strand's
     simulator: credit and row count of ``put_pf``).
"""
from __future__ import annotations

import contextlib
import inspect
import os
import re
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_experts as X  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

PEER_SRC = inspect.getsource(P)
EXPERTS_SRC = inspect.getsource(X)
H, K, NSH, IS = X.H, X.K, X.NSH, X.IS


# ======================================================================================================================================
# mutation harness: a REAL source mutation of a module, loaded as a private copy
# ======================================================================================================================================
def mutant(module, old: str, new: str, name: str):
    src = inspect.getsource(module)
    assert src.count(old) == 1, f"mutation anchor not unique ({src.count(old)}x): {old!r}"
    m = types.ModuleType(name)
    m.__file__ = module.__file__
    sys.modules[name] = m
    exec(compile(src.replace(old, new), module.__file__, "exec"), m.__dict__)
    return m


def caught(check, *args, **kw) -> bool:
    """True when ``check`` fails (assertion or exception) -- the mutant is killed."""
    try:
        check(*args, **kw)
    except Exception:  # noqa: BLE001 -- AssertionError and every error a mutation provokes
        return True
    return False


# ======================================================================================================================================
# (1) ladder and bucket choice
# ======================================================================================================================================
@pytest.mark.parametrize("mdr,want", [(8, (16, 32, 64, 128, 256, 512, 1024, 2048)), (48, (64, 128, 256, 512, 1024, 2048)), (64, (128, 256, 512, 1024, 2048))])
def test_the_ladder_doubles_above_the_decode_rows_and_ends_at_the_sub_chunk(mdr, want):
    assert R.prefill_ladder(mdr, 2048) == want
    assert P.prefill_ladder(mdr, 2048) == want
    assert all(b > mdr for b in want) and want[-1] == 2048


def test_the_peer_calls_the_loaded_formhp_rows_functions_not_its_own_copy():
    """formhp-v100bs32-1109 D2 (ONE code): the peer's ``prefill_ladder`` / ``prefill_bucket_for`` are thin wrappers of the functions of ``formhp_rows`` (imported, einecode S2) -- equal everywhere
    because they ARE those functions."""
    for mdr in (1, 8, 16, 33, 48, 63, 64, 100, 1000, 2047):
        assert P.prefill_ladder(mdr, 2048) == R.prefill_ladder(mdr, 2048), mdr
    lad = R.prefill_ladder(48, 2048)
    for dense in list(range(1, 2049, 7)) + [2048, 64, 65, 1024, 1025]:
        for c in (1, 2, 5):
            assert P.prefill_bucket_for(lad, dense, c) == R.prefill_bucket_for(lad, dense, c), (dense, c)
    for fn in (P.prefill_ladder, P.prefill_bucket_for):
        src = inspect.getsource(fn)
        assert "_rows." in src and "while " not in src and "for r in" not in src, fn.__name__
    assert "PF_LADDER_BASE" not in PEER_SRC


def test_M_own_copy_in_the_peer_is_caught(monkeypatch):
    """The loaded function is what answers: a rows module whose function returns a sentinel changes the peer's answer; a peer with its OWN copy would not."""
    rl = P._rows   # the very formhp_rows module object the peer calls
    monkeypatch.setattr(rl, "prefill_ladder", lambda mdr, S: (777, S))
    monkeypatch.setattr(rl, "prefill_bucket_for", lambda lad, dense, n: 778)
    assert P.prefill_ladder(48, 2048) == (777, 2048) and P.prefill_bucket_for((64, 2048), 5, 1) == 778
    own = mutant(P, "        return tuple(_rows.prefill_ladder(max_decode_rows, sub_chunk_rows))",
                 "        return tuple(r for r in (64, 2048))", "peer_owncopy")
    assert own.prefill_ladder(48, 2048) != (777, 2048)             # the mutant ignores the loaded function: the assertion above is what turns red for a copy


def check_bucket_choice(bucket_for):
    lad = (64, 128, 256, 512, 1024, 2048)
    for dense, want in ((49, 64), (64, 64), (65, 128), (300, 512), (512, 512), (513, 1024), (1500, 2048), (2048, 2048)):
        assert bucket_for(lad, dense, 1) == want, (dense, want)       # ceil: the smallest rung that holds the rows
    for dense in (1, 64, 700, 2048):
        assert bucket_for(lad, dense, 2) == 2048 and bucket_for(lad, dense, 8) == 2048   # several chunks always run in 2048


def test_bucket_choice_is_ceil_and_several_chunks_run_in_2048():
    check_bucket_choice(R.prefill_bucket_for)
    check_bucket_choice(P.prefill_bucket_for)


def test_a_chunk_over_the_biggest_bucket_is_a_named_protocol_break():
    with pytest.raises(P.V100PeerError, match="biggest bucket is 2048"):
        P.prefill_bucket_for((64, 2048), 2049, 1)
    with pytest.raises(P.V100PeerError):
        P.prefill_bucket_for((64, 2048), 0, 1)
    with pytest.raises(ValueError):
        R.prefill_bucket_for((64, 2048), 3000, 1)


def test_header_word_split_full_and_compact():
    assert P.split_prefill_header(300) == (300, 300, False)
    assert P.split_prefill_header((1 << 31) | (700 << 16) | 233) == (700, 233, True)
    assert P.split_prefill_header((1 << 31) | (2048 << 16) | 0) == (2048, 0, True)


def test_M1_floor_instead_of_ceil_is_caught():
    def floor_pick(ladder, dense, n_chunks):
        if n_chunks > 1:
            return ladder[-1]
        under = [r for r in ladder if r <= dense]
        return under[-1] if under else ladder[0]          # rows cut: a 65-row chunk in the 64 bucket

    assert caught(check_bucket_choice, floor_pick)
    # formhp-v100bs32-1109 D2: the peer holds no copy any more -- the mutation goes into formhp_rows' own source (the function the peer loads)
    anchor = "    for r in ladder:\n        if int(r) >= int(dense_rows):\n            return int(r)\n    return top\n"
    m = mutant(R, anchor, anchor.replace(">=", ">"), "rows_M1")
    assert caught(check_bucket_choice, m.prefill_bucket_for)           # 64 rows -> 128 is "wrong" only by ceil's definition
    m2 = mutant(R, anchor, anchor.replace("return int(r)\n", "return int(r) // 2 if int(r) > 64 else int(r)\n"), "rows_M1b")
    assert caught(check_bucket_choice, m2.prefill_bucket_for)           # a bucket SMALLER than the rows: the real danger (abgeschnittene Zeilen)


# ======================================================================================================================================
# (1b) the handshake key
# ======================================================================================================================================
def _hs(rank=3):
    import test_formhp_v100_join_1106 as j

    return j._handshake(rank, "/tmp/unused")


def test_the_host_writes_prefill_buckets_and_the_peer_accepts_them():
    hs = _hs()
    assert hs["prefill_buckets"] == list(R.prefill_ladder(hs["geometry"]["max_decode_rows"], hs["geometry"]["prefill_sub_chunk_rows"]))
    v = P.validate_handshake(hs)
    assert v["prefill_buckets"] == tuple(hs["prefill_buckets"])


def test_a_handshake_without_the_key_derives_the_same_ladder():
    hs = _hs()
    want = tuple(hs.pop("prefill_buckets"))
    assert P.validate_handshake(hs)["prefill_buckets"] == want


@pytest.mark.parametrize("bad", [[2048, 1024], [8, 16, 2048], [16, 32], [16, 16, 2048], [16.0, 2048], [], "x", [True, 2048], [16, 4096]])
def test_a_bad_prefill_bucket_list_is_refused_by_name(bad):
    hs = _hs()
    hs["prefill_buckets"] = bad
    with pytest.raises(P.V100PeerError, match="prefill_buckets"):
        P.validate_handshake(hs)


def test_the_layout_fingerprint_does_not_move_with_the_additive_key():
    hs = _hs()
    fp0 = P.layout_fingerprint(hs)
    hs.pop("prefill_buckets")
    assert P.layout_fingerprint(hs) == fp0


# ======================================================================================================================================
# the recorder: graphs, kernels, library, peer -- all on the CPU
# ======================================================================================================================================
POOL0 = ("pool", "decode")


class Rec:
    cur = None


def emit(fn):
    """Under a recording graph the op is stored (it runs at replay); outside a capture it runs now (a DRY warm-up / an eager call)."""
    if Rec.cur is not None:
        Rec.cur.ops.append(fn)
    else:
        fn()


class FakeGraph:
    made: list = []

    def __init__(self):
        self.ops, self.pool_arg, self.replays = [], "unset", 0
        FakeGraph.made.append(self)

    def capture_begin(self, pool=None):
        self.pool_arg = pool
        Rec.cur = self

    def capture_end(self):
        Rec.cur = None

    def pool(self):
        return self.pool_arg if self.pool_arg not in (None, "unset") else ("pool", id(self))

    def replay(self):
        self.replays += 1
        for fn in self.ops:
            fn()


class FakeEvent:
    """The window's event. Default: nothing to wait for (``_wait_round`` is stubbed). With ``peer`` set it is the DEVICE: ``synchronize`` returns when a HARD word is
    in the mirror (the in-window waits ignore soft ones) and then leaves that word as the abort word, or at the watchdog (``hung``)."""
    peer = None
    hung = False
    WATCHDOG_S = 3.0

    def __init__(self, *a, **k):
        pass

    def record(self, s):
        pass

    def synchronize(self):
        pe = FakeEvent.peer
        if pe is None:
            return
        import time as _t

        t0 = _t.monotonic()
        while _t.monotonic() - t0 < FakeEvent.WATCHDOG_S:
            w = int(pe.words_np[0])
            if w != 0 and (w >> 56) != pe.K.soft_reason:
                pe.h_state[1] = w
                return
            _t.sleep(0.0005)
        FakeEvent.hung = True


class FakeStream:
    cuda_stream = 0

    def synchronize(self):
        pass


class Host:
    """The scripted host: per window a list of chunk descriptors (dense rows, hit rows); logs what the kernels and the pass did."""

    def __init__(self):
        self.window = []        # [(dense, n)] per chunk
        self.log = []           # ("wait"|"pass"|"put", layer, chunk, ...)
        self.partials = {}      # (layer, chunk) -> out rows put to the host
        self.pass_widths = []
        self.expected_c = []    # pf_state[PF_NCHUNKS] as chunk 0 of every layer saw it


def _real_pfkern():
    """formhp-spinwait-1110: the SHARED phase / FLUSH / piece-wait code (formhp_peer_pfkern.py), the module object the peer imports (einecode S2: one instance; NOT
    ``P.load_pfkern_lib()``: the tests replace that with their fake binding)."""
    import importlib

    return importlib.import_module("flliper.srt.layers.moe.formhp_peer_pfkern")


class FakePfKernels:
    """The kernel strand's python module (attach / endpoint / wait_pf / put_pf) as a protocol stub: the chunk index lives in pf_state[PF_K] exactly as the ABI
    says (put_pf advances it, wrapping at PF_N); a drained piece (abort word set) does nothing and leaves n_dev 0. The phase choice, the FLUSH node and the
    piece wait are the REAL shared functions (formhp_peer_pfkern.py); only the driver call (``flush_memop``) and the attribute probe are stubbed."""

    can_flush = False

    def __init__(self, peer, host):
        self.peer, self.host, self.attached, self.endpoints = peer, host, 0, []
        real = _real_pfkern()
        self.PF_PHASES, self.PF_PHASE_ENV = real.PF_PHASES, real.PF_PHASE_ENV
        self.phase_choice = real.phase_choice
        self.wait_piece = real.wait_piece
        self.K = dict(peer.K.K) if hasattr(peer, "K") and hasattr(peer.K, "K") else {}

    def can_flush_remote_writes(self, device_index):
        return self.can_flush

    def attach(self, lib):
        self.attached += 1
        return self

    def endpoint(self, base, **kw):
        ep = types.SimpleNamespace(base=base, pf_state=kw.get("pf_state_ptr", 0), **kw)   # pf_state: the real endpoint's field name (wait_piece reads it)
        self.endpoints.append(ep)
        return ep

    def wait_pf(self, ep, layer, h, ids, w, n_dev, B, phase, stream):
        pe, host = self.peer, self.host

        def run():
            n_dev.fill_(0)
            if int(pe.d_state[1]) != 0:
                return
            k = int(pe.pf_state[P.PF_K])
            if k == 0:
                expect = int(pe.pf_state[P.PF_NCHUNKS])
                host.expected_c.append(expect)
                if expect != 0 and len(host.window) != expect:
                    # the kernel's NCHUNKS_DRIFT: sticky PROTOCOL abort, the diagnostic hdr word = chunk << 32 | n_chunks, first piece error in PF_ERR
                    pe.pf_state[P.PF_ERR] = 2
                    pe.d_state[1] = (pe.K.K["FORMHP_ABORT_PROTOCOL"] << 56) | (1 << 48) | 7
                    pe.d_state[6] = len(host.window)
                    return
                pe.pf_state[1] = len(host.window)
            dense, n = host.window[k]
            assert dense <= B and n <= dense, f"wait_pf: chunk {k} has {dense} dense rows / {n} hit rows, bucket {B}"
            if k < len(host.window) - 1:
                assert dense == 2048, "a non-final chunk has exactly 2048 dense rows"
            h[:n] = (layer * 1000 + k * 10 + torch.arange(n)).to(h.dtype)[:, None] * torch.ones(1, h.shape[1], dtype=h.dtype)
            n_dev.fill_(n)
            host.log.append(("wait", layer, k, B, n, phase))
        emit(run)

    def put_pf(self, ep, layer, out32, n_dev, stream):
        pe, host = self.peer, self.host

        def run():
            if int(pe.d_state[1]) != 0:
                return
            k, N = int(pe.pf_state[P.PF_K]), int(pe.pf_state[1])
            n = int(n_dev[0])
            host.partials[(layer, k)] = out32[:n].clone()
            host.log.append(("put", layer, k, n))
            pe.pf_state[P.PF_K] = 0 if k + 1 == N else k + 1
        emit(run)


class FakeLib:
    """What the peer touches of the experts library: the static buffers (small), prefill_into on them, the maps."""

    def __init__(self, host, slab=2048, hidden=8, with_pf=True):
        S, self.slab, self.host = slab, slab, host
        self.pf_graph = with_pf
        self.pf_h = torch.zeros(S, hidden, dtype=torch.bfloat16)
        self.pf_ids = torch.zeros(S, K, dtype=torch.int32)
        self.pf_w = torch.zeros(S, K, dtype=torch.float32)
        self.pf_n = torch.zeros(1, dtype=torch.int32)
        self.pf_out32 = torch.zeros(S, hidden, dtype=torch.float32)
        self.g2l = torch.zeros(1, 512, dtype=torch.int32)
        self.g2l_seen = []
        if not with_pf:
            self.prefill_into = None

    def prefill_into(self, layer, h, ids, w, n_dev, g2l):
        B = int(h.shape[0])

        def run():
            n = int(n_dev[0])
            self.pf_out32[:B].zero_()
            self.pf_out32[:n] = h[:n].float()
            self.host.pass_widths.append(B)
        self.g2l_seen.append(g2l)
        emit(run)
        return self.pf_out32[:B]


def geometry(**kw):
    base = dict(host_rank=0, peers=(1, 2, 3), hidden_size=8, top_k=K, dtype_bytes=2, max_decode_rows=48, prefill_sub_chunk_rows=2048, buffer_depth=2,
                layers_per_round=48, window_bytes=1 << 20, max_uses_per_window=64, prefill_partial_bytes=4, decode_partial_bytes=2, partial_slot_bytes=4)
    base.update(kw)
    return P.Geometry(**base)


@pytest.fixture
def cpu_cuda(monkeypatch):
    """The torch.cuda names the pass touches, stood in on the CPU."""
    FakeGraph.made = []
    Rec.cur = None
    state = {"free": 10_000}
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "CUDAGraph", FakeGraph, raising=False)
    monkeypatch.setattr(torch.cuda, "Event", FakeEvent, raising=False)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def mem(dev=None):
        state["free"] -= 1                     # every capture takes a MiB off the card: the pool the peer measures
        return (state["free"] << 20, 16 << 30)

    monkeypatch.setattr(torch.cuda, "mem_get_info", mem)
    return state


def make_peer(monkeypatch, *, prefill=True, tiers=(), fmt="nvfp4", form="fast", with_pf=True, mdr=48, g_kw=None):
    p = P.V100Peer.__new__(P.V100Peer)
    host = Host()
    p.host_sim = host
    p.g = geometry(max_decode_rows=mdr, **(g_kw or {}))
    p.rank, p.seat, p.prefill, p.pf_tiers, p.pf_compact = 3, 2, prefill, tuple(tiers), False
    p.sel = types.SimpleNamespace(format=fmt, form=form)
    p.lib = FakeLib(host, with_pf=with_pf)
    p.X = types.SimpleNamespace(prefill_graph_plan=lambda S: {"static": 33 << 20, "pool_est": 12 << 20, "ladder": 6})
    p.v = {"deadline_s": 300.0, "prefill_buckets": P.prefill_ladder(mdr, 2048)}
    ids = P.protocol_constants()
    p.K = types.SimpleNamespace(K=ids, lib=object(), st_hdr=6, soft_reason=0x7D, soft_rows=1, soft_chunks=2, soft_ctrl=3, soft_stop=4)
    p.ep = P.PeerEndpointC()
    p.ep.deadline_ns = 1_000_000_000
    p.dev = torch.device("cpu")
    p.stream = FakeStream()
    p.d_state = torch.zeros(16, dtype=torch.int64)
    p.h_state = torch.zeros(16, dtype=torch.int64)
    p.hs_np = p.h_state.numpy()
    p.words_np = np.zeros(16, np.uint64)
    p.g2l_pf = torch.full((1, 512), -1, dtype=torch.int32) if tiers else None
    p.graph_pool = POOL0
    p.stats = {"rounds": 0}
    pk = FakePfKernels(p, host)
    p._pk = pk
    monkeypatch.setattr(P, "load_pfkern_lib", lambda: pk)
    p._wait_round = lambda rn, ev: None
    monkeypatch.setattr(_real_pfkern(), "flush_memop", lambda handle, addr: host.log.append(("memop",)))
    pk.can_flush = False
    FakeEvent.peer, FakeEvent.hung = None, False
    return p, host


def build(monkeypatch, cpu_cuda, **kw):
    p, host = make_peer(monkeypatch, **kw)
    p._capture_prefill()
    return p, host


def window(p, host, chunks, hdr_chunk=0):
    """One declined window: the header the armed layer-0 wait read -> the serve loop's dispatch. Returns what the dispatch returned."""
    host.window = list(chunks)
    host.log.clear()
    host.partials.clear()
    host.pass_widths.clear()
    host.expected_c.clear()
    dense0, n0 = chunks[0]
    word = dense0 if n0 == dense0 else ((1 << 31) | (dense0 << 16) | n0)
    # what the armed layer-0 wait leaves behind when it declines: the sticky SOFT word in d_state[ABORT] (a window that does not clear it drains every piece)
    p.d_state[1] = (p.K.soft_reason << 56) | (p.K.soft_chunks << 48) | 99
    res = p._serve_prefill_window(5, word, hdr_chunk, len(chunks))
    if res:
        assert host.partials, "the pieces drained: nothing reached the host (the soft decline word was not cleared)"
        assert int(p.d_state[1]) == 0
    return res


# ======================================================================================================================================
# (4) capture: order, ONE pool, naming
# ======================================================================================================================================
def check_capture(p):
    pf = p.pfg
    assert pf.capture_order == [2048, 1024, 512, 256, 128, 64], "the biggest bucket FIRST"
    assert len(pf.graphs) == 48 * 6 and sorted({B for _, B in pf.graphs}) == [64, 128, 256, 512, 1024, 2048]
    pools = {g.pool_arg for g in FakeGraph.made}
    assert pools == {POOL0}, f"every piece is captured into the decode graphs' pool, got {pools}"
    assert p.graph_pool == POOL0 and pf.pool_token == POOL0
    first = [g for g in FakeGraph.made][0]
    assert first.pool_arg == POOL0, "the first piece takes the pool the decode graphs left"


def test_capture_is_big_bucket_first_into_the_decode_pool(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    check_capture(p)
    assert p.pfg.off_why is None and p.pfg.pool_mib > 0 and p.pfg.static_mib == 33


def test_capture_order_per_piece_is_warmup_capture_dry_replay(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    # the DRY warm-up and the DRY replay of every piece drained: nothing reached the host, the state is clean for serving
    assert host.partials == {} and int(p.d_state.abs().sum()) == 0 and int(p.pf_state.abs().sum()) == 0
    assert all(g.replays == 1 for g in FakeGraph.made)


def v100_graphs_over(shared_module):
    """The V100's ``PrefillGraphs`` subclass built over a (mutated) copy of the SHARED pattern module (formhp-pf3080-1110: the class lives in
    formhp_peer_pfpieces.py, the peer only subclasses it with its error type, bucket choice and marks)."""
    class PG(shared_module.PrefillGraphs):
        def __init__(self, layers, ladder, sub_chunk_rows, *, rank=0, emit=print):
            super().__init__(layers, ladder, sub_chunk_rows, bucket_for=P.prefill_bucket_for, rank=rank, emit=emit, error=P.V100PeerError,
                             mark=P.PFGRAPH_MARK, effect_name="v100-pf-graph")
    return PG


def test_M4_pool_none_per_bucket_is_caught(monkeypatch, cpu_cuda):
    m = mutant(P._pfpieces, "                    with capture_ctx(g, pool):\n                        body(L, B)",
               "                    with capture_ctx(g, None):\n                        body(L, B)", "peer_M4")
    monkeypatch.setattr(P, "PrefillGraphs", v100_graphs_over(m))
    p, host = build(monkeypatch, cpu_cuda)
    assert caught(check_capture, p), "a piece captured without the shared pool must be seen"


def test_the_pool_is_never_the_stages(monkeypatch, cpu_cuda):
    """The PF2b stage owns two MemPools of its own and runs concurrently: nothing in the peer's prefill capture may name them."""
    src = inspect.getsource(P.V100Peer._capture_prefill) + inspect.getsource(P.V100Peer._pf_capture_ctx) + inspect.getsource(P.PrefillGraphs.capture)
    assert "stage_svc" not in src and "MemPool" not in src and "mem_pool" not in src


def test_the_decode_capture_hands_its_pool_on():
    src = inspect.getsource(P.V100Peer._capture)
    assert "self.graph_pool = pool" in src
    init = inspect.getsource(P.V100Peer.__init__)
    assert init.index("self._capture(v[\"buckets\"])") < init.index("self._capture_prefill()") < init.index("self._start_stage")


def test_a_bucket_that_fails_to_capture_is_named_and_the_others_stay(monkeypatch, cpu_cuda):
    p, host = make_peer(monkeypatch)
    orig = p._piece_body

    def body(L, B):
        if B == 512 and L == 7:
            raise RuntimeError("cudaErrorStreamCaptureInvalidated")
        return orig(L, B)

    p._piece_body = body
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    p._capture_prefill()
    pf = p.pfg
    assert 512 in pf.missing and "cudaErrorStreamCaptureInvalidated" in pf.missing[512]
    assert not any(B == 512 for _, B in pf.graphs) and sorted({B for _, B in pf.graphs}) == [64, 128, 256, 1024, 2048]
    assert any("FORMHP-V100-PFGRAPH FALLBACK next-larger (bucket 512" in s for s in logs)
    # formhp-v100eagerlive-1110: the boot line names the bucket that was not captured and who serves its windows
    assert any("PFGRAPH NOT-CAPTURED" in s and "buckets=[512]" in s and "-> served by 1024" in s for s in logs), logs
    # the window of that bucket runs in the next larger CAPTURED bucket (1024), under the graph: NOT eager; a 2048 window still runs under its own graph
    assert window(p, host, [(300, 300)]) is True and pf.stats["eager_prefill"] == 0 and pf.stats["bucket_up"] == 1 and pf.stats["hist"] == {1024: 1}
    # review of eagerlive (N2): the DIRECT proof of the padding -- the expert pass of every layer ran at the width 1024 and the partial that went back has the 300 rows
    assert {B for B in host.pass_widths} == {1024} and len(host.pass_widths) == 48
    assert all(int(host.partials[(L, 0)].shape[0]) == 300 for L in range(48)), "padded rows are cut before the partial goes back"
    assert window(p, host, [(2048, 2048), (100, 100)]) is True and pf.stats["eager_prefill"] == 0 and pf.stats["bucket_up"] == 1
    assert any("PFGRAPH UP" in s and "bucket 512 runs in the captured bucket 1024" in s for s in logs)


def test_the_biggest_bucket_failing_refuses_the_join_by_name(monkeypatch, cpu_cuda):
    """formhp-v100eagerlive-1110: bucket 2048 (S) has no larger bucket to fall back to -- its windows would run eager, so the peer is refused instead."""
    p, host = make_peer(monkeypatch)
    orig = p._piece_body

    def body(L, B):
        if B == 2048 and L == 3:
            raise RuntimeError("cudaErrorMemoryAllocation")
        return orig(L, B)

    p._piece_body = body
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    with pytest.raises(P.V100PeerError, match=r"PFGRAPH REFUSED: prefill bucket 2048 .*cudaErrorMemoryAllocation.*refused"):
        p._capture_prefill()
    assert any("PFGRAPH REFUSED rank=" in s and "bucket 2048" in s for s in logs)
    assert any("NOT-CAPTURED" in s and "NONE (join refused)" in s for s in logs)


# ======================================================================================================================================
# (2) the pieces of a window: 48 x C replays of the same graph, in the host's order
# ======================================================================================================================================
def test_a_three_chunk_window_is_48_x_3_replays_of_the_2048_pieces(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    for g in FakeGraph.made:
        g.replays = 0
    assert window(p, host, [(2048, 2048), (2048, 1500), (900, 800)]) is True
    replayed = [(L, B) for (L, B), g in p.pfg.graphs.items() for _ in range(g.replays)]
    assert sorted(replayed) == sorted((L, 2048) for L in range(48) for _ in range(3)), "48 x 3 pieces of bucket 2048 and nothing else"
    assert all(g.replays == 3 for (L, B), g in p.pfg.graphs.items() if B == 2048) and all(g.replays == 0 for (L, B), g in p.pfg.graphs.items() if B != 2048)
    # the order the host sees: layer-major, chunk-minor -- the chunk index came from the device (PF_K), not from Python
    puts = [(e[1], e[2]) for e in host.log if e[0] == "put"]
    assert puts == P.window_order(48, 3) == [(L, k) for L in range(48) for k in range(3)]
    assert [(e[1], e[2]) for e in host.log if e[0] == "wait"] == puts
    assert p.pfg.stats["pieces"] == 48 * 3 and p.pfg.stats["windows"] == 1 and p.pfg.stats["multi_windows"] == 1
    assert int(p.pf_state[P.PF_K]) == 0, "PF_K wraps to 0 at the end of the window"
    # every chunk's partial carries ITS hit rows (not B rows)
    assert [int(host.partials[(0, k)].shape[0]) for k in range(3)] == [2048, 1500, 800]


@pytest.mark.parametrize("dense,bucket", [(49, 64), (64, 64), (65, 128), (300, 512), (1025, 2048)])
def test_a_single_chunk_window_takes_its_ceil_bucket(monkeypatch, cpu_cuda, dense, bucket):
    p, host = build(monkeypatch, cpu_cuda)
    assert window(p, host, [(dense, dense)]) is True
    assert {B for B in host.pass_widths} == {bucket} and len(host.pass_widths) == 48
    assert p.pfg.stats["hist"] == {bucket: 1}
    assert p.pfg.stats["pad_rows"] == bucket - dense and p.pfg.stats["cap_rows"] == bucket


def test_a_compact_window_serves_its_hit_rows_in_the_dense_bucket(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    assert window(p, host, [(300, 123)]) is True         # compact header: 300 dense rows, 123 hit rows -> bucket 512, 123 rows put
    assert {B for B in host.pass_widths} == {512} and int(host.partials[(10, 0)].shape[0]) == 123


def test_a_chunk_with_no_hit_row_is_still_a_piece(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    assert window(p, host, [(2048, 0), (2048, 0), (10, 0)]) is True
    assert all(int(host.partials[(L, k)].shape[0]) == 0 for L in range(48) for k in range(3))


def test_the_pass_chain_of_a_piece_is_wait_pass_put_on_the_same_n_dev(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    seen = {}
    pk = p._pk
    ow, op = pk.wait_pf, pk.put_pf
    pk.wait_pf = lambda ep, layer, h, ids, w, n_dev, B, phase, stream: (seen.__setitem__("w", n_dev.data_ptr()), ow(ep, layer, h, ids, w, n_dev, B, phase, stream))
    pk.put_pf = lambda ep, layer, out, n_dev, stream: (seen.__setitem__("p", (n_dev.data_ptr(), out.data_ptr())), op(ep, layer, out, n_dev, stream))
    host.window = [(64, 64)]
    p._piece_body(3, 64)
    assert seen["w"] == seen["p"][0] == p.lib.pf_n.data_ptr(), "put_pf reads the n_dev wait_pf wrote"
    assert seen["p"][1] == p.lib.pf_out32.data_ptr(), "put_pf sends the static out32 the pass wrote"


def test_M6p_put_with_another_row_count_than_wait_wrote_is_caught(monkeypatch, cpu_cuda):
    def check():
        p, host = build(monkeypatch, cpu_cuda)
        seen = {}
        pk = p._pk
        op = pk.put_pf
        pk.put_pf = lambda ep, layer, out, n_dev, stream: (seen.__setitem__("p", n_dev.data_ptr()), op(ep, layer, out, n_dev, stream))
        host.window = [(64, 64)]
        p._piece_body(3, 64)
        assert seen["p"] == p.lib.pf_n.data_ptr()

    check()
    m = mutant(P, "        pf.put_pf(ep, L, out, lib.pf_n, st)", "        pf.put_pf(ep, L, out, torch.full((1,), B, dtype=torch.int32), st)", "peer_M6p")
    monkeypatch.setattr(P.V100Peer, "_piece_body", m.V100Peer._piece_body)
    assert caught(check)


def test_a_card_that_can_flush_takes_the_memop_variant_by_default(monkeypatch, cpu_cuda):
    monkeypatch.delenv(_real_pfkern().PF_PHASE_ENV, raising=False)
    monkeypatch.delenv(_real_pfkern().PF_PHASE_ENV_ALIAS, raising=False)
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    p, host = make_peer(monkeypatch)
    p._pk.can_flush = True
    p._capture_prefill()
    assert p.pf_phase == "spin" and "CAN_FLUSH_REMOTE_WRITES=1" in p.pf_phase_why
    assert any(s.startswith("FORMHP-V100-PFGRAPH ON") and "variant 'spin'" in s for s in logs) and not any("PFGRAPH VISIBILITY" in s for s in logs)
    host.log.clear()
    host.window = [(64, 64)]
    p._piece_body(0, 64)
    assert [e[0] for e in host.log] == ["wait", "memop", "wait", "put"]


def test_the_variant_choice_by_card_and_by_override():
    f = _real_pfkern().phase_choice
    assert f("", True)[0] == "spin" and f("", False)[0] == "full" and f("", None)[0] == "full"
    assert "unreadable" in f("", None)[1] and "G6 open" in f("", False)[1] and "G6 open" in f("", None)[1]
    assert f("full", True)[0] == "full" and f("spin", False)[0] == "spin" and f("spin", False)[1].startswith("forced by")
    assert f("bogus", True)[0] == "spin", "an unknown override is ignored, the card decides"


def test_spin_variant_puts_the_flush_memop_between_the_phases(monkeypatch, cpu_cuda):
    monkeypatch.setenv(_real_pfkern().PF_PHASE_ENV, "spin")
    p, host = build(monkeypatch, cpu_cuda)
    assert p.pf_phase == "spin"
    host.log.clear()
    host.window = [(64, 64)]
    p._piece_body(2, 64)
    assert [e[0] for e in host.log] == ["wait", "memop", "wait", "put"]
    assert host.log[0][5] == _real_pfkern().PF_PHASES["spin"] and host.log[2][5] == _real_pfkern().PF_PHASES["copy"], "SPIN, the FLUSH memop node, COPY"


def test_a_card_that_cannot_flush_runs_full_with_the_named_visibility_line(monkeypatch, cpu_cuda):
    monkeypatch.delenv(_real_pfkern().PF_PHASE_ENV, raising=False)
    monkeypatch.delenv(_real_pfkern().PF_PHASE_ENV_ALIAS, raising=False)
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    p, host = make_peer(monkeypatch)
    p._capture_prefill()
    on = [s for s in logs if s.startswith("FORMHP-V100-PFGRAPH ON")]
    assert len(on) == 1 and "piece wait variant 'full'" in on[0] and "CAN_FLUSH_REMOTE_WRITES=0" in on[0] and "pool" in on[0] and "static buffers 33 MiB" in on[0]
    assert "FEATURE-EFFECT" not in on[0], "review D6: the boot line carries no effect-line marker (a watcher parsing by substring would read an empty effect line)"
    vis = [s for s in logs if "PFGRAPH VISIBILITY" in s]
    assert len(vis) == 1 and "no receiver flush, payload visibility relies on writer fence (G6 open)" in vis[0]
    assert p._pk.endpoints[0].base.part_bytes == 4 and p._pk.endpoints[0].base.deadline_ns >= P.PF_MIN_DEADLINE_NS and p._pk.endpoints[0].base.trace is None
    assert p._pk.endpoints[0].compact == 0 and p._pk.endpoints[0].consume_in_put == 0


# ======================================================================================================================================
# (5) the defect path: eager only named and counted
# ======================================================================================================================================
def check_defect_counted(p, host, logs):
    n0 = p.pfg.stats["eager_prefill"]
    assert window(p, host, [(300, 300)]) is False
    assert p.pfg.stats["eager_prefill"] == n0 + 1, "an eager prefill window is COUNTED"
    assert any("FORMHP-V100-PFGRAPH EAGER" in s and "must be 0" in s for s in logs), "and NAMED"


def drop_buckets(p, *buckets):
    """The capture of these buckets failed at the boot (named), their pieces are gone."""
    for B in buckets:
        for key in [k for k in p.pfg.graphs if k[1] == B]:
            del p.pfg.graphs[key]
        p.pfg.missing[B] = "removed by the test"


def test_a_missing_bucket_with_no_larger_captured_one_is_the_named_defect_path_with_its_counter(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    p.pfg.emit = logs.append
    drop_buckets(p, 512, 1024, 2048)   # nothing >= 300 is left (formhp-v100eagerlive-1110: a failed bucket alone is served by the next larger one)
    check_defect_counted(p, host, logs)
    assert p.pfg.stats["eager_why"] == {"bucket 512: removed by the test (no larger captured bucket)": 1}
    n = len([s for s in logs if "PFGRAPH EAGER" in s])
    window(p, host, [(400, 400)])
    assert p.pfg.stats["eager_prefill"] == 2 and len([s for s in logs if "PFGRAPH EAGER" in s]) == n, "named once per reason, counted every time"


def test_M7_a_silent_fallback_without_the_counter_is_caught(monkeypatch, cpu_cuda):
    m = mutant(P, "            pfg.note_eager(why, dense0, n_chunks)\n", "", "peer_M7")
    monkeypatch.setattr(P.V100Peer, "_serve_prefill_window", m.V100Peer._serve_prefill_window)
    p, host = build(monkeypatch, cpu_cuda)
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    drop_buckets(p, 512, 1024, 2048)
    assert caught(check_defect_counted, p, host, logs)


def test_the_grouped_form_gets_no_prefill_graph_in_v1_named(monkeypatch, cpu_cuda):
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    p, host = make_peer(monkeypatch, form="grouped", with_pf=False)
    p._capture_prefill()
    assert p.pfg.graphs == {} and "form=grouped" in p.pfg.off_why and "ptrs rebuilt on swap" in p.pfg.off_why
    assert any("FORMHP-V100-PFGRAPH OFF" in s and "form=grouped" in s and "EAGER defect path, counted" in s for s in logs)
    assert window(p, host, [(300, 300)]) is False and p.pfg.stats["eager_prefill"] == 1
    assert p._pk.attached == 0 and FakeGraph.made == []


@pytest.mark.parametrize("fmt,form", [("int4", "raw"), ("gguf", "raw"), ("fp8", "raw")])
def test_the_raw_forms_are_named_too(monkeypatch, cpu_cuda, fmt, form):
    p, host = make_peer(monkeypatch, fmt=fmt, form=form, with_pf=False)
    p._capture_prefill()
    assert "no prefill_into" in p.pfg.off_why and window(p, host, [(300, 300)]) is False and p.pfg.stats["eager_prefill"] == 1


def test_a_prefill_false_seat_builds_nothing_and_counts_nothing(monkeypatch, cpu_cuda):
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    p, host = make_peer(monkeypatch, prefill=False)
    p._capture_prefill()
    assert p.pfg.off_expected and FakeGraph.made == [] and p._pk.attached == 0
    assert window(p, host, [(300, 300)]) is False, "the eager round refuses a prefill window on this seat by name"
    assert p.pfg.stats["eager_prefill"] == 0, "expected, not a defect"
    assert any("prefill=False seat" in s for s in logs) and not any("EAGER defect path, counted" in s for s in logs)


def test_missing_kernels_are_the_named_defect_path(monkeypatch, cpu_cuda):
    p, host = make_peer(monkeypatch)

    def boom():
        raise FileNotFoundError("formhp_peer_pfkern.py")

    monkeypatch.setattr(P, "load_pfkern_lib", boom)
    p._capture_prefill()
    assert p.pfg.off_why.startswith("kernels: FileNotFoundError") and window(p, host, [(300, 300)]) is False and p.pfg.stats["eager_prefill"] == 1


def test_a_decode_window_without_a_graph_is_not_ours(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    assert window(p, host, [(5, 5)]) is False, "rows <= max_decode_rows, one chunk: the decode strand's branch"
    assert p.pfg.stats["eager_prefill"] == 0 and p.pfg.stats["windows"] == 0
    assert window(p, host, [(48, 48)]) is False and p.pfg.stats["eager_prefill"] == 0
    assert window(p, host, [(49, 49)]) is True


def test_a_declined_request_that_is_not_chunk_zero_is_a_protocol_break(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    with pytest.raises(P.V100PeerError, match="chunk 1"):
        window(p, host, [(2048, 2048), (10, 10)], hdr_chunk=1)


def test_the_serve_loop_asks_the_pieces_before_the_eager_round():
    src = inspect.getsource(P.V100Peer._serve_loop)
    assert src.index("self._serve_prefill_window(") < src.index("self._eager_round(round_no)")
    assert src.count("self._eager_round(") == 1


def test_the_window_arm_clears_the_soft_decline_and_keeps_the_credit_memory(monkeypatch, cpu_cuda):
    def check():
        p, host = build(monkeypatch, cpu_cuda)
        p.d_state[1] = (0x7D << 56) | (2 << 48) | 99             # the soft decline of the armed layer-0 wait
        p.pf_state[P.PF_K] = 3
        p.pf_state[P.PF_RDY] = 1
        for s in range(2):
            p.pf_state[10 + s] = (1 << 32) | (1234 + s)          # PF_PREV_USE[s]: the credit memory across windows
        p.pf_state[7] = 77                                       # a counter
        p._pf_arm_words()
        assert int(p.d_state[1]) == 0 and int(p.pf_state[P.PF_K]) == 0 and int(p.pf_state[P.PF_RDY]) == 0
        assert [int(p.pf_state[10 + s]) for s in range(2)] == [(1 << 32) | 1234, (1 << 32) | 1235] and int(p.pf_state[7]) == 77

    check()


def test_M5p_zeroing_the_whole_state_at_the_window_start_loses_the_credit_memory(monkeypatch, cpu_cuda):
    def check():
        p, host = build(monkeypatch, cpu_cuda)
        p.pf_state[10] = (1 << 32) | 1234
        p._pf_arm_words()
        assert int(p.pf_state[10]) == (1 << 32) | 1234

    check()
    m = mutant(P, "        self.pf_state[PF_K].fill_(0)\n        self.pf_state[PF_RDY].fill_(0)\n", "        self.pf_state.zero_()\n", "peer_M5p")
    monkeypatch.setattr(P.V100Peer, "_pf_arm_words", m.V100Peer._pf_arm_words)
    assert caught(check)


def test_the_window_ends_with_the_abort_word_judged_like_the_eager_waits(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    K_ = p.K.K
    st = [0] * 8
    st[1] = K_["FORMHP_ABORT_PEER_GONE"] << 56
    with pytest.raises(P.V100PeerStop):
        p._pf_window_failed(3, st, P.SHUTDOWN_REASON)
    with pytest.raises(P.V100PeerError, match="host gone"):
        p._pf_window_failed(3, st, "host heartbeat silent")
    st[1] = (K_["FORMHP_ABORT_PROTOCOL"] << 56) | (1 << 48) | 7
    with pytest.raises(P.V100PeerError, match="aborted on the device: FORMHP_ABORT_PROTOCOL"):
        p._pf_window_failed(3, st, None)


def test_the_effect_line_carries_the_four_numbers(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    logs = []
    monkeypatch.setattr(P, "log", logs.append)
    window(p, host, [(300, 300)])
    window(p, host, [(2048, 2048), (50, 50)])
    window(p, host, [(64, 64)])
    line = p.pfg.effect_line()
    for key in ("prefill_graph_pieces=", "eager_prefill=0", "pad_ratio=", "pool_mib=", "FEATURE-EFFECT name=v100-pf-graph", "static_mib="):
        assert key in line, key
    assert "prefill_graph_pieces=192" in line
    assert p.pfg.stats["pieces"] == 48 + 96 + 48
    assert abs(p.pfg.pad_ratio() - ((512 - 300) + (64 - 64)) / (512 + 64)) < 1e-9, "pad ratio from the single-chunk windows (a multi-chunk window pads its last chunk blind)"
    # by COUNT, never by a clock: the first two windows and every 512th
    assert len([s for s in logs if s.startswith("FEATURE-EFFECT name=v100-pf-graph")]) == 2


# ======================================================================================================================================
# (3) the pass at fixed width on the static buffers
# ======================================================================================================================================
E_HELD = [3, 5, 7, 9, 11, 13, 17, 21, 34, 55, 89, 144, 233, 377, 400, 511]


class Fake1Cat:
    """1Cat's grouped ops: per route (row of the sorted order, expert e = its segment of ``offs``) an expert-dependent function; rows >= offs[512] are NEVER written
    (garbage stays garbage), exactly like the sm_70 kernels over ``offs``."""

    def nvfp4_expand_raw_scales_sm70_out(self, *a, **k):
        pass

    def nvfp4_moe_indexed_dense_stage_sm70_out(self, gu, x, rows_idx, offs, dense_ids, p0, p1, ne, k, n, gs):
        nvalid = int(offs[512])
        for e in range(512):
            for r in range(int(offs[e]), int(offs[e + 1])):
                xr = x[int(rows_idx[r])].float()
                gu[r, :160] = (xr[:160] * ((e % 7) + 1) * 0.5 + e * 0.001).half()
                gu[r, 160:] = (xr[160:320] * 0.25).half()
        assert nvalid <= gu.shape[0]

    def nvfp4_moe_dense_stage_sm70_out(self, y, inter, offs, dense_ids, p0, p1, ne, k, n, gs):
        for e in range(512):
            for r in range(int(offs[e]), int(offs[e + 1])):
                y[r] = (inter[r].float().repeat(16) * ((e % 5) + 1)).half()


def fake_unpermute(y, ws, inv, offs64, kk, out):
    nvalid = int(offs64[512])
    out.zero_()
    for t in range(inv.shape[0]):
        acc = torch.zeros(y.shape[1])
        for j in range(inv.shape[1]):
            r = int(inv[t, j])
            if r < nvalid:
                acc += float(ws[t, j]) * y[r].float()
        out[t] = acc.half()


def make_experts(S=32, mod=X, held=E_HELD):
    x = object.__new__(mod.V100Experts)
    x.dev, x.ops, x.interleaved, x.slab, x.pf_graph = torch.device("cpu"), Fake1Cat(), False, S, True
    x.layers, x.experts, x.li = [0], {0: list(held)}, {0: 0}
    g2l = torch.full((1, 512), -1, dtype=torch.int32)
    g2l[0, torch.tensor(held)] = torch.arange(len(held), dtype=torch.int32)
    x.g2l = g2l
    x.ws13, x.ws2 = torch.empty(1), torch.empty(1)
    x.dense_ids = torch.arange(512, dtype=torch.int32)
    x.ptrs = {0: ((torch.zeros(1), torch.zeros(1)), (torch.zeros(1), torch.zeros(1)))}
    dummy = dict(w13=None, c13=None, g13=None, w2=None, c2=None, g2=None)
    x.view = lambda L: dummy
    x._alloc_prefill()
    return x


@pytest.fixture
def fake_experts(monkeypatch):
    monkeypatch.setattr(X, "_unpermute", fake_unpermute)
    # formhp-xid31-1112: these tests drive the PASS with placeholder (None) scale views and 1Cat fakes; the scale expansion they never look at takes the named whole-window
    # fallback (Fake1Cat's no-op op). The occupied-only kernel has its own tests: test_formhp_v100_readers_1112.
    monkeypatch.setenv("FLLIPER_FORMHP_V100_EXPAND_OCC", "0")
    return X


def run_reference_and_piece(x, B, n, seed=1, garbage=True, g2l=None):
    """The same n real rows through the eager ``_prefill`` and through ``prefill_into`` at width B with GARBAGE in the rows [n, B)."""
    gen = torch.Generator().manual_seed(seed)
    S = x.slab
    h = torch.randn(n, H, generator=gen).bfloat16()
    ids = torch.cat([torch.tensor(E_HELD)[torch.randint(0, len(E_HELD), (n, K - 3), generator=gen)], torch.randint(0, 512, (n, 3), generator=gen)], 1).int()
    w = torch.rand(n, K, generator=gen) + 0.05
    ref = x._prefill(0, h, ids, w).clone() if n else torch.zeros(0, H)
    x.pf_h.zero_(), x.pf_ids.zero_(), x.pf_w.zero_()
    x.pf_h[:n], x.pf_ids[:n], x.pf_w[:n] = h, ids, w
    if garbage:
        x.pf_h[n:B] = (torch.randn(B - n, H, generator=gen) * 1e3).bfloat16()
        x.pf_ids[n:B] = torch.randint(-5, 100_000, (B - n, K), generator=gen).int()    # even out-of-range ids: a masked row must never look them up
        x.pf_w[n:B] = torch.rand(B - n, K, generator=gen) * 50
    x.pf_n.fill_(n)
    out = x.prefill_into(0, x.pf_h[:B], x.pf_ids[:B], x.pf_w[:B], x.pf_n, x.g2l if g2l is None else g2l)
    return ref, out


def rel_l2(a, b):
    return float((a.float() - b.float()).norm() / max(float(b.float().norm()), 1e-9))


def check_pass_matches_reference(x):
    for B, n in ((16, 16), (16, 5), (32, 1), (32, 32), (32, 20), (16, 0)):
        ref, out = run_reference_and_piece(x, B, n, seed=B + n)
        assert out.shape == (B, H) and out.dtype == torch.float32
        if n:
            assert rel_l2(out[:n], ref) <= 1e-3 and bool(torch.isfinite(out[:n]).all()), (B, n)
        assert float(out[n:].abs().sum()) == 0.0, f"rows >= n must be zero (B={B}, n={n}): the garbage of the padding must not surface"


def test_prefill_into_matches_prefill_with_garbage_in_the_padding(fake_experts):
    check_pass_matches_reference(make_experts())


def test_the_static_buffers_are_the_ones_the_pass_writes_and_never_move(fake_experts):
    x = make_experts()
    ptrs = {k: getattr(x, k).data_ptr() for k in ("pf_h", "pf_ids", "pf_w", "pf_n", "pf_out32", "pf_skey", "pf_sidx", "pf_rows_idx", "pf_inv", "pf_offs", "pf_offs64")}
    for B, n in ((16, 7), (32, 32), (16, 16), (32, 3)):
        _, out = run_reference_and_piece(x, B, n)
        assert out.data_ptr() == x.pf_out32.data_ptr() and out.untyped_storage().data_ptr() == x.pf_out32.untyped_storage().data_ptr()
    assert {k: getattr(x, k).data_ptr() for k in ptrs} == ptrs, "no static buffer is reallocated by a pass"


def test_the_pass_allocates_none_of_its_statics_in_the_source():
    """Source scan: the piece body, the pass and the enqueue create no tensor by an explicit allocator (temporaries of torch ops live in the graph pool)."""
    pat = re.compile(r"torch\.(empty|zeros|ones|full|arange|tensor|empty_like|zeros_like|ones_like|full_like|randn|rand)\(")
    for fn in (X.V100Experts.prefill_into, P.V100Peer._piece_body, P.PrefillGraphs.enqueue, P.V100Peer._prefill_window, P.V100Peer._serve_prefill_window):
        src = re.sub(r'""".*?"""', "", inspect.getsource(fn), flags=re.S)
        assert pat.findall(src) == [], f"{fn.__qualname__} allocates: {pat.findall(src)}"


def test_the_plan_books_the_static_buffers_and_the_pool():
    # formhp-v100vramconst2-1110: the POOL estimate is its own plan item now (``graph_prefill``: layers x ladder x per piece), the static buffers stay in ``prefill``
    asg = {0: [1, 2]}
    g = X.prefill_graph_plan(2048, layers=len(asg))
    assert 32 <= g["static"] / 2**20 <= 34, g
    pa, pb = X.vram_plan(asg, prefill_graph=True), X.vram_plan(asg, prefill_graph=False)
    assert pa["prefill"] - pb["prefill"] == g["static"]
    assert pa["graph_prefill"] - pb["graph_prefill"] == g["pool_est"] and pb["graph_prefill"] == 0
    assert pa["total"] - pb["total"] == g["static"] + g["pool_est"]
    assert X.vram_plan(asg)["prefill"] == pa["prefill"], "booked by default (a fast-form seat that serves prefill)"


def test_M2_the_n_dev_mask_removed_is_caught(monkeypatch, fake_experts):
    check_pass_matches_reference(make_experts())
    m = mutant(X, "        ok = self.pf_tok[:B] < n_dev ", "        ok = self.pf_tok[:B] < 1 << 30 ", "experts_M2")
    monkeypatch.setattr(m, "_unpermute", fake_unpermute)
    assert caught(check_pass_matches_reference, make_experts(mod=m))


def test_M3_pieces_captured_with_the_decode_map_miss_the_mirrored_experts(monkeypatch, cpu_cuda):
    """A mirror holder (S5d): the prefill view gives experts the decode view does not. The piece must read g2l_pf."""
    def check():
        p, host = build(monkeypatch, cpu_cuda, tiers=(5,))
        assert p.lib.g2l_seen and all(g is p.g2l_pf for g in p.lib.g2l_seen), "the capture bakes in the PREFILL view"
        assert all(g is not p.lib.g2l for g in p.lib.g2l_seen)

    check()
    m = mutant(P, "                raise V100PeerError(\"prefill pieces: a mirror holder (prefill_tiers) without its prefill g2l view\")\n            return self.g2l_pf\n        return self.lib.g2l",
               "                raise V100PeerError(\"prefill pieces: a mirror holder (prefill_tiers) without its prefill g2l view\")\n            return self.lib.g2l\n        return self.lib.g2l", "peer_M3")
    monkeypatch.setattr(P.V100Peer, "_pf_g2l", m.V100Peer._pf_g2l)
    assert caught(check)


def test_a_mirror_holder_without_its_view_is_refused_not_captured_blind(monkeypatch, cpu_cuda):
    p, host = make_peer(monkeypatch, tiers=(5,))
    p.g2l_pf = None
    p._capture_prefill()
    assert p.pfg.off_why is not None and "g2l" in p.pfg.off_why and FakeGraph.made == []


def test_the_mirror_view_changes_the_result_of_the_real_pass(fake_experts):
    """With the decode map the mirrored expert (400) is missing; with the prefill view it contributes -- prefill_into takes the map it is given."""
    x = make_experts()
    ref_view = x.g2l.clone()
    pf_view = x.g2l.clone()
    pf_view[0, 77] = 5
    n, B = 6, 16
    gen = torch.Generator().manual_seed(9)
    h = torch.randn(n, H, generator=gen).bfloat16()
    ids = torch.full((n, K), 77, dtype=torch.int32)
    w = torch.ones(n, K)
    x.pf_h[:n], x.pf_ids[:n], x.pf_w[:n] = h, ids, w
    x.pf_n.fill_(n)
    a = x.prefill_into(0, x.pf_h[:B], x.pf_ids[:B], x.pf_w[:B], x.pf_n, ref_view).clone()
    b = x.prefill_into(0, x.pf_h[:B], x.pf_ids[:B], x.pf_w[:B], x.pf_n, pf_view).clone()
    assert float(a.abs().sum()) == 0.0 and float(b.abs().sum()) > 0.0


def test_prefill_into_refuses_a_width_beyond_the_slab_and_a_seat_without_statics(fake_experts):
    x = make_experts()
    with pytest.raises(X.V100ExpertsError, match="outside 1"):
        x.prefill_into(0, torch.zeros(64, H, dtype=torch.bfloat16), torch.zeros(64, K, dtype=torch.int32), torch.zeros(64, K), x.pf_n, x.g2l)
    x.pf_graph = False
    with pytest.raises(X.V100ExpertsError, match="prefill_graph=False"):
        x.prefill_into(0, x.pf_h[:16], x.pf_ids[:16], x.pf_w[:16], x.pf_n, x.g2l)


def test_a_prefill_false_seat_allocates_no_static_pieces_buffers():
    x = object.__new__(X.V100Experts)
    x.dev, x.interleaved, x.slab, x.pf_graph = torch.device("cpu"), False, 16, False
    x._alloc_prefill()
    assert not hasattr(x, "pf_h") and not hasattr(x, "pf_out32")
    src = inspect.getsource(P.V100Peer.__init__)
    assert '"prefill_graph": False' in src and "not self.prefill" in src


def test_the_kernel_module_is_the_normal_import_of_the_tree():
    """einecode S2: the shared piece-kernel python side (formhp_peer_pfkern, the 3080's very module) is a member of the tree like every other module -- the peer's
    loader is the normal import (one module object), no path load."""
    src = inspect.getsource(P.load_pfkern_lib)
    assert "formhp_peer_pfkern" in src and "import_module" in src and "spec_from_file_location" not in src


# ======================================================================================================================================
# the kernel strand's numbers: pinned against its source / module as soon as they are in this tree (skipped before the merge)
# ======================================================================================================================================
def test_the_pythons_piece_numbers_equal_the_kernel_source():
    K_ = P.protocol_constants()
    if "FORMHP_PF_K" not in K_:
        pytest.skip("the kernel source of this tree has no prefill piece kernels yet (formhp_v100pfkern lands them)")
    assert (K_["FORMHP_PF_STATE_WORDS"], K_["FORMHP_PF_K"], K_["FORMHP_PF_RDY"]) == (P.PF_STATE_WORDS, P.PF_K, P.PF_RDY)
    assert K_["FORMHP_PF_NCHUNKS"] == P.PF_NCHUNKS == 9
    assert (K_["FORMHP_PF_PHASE_FULL"], K_["FORMHP_PF_PHASE_SPIN"], K_["FORMHP_PF_PHASE_COPY"]) == tuple(_real_pfkern().PF_PHASES[k] for k in ("full", "spin", "copy"))
    assert K_["FORMHP_PF_PREV_USE0"] == 10, "the pass part never touches the PF_PREV_USE words (the credit memory)"


def test_the_endpoint_is_built_from_the_geometry_by_the_kernel_module(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    ep = p._pk.endpoints[0]
    assert ep.g is p.g and ep.pf_state_ptr == p.pf_state.data_ptr() and ep.hdr_rereads == 3


def test_the_real_kernel_module_binds_the_peers_endpoint():
    """The real formhp_peer_pfkern (the peer's normal import): the endpoint built from the peer's own PeerEndpointC and Geometry carries the eager layout."""
    if not os.path.exists(os.path.join(P.HERE, "formhp_peer_pfkern.py")):
        pytest.skip("formhp_peer_pfkern.py is not in this tree yet")
    pfk = P.load_pfkern_lib()
    g = geometry(hidden_size=2560, buffer_depth=4)
    base = P.PeerEndpointC()
    base.part_bytes = 4
    pf = pfk.PfKernels.__new__(pfk.PfKernels)
    ep = pf.endpoint(base, pf_state_ptr=0x1000, g=g, compact=True, hdr_rereads=3, consume_in_put=False)
    stride = 2048
    assert ep.req_slot_stride == 16 + stride * 2560 * 2 + stride * 10 * 8 and ep.part_credit_flag_off == 16 and ep.sub_chunk_rows == 2048 and ep.compact == 1
    assert ep.base.part_bytes == 4 and ep.buffer_depth == 4 and ep.max_rows == 2048
    assert pfk.BaseEndpointC.__dict__ is not None and P.C.sizeof(P.PeerEndpointC) == P.C.sizeof(pfk.BaseEndpointC)


def test_the_drift_between_the_pythons_and_the_kernel_source_numbers_is_refused(monkeypatch, cpu_cuda):
    p, host = make_peer(monkeypatch)
    p.K.K = dict(p.K.K, FORMHP_PF_RDY=P.PF_RDY + 1)
    p._capture_prefill()
    assert p.pfg.off_why.startswith("kernels:") and "FORMHP_PF_RDY" in p.pfg.off_why and FakeGraph.made == []


def test_a_piece_error_is_named_in_the_abort_and_the_device_counters_ride_the_effect_line(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    p._pk.err_names = {5: "N_GT_DENSE"}
    p.pf_state[P.PF_ERR] = 5
    st = [0] * 8
    st[1] = (p.K.K["FORMHP_ABORT_PROTOCOL"] << 56) | (1 << 48) | 7
    with pytest.raises(P.V100PeerError, match="piece_error=N_GT_DENSE"):
        p._pf_window_failed(3, st, None)
    p.pf_state[P.PF_PIECES], p.pf_state[P.PF_WINDOWS], p.pf_state[P.PF_REREADS], p.pf_state[P.PF_REREAD_OK] = 144, 3, 2, 1
    p._pf_device_counters()
    line = p.pfg.effect_line()
    assert "dev_pieces=144" in line and "dev_windows=3" in line and "dev_hdr_rereads=2" in line and "dev_hdr_reread_ok=1" in line and "dev_err=N_GT_DENSE" in line
    p.pf_state[P.PF_ERR] = 0
    assert p._pf_err_name() == "-"


# ======================================================================================================================================
# review follow-up (review, GELB): B1 shutdown in a window, B2 variant by card, B5 window wall clock, B6 mutant PA, D2 credit age, D3 C range, D4 room, D5
# ======================================================================================================================================
def real_wait_peer(monkeypatch, cpu_cuda):
    """A peer whose ``_wait_round`` is the REAL one (its waiter thread, the stop check, the mirror words), on the CPU: the event is the device model."""
    import queue as _q
    import test_formhp_ackfrist_1107 as af

    p, host = build(monkeypatch, cpu_cuda)
    p.__dict__.pop("_wait_round")
    p.win, p.ctl, p.cb, p.n_applied, p._inflight, p.tier = af._Win(), af.CTL, 0, 0, None, 4
    p.K.idle_ctrl_event = None
    p._quiet_q = _q.SimpleQueue()
    p.stats.update({"ack_release": 0})
    FakeEvent.peer, FakeEvent.hung = p, False
    return p, host


def check_shutdown_in_a_window_is_orderly_and_fast(monkeypatch, cpu_cuda):
    import time as _t

    p, host = real_wait_peer(monkeypatch, cpu_cuda)
    p._stop_reason = lambda: P.SHUTDOWN_REASON      # the host asks for the orderly shutdown while the window runs
    host.window = [(2048, 2048), (30, 30)]
    t0 = _t.monotonic()
    stopped = False
    try:
        p._serve_prefill_window(5, 2048, 0, 2)
    except P.V100PeerStop:
        stopped = True
    assert stopped, "a requested shutdown inside the window must end as an orderly V100PeerStop"
    assert _t.monotonic() - t0 < 2.0 and not FakeEvent.hung, "the stop must reach the pieces as a HARD mirror word (they ignore a soft one): no 300 s hang"


def test_B1_a_shutdown_inside_a_prefill_window_ends_orderly_and_fast(monkeypatch, cpu_cuda):
    check_shutdown_in_a_window_is_orderly_and_fast(monkeypatch, cpu_cuda)


def test_B1_mutant_without_the_in_round_mark_is_caught(monkeypatch, cpu_cuda):
    m = mutant(P, "        self.words_np[1] = round_no + 1\n        with torch.cuda.stream(self.stream):\n            self._pf_arm_words(round_no, n_chunks)",
               "        with torch.cuda.stream(self.stream):\n            self._pf_arm_words(round_no, n_chunks)", "peer_B1")
    monkeypatch.setattr(P.V100Peer, "_prefill_window", m.V100Peer._prefill_window)
    assert caught(check_shutdown_in_a_window_is_orderly_and_fast, monkeypatch, cpu_cuda)


def test_a_host_gone_word_in_a_window_is_an_error_not_an_orderly_stop(monkeypatch, cpu_cuda):
    p, host = real_wait_peer(monkeypatch, cpu_cuda)
    p._stop_reason = lambda: "host heartbeat silent"
    host.window = [(64, 64)]
    with pytest.raises(P.V100PeerError, match="host gone") as ei:
        p._serve_prefill_window(5, 64, 0, 1)
    assert not isinstance(ei.value, P.V100PeerStop)


def test_B6_mutant_PA_without_the_arm_words_is_caught(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    assert window(p, host, [(300, 300)]) is True          # real code: the soft decline word is cleared, the pieces serve
    m = mutant(P, "            self._pf_arm_words(round_no, n_chunks)\n", "            pass\n", "peer_PA")
    monkeypatch.setattr(P.V100Peer, "_prefill_window", m.V100Peer._prefill_window)
    assert caught(window, p, host, [(300, 300)]), "a window that leaves the soft decline in d_state[ABORT] drains every piece: the helper must see it"


def test_B5_the_window_wall_clock_and_the_compact_samples_ride_the_effect_line(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    p._t_done_prev = 0.0
    window(p, host, [(300, 123)])
    window(p, host, [(64, 64)])
    window(p, host, [(2048, 2048), (50, 50)])
    st = p.pfg.stats
    assert st["windows"] == 3 and len(p.pfg._win_ms) == 3 and st["win_ms_sum"] > 0 and st["chunks"] == 4
    assert (st["c0_hit_rows"], st["c0_dense_rows"]) == (123 + 64 + 2048, 300 + 64 + 2048)
    assert p._t_done_prev > 0.0, "the next peer-round-gap starts at the end of the window, not at the decode round before it"
    line = p.pfg.effect_line()
    for key in ("win_ms_p50=", "win_ms_p90=", "ms_per_piece=", "chunks=4", "c0_hit_rows=2235", "c0_dense_rows=2412"):
        assert key in line, key
    assert p.pfg.win_pct(0.9) >= p.pfg.win_pct(0.5) >= 0.0


def test_B5_the_wall_clock_history_is_bounded(monkeypatch, cpu_cuda):
    pfg = P.PrefillGraphs(48, (64, 2048), 2048)
    for i in range(P.PrefillGraphs.WIN_MS_KEEP + 50):
        pfg.note_window(64, 64, 1, 48, win_ms=float(i))
    assert len(pfg._win_ms) == P.PrefillGraphs.WIN_MS_KEEP and pfg.win_pct(0.5) > 1000


def test_D2_the_credit_memory_is_kept_for_the_next_round_and_dropped_after_a_gap(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    D = p.g.buffer_depth

    def prime():
        for s_ in range(D):
            p.pf_state[P.PF_PREV_USE0 + s_] = (1 << 32) | (1000 + s_)
        p.pf_state[P.PF_PIECES] = 55

    def prev():
        return [int(p.pf_state[P.PF_PREV_USE0 + s_]) for s_ in range(D)]

    p._pf_last_round = 7
    prime()
    p._pf_arm_words(8)       # the very next round: the host may still hold the last layer's partials -> keep the memory
    assert prev() == [(1 << 32) | (1000 + s_) for s_ in range(D)]
    prime()
    p._pf_arm_words(9)       # a decode round (or an eager window) lay between: every partial is collected, the word would only age
    assert prev() == [0] * D and int(p.pf_state[P.PF_PIECES]) == 55, "only the credit words go, the counters stay"
    p._pf_last_round = None
    prime()
    p._pf_arm_words(3)       # no window before: nothing to drop, nothing to keep
    p._pf_arm_words()        # no round given (old call): keep
    assert prev() == [(1 << 32) | (1000 + s_) for s_ in range(D)]


def test_D2_the_serve_path_records_the_round_of_the_last_window(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    window(p, host, [(300, 300)])
    assert p._pf_last_round == 5
    p.pf_state[P.PF_PREV_USE0] = (1 << 32) | 77
    host.window = [(300, 300)]
    p.d_state[1] = (p.K.soft_reason << 56) | (p.K.soft_chunks << 48) | 99
    assert p._serve_prefill_window(6, 300, 0, 1) is True     # the next round: kept (the pieces then renew it)
    assert p._serve_prefill_window(9, 300, 0, 1) is True and p._pf_last_round == 9


def test_M5p_still_catches_a_whole_state_zero_for_consecutive_windows(monkeypatch, cpu_cuda):
    def check():
        p, host = build(monkeypatch, cpu_cuda)
        p._pf_last_round = 4
        p.pf_state[P.PF_PREV_USE0] = (1 << 32) | 1234
        p._pf_arm_words(5)
        assert int(p.pf_state[P.PF_PREV_USE0]) == (1 << 32) | 1234

    check()
    m = mutant(P, "        self.pf_state[PF_K].fill_(0)\n        self.pf_state[PF_RDY].fill_(0)\n        if n_chunks is not None:",
               "        self.pf_state.zero_()\n        if n_chunks is not None:", "peer_M5q")
    monkeypatch.setattr(P.V100Peer, "_pf_arm_words", m.V100Peer._pf_arm_words)
    assert caught(check)


def test_D3_a_chunk_count_beyond_the_use_budget_is_refused_before_anything_is_enqueued(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    for g in FakeGraph.made:
        g.replays = 0
    D, U = p.g.buffer_depth, p.g.max_uses_per_window
    assert p._serve_prefill_window(5, 2048, 0, (U - 1) * D + D + 1) is False       # one chunk past the budget
    assert p._serve_prefill_window(5, 2048, 0, 1_000_000) is False
    assert p._serve_prefill_window(5, 2048, 0, 0) is False
    assert sum(g.replays for g in FakeGraph.made) == 0, "no piece was enqueued"
    assert p.pfg.stats["eager_prefill"] == 3 and any("use budget" in w for w in p.pfg.stats["eager_why"])


def test_D4_the_room_planner_books_no_prefill_buffers_on_a_seat_without_prefill_rows():
    from flliper.srt import formhp_v100_room as VR

    asg = {L: [1, 2, 3] for L in range(48)}   # formhp-v100vramconst2-1110: the pool estimate is per layer (48 layers x 5 rungs), not a constant
    no_graph = X.vram_plan(asg, prefill_graph=False)["total"]
    with_graph = X.vram_plan(asg, prefill_graph=True)["total"]
    assert with_graph - no_graph > 40 << 20
    mib = ((no_graph + 5 * (1 << 20)) >> 20) + 1024           # fits only without the 44 MiB
    assert VR.vram_fit(asg, mib, prefill_graph=False)(0) is True
    assert VR.vram_fit(asg, mib, prefill_graph=True)(0) is False
    assert VR.vram_fit(asg, mib)(0) is False, "the default books them (a seat that takes prefill rows)"
    src = inspect.getsource(VR)
    assert src.count('{"prefill_graph": False}') == 3, "vram_fit itself and both call sites (the fit and the margin line) pass a seat's missing prefill rows"


def test_D5_a_failing_capture_end_does_not_hide_the_cause(monkeypatch, cpu_cuda):
    p, host = make_peer(monkeypatch)

    class G(FakeGraph):
        def capture_end(self):
            super().capture_end()
            raise RuntimeError("capture_end: cudaErrorStreamCaptureInvalidated")

    with pytest.raises(ValueError, match="the real cause"):
        with p._pf_capture_ctx(G(), POOL0):
            raise ValueError("the real cause")
    with pytest.raises(RuntimeError, match="capture_end"):
        with p._pf_capture_ctx(G(), POOL0):
            pass


# ======================================================================================================================================
# review D1: the enqueued C is written into pf_state[PF_NCHUNKS] before every window; the device compares it with chunk 0 of every layer
# ======================================================================================================================================
def check_nchunks_word_per_window(p, host):
    for chunks in ([(300, 300)], [(2048, 2048), (2048, 20), (5, 5)], [(2048, 0), (7, 7)]):
        assert window(p, host, chunks) is True
        assert host.expected_c == [len(chunks)] * 48, f"chunk 0 of every layer must see C={len(chunks)} in PF_NCHUNKS, saw {set(host.expected_c)}"


def test_D1_the_chunk_count_word_is_set_before_every_window(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    check_nchunks_word_per_window(p, host)
    assert int(p.pf_state[P.PF_NCHUNKS]) == 2, "it stays after the window; the next window overwrites it"


def test_D1_mutant_that_does_not_set_the_word_is_caught(monkeypatch, cpu_cuda):
    m = mutant(P, "            self._pf_arm_words(round_no, n_chunks)\n", "            self._pf_arm_words(round_no)\n", "peer_D1")
    monkeypatch.setattr(P.V100Peer, "_prefill_window", m.V100Peer._prefill_window)
    p, host = build(monkeypatch, cpu_cuda)
    assert caught(check_nchunks_word_per_window, p, host), "0 = no check: a window that never sets the word disarms the device comparison"
    m2 = mutant(P, "            self.pf_state[PF_NCHUNKS].fill_(int(n_chunks))", "            pass", "peer_D1b")
    monkeypatch.setattr(P.V100Peer, "_pf_arm_words", m2.V100Peer._pf_arm_words)
    p2, host2 = build(monkeypatch, cpu_cuda)
    assert caught(check_nchunks_word_per_window, p2, host2)


def test_D1_a_layer_that_announces_another_c_aborts_by_name_with_both_numbers(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    p._pk.err_names = {2: "NCHUNKS_DRIFT"}
    host.window = [(2048, 2048), (30, 30)]          # the layers announce 2 ...
    p.d_state[1] = (p.K.soft_reason << 56) | (p.K.soft_chunks << 48) | 99
    with pytest.raises(P.V100PeerError, match="piece_error=NCHUNKS_DRIFT expected_C=3 reported_C=2"):
        p._serve_prefill_window(5, 2048, 0, 3)      # ... the declined header said 3, so 3 was enqueued and written to PF_NCHUNKS
    assert host.partials == {}, "nothing reached the host"


def test_D1_the_drift_text_is_only_for_that_error(monkeypatch, cpu_cuda):
    p, host = build(monkeypatch, cpu_cuda)
    st = [0] * 8
    st[1] = (p.K.K["FORMHP_ABORT_PROTOCOL"] << 56) | (1 << 48) | 7
    p.pf_state[P.PF_ERR] = 5
    p._pk.err_names = {5: "N_GT_DENSE"}
    with pytest.raises(P.V100PeerError) as ei:
        p._pf_window_failed(3, st, None, 4)
    assert "expected_C" not in str(ei.value) and "piece_error=N_GT_DENSE" in str(ei.value)
