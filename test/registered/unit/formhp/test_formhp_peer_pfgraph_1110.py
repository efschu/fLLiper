# SPDX-License-Identifier: Apache-2.0
"""formhp-pf3080-1110 FORMHP-PEER-PFGRAPH: the PREFILL windows of a 3080 peer as graph PIECES, with the V100's kernels, binding, piece pattern and ladder.

CPU only. The kernels are a protocol stub (the real bodies are pinned by test_formhp_v100_pfkern_1109 in the simulator), the classify is a small torch stand-in
of ``classify_lookups`` (Triton is pinned elsewhere), the experts are a deterministic stand-in of the Marlin call, the graphs are a tape that runs the REAL piece
body at replay. What these tests pin:

 (1) ONE code: the 3080 uses formhp_rows' ladder (== the V100's restated copy for the same numbers), the pattern class and the kernel binding of the V100 (the
     V100 peer subclasses / path-loads the very same files); the thin old name still works; no ladder / pattern class is defined a second time here;
 (2) the PIECE plan: biggest bucket first, ONE pool (the decode graphs'), 48 x buckets graphs; a window = layer-major x chunk-minor replays of the SAME piece;
 (3) the piece BODY: wait -> classify -> padding rows (>= n_dev) get slot -1 / weight 0 -> the experts at M = B -> put with the same n_dev; garbage in the padded
     rows reaches no partial; the partials equal a dense reference;
 (4) the named fall-backs (pull transport, lanes, cold share, compact header, no kernels, missing bucket, VRAM guard) -- each NAMED and COUNTED; the live
     eager line at the 1st and every 64th window per reason; decode-size windows and stale requests are not this path's;
 (5) VRAM: the measured pool + static buffers booked in the ledger; the guard leaves a bucket out below the physical floor; the scratch carve in the capture;
 (6) the verdict by name (gone / deadline / protocol / bad id), the cursor, the hook in the peer runtime, the wiring order in the graph runtime;
 (7) mutants: an own ladder, a silent eager, no pool booking, the padding not masked, the credit memory kept, the first-bucket order.
"""
from __future__ import annotations

import ast
import contextlib
import inspect
import os
import pathlib
import sys
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_peer_graph as pg  # noqa: E402
from flliper.srt import formhp_peer_pfgraph as PFG  # noqa: E402
from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt.formhp_graph_window import DRY_WORD, ST_ABORT, GraphState  # noqa: E402
from flliper.srt.layers.moe import formhp_door as D  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_pfkern as pfk  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_pfpieces as pfp  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_scratch as pscr  # noqa: E402
from flliper.srt.layers.moe import formhp_v100_peer as P  # noqa: E402
from flliper.srt.layers.moe.formhp_exchange import (  # noqa: E402
    FormhpHeaderMismatch,
    FormhpPeerDeadline,
    FormhpPeerGone,
    FormhpExchangeGeometry,
)
from flliper.srt.layers.moe.formhp_tier_map import TierMapError  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

MOE = pathlib.Path(PFG.__file__).parent / "layers" / "moe"
SRC_PFG = inspect.getsource(PFG)
H, TOPK, LAYERS, MY_TIER = 64, 4, 48, 1
POOL0 = ("pool", "decode")
KC = pfk.constants()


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
    try:
        check(*args, **kw)
    except Exception:  # noqa: BLE001 -- AssertionError and every error a mutation provokes
        return True
    return False


# ======================================================================================================================================
# the fakes: tape graphs that run the real body at replay, a protocol stub of the two kernels, a torch classify, deterministic experts
# ======================================================================================================================================
class FakeGraph:
    made: list = []
    capturing = None

    def __init__(self):
        self.fn, self.key, self.pool_arg, self.replays = None, None, "unset", 0
        FakeGraph.made.append(self)

    def pool(self):
        return POOL0 if self.pool_arg in (None, "unset") else self.pool_arg

    def replay(self):
        self.replays += 1
        if self.fn is not None:   # the self-test's graphs have no tape: its body ran eagerly inside the (fake) capture
            self.fn()


class FakeEvent:
    def record(self, *a):
        pass

    def synchronize(self):
        pass


class Wire:
    """What the host sends: a window = a list of chunks (h, ids, w), the same for every layer (the protocol's dense vector is layer-independent)."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.fail = None   # (layer, reason, who) -> the stub writes this abort word at that layer's wait

    def chunk(self, k):
        return self.chunks[k]


class FakePf:
    """wait_pf / put_pf with the device semantics the pieces rely on: PF_K walks the chunks, garbage stays in the padded rows, n_dev is set by the wait and
    read by the put, a set abort word drains (n_dev 0, nothing copied)."""
    has_launchers = True

    def __init__(self):
        self.K = dict(KC)
        self.err_names = pfk.error_names(self.K)
        self.log, self.partials, self.wire, self.pieces = [], {}, None, None
        self.endpoint_kw = None

    def bind(self, pieces):
        self.pieces = pieces

    def endpoint(self, base, **kw):
        self.endpoint_kw = dict(kw, base=base)
        return types.SimpleNamespace(base=base, **kw)

    def _words(self):
        return self.pieces.gr.state.d_state, self.pieces.pf_state

    def wait_pf(self, ep, L, h, ids, w, n_dev, B, phase, st):
        d, pf = self._words()
        self.log.append(("wait", L, B, phase))
        if int(d[ST_ABORT]) != 0:
            n_dev.zero_()
            return
        k = int(pf[self.K["FORMHP_PF_K"]])
        if self.wire.fail is not None and self.wire.fail[0] == L:
            _, reason, who = self.wire.fail
            d[ST_ABORT] = D.abort_word(reason, who, L + 1)
            n_dev.zero_()
            return
        ch = self.wire.chunk(k)
        n = int(ch[0].shape[0])
        assert n <= B, f"chunk of {n} dense rows in a piece of width {B}"
        h.fill_(77.0)
        ids.fill_(4)                                   # an EVEN id = a lane of this tier in fake_classify: unmasked padding would compute
        w.fill_(9.0)                                   # GARBAGE in every row, the chunk over its front: the kernel does not fill [n, B)
        h[:n], ids[:n], w[:n] = ch[0], ch[1], ch[2]
        n_dev.fill_(n)

    def put_pf(self, ep, L, out, n_dev, st):
        d, pf = self._words()
        n = int(n_dev)
        k = int(pf[self.K["FORMHP_PF_K"]])
        C = int(pf[self.K["FORMHP_PF_NCHUNKS"]])
        self.log.append(("put", L, k, n, tuple(out.shape)))
        if int(d[ST_ABORT]) != 0:
            return
        self.partials[(L, k)] = out[:n].float().clone()
        pf[self.K["FORMHP_PF_HWORD"]] = (n << 32) | n
        pf[self.K["FORMHP_PF_PIECES"]] += 1
        pf[self.K["FORMHP_PF_K"]] = 0 if k + 1 == C else k + 1
        if k + 1 == C:
            pf[self.K["FORMHP_PF_WINDOWS"]] += 1


class FakeExperts:
    """Deterministic stand-in of the Marlin call: out[r] = sum over live lanes of w * (slot + 1) * h[r] (bf16), 0 for a row without a live lane."""

    def __init__(self):
        self.calls = []

    def _pass(self, layer, h, slots, wts):
        live = (slots >= 0).float()
        out = (wts * live * (slots.float() + 1.0)).sum(dim=1, keepdim=True) * h.float()
        self.calls.append(types.SimpleNamespace(layer=layer, M=int(h.shape[0]), slots=slots.clone(), wts=wts.clone()))
        return out

    def call_bf16_masked(self, layer, h, slots, wts):
        return self._pass(layer, h, slots, wts).to(torch.bfloat16).contiguous()

    def call_bf16(self, layer, h, slots, wts):
        return self.call_bf16_masked(layer, h, slots, wts)

    def __call__(self, layer, h, slots, wts):
        return self._pass(layer, h, slots, wts)


def fake_classify(tier_map, layer, ids, ws, block=256):
    """ids -> per-tier lanes: even ids are this tier's (slot = id // 2), odd ids another tier's. Same shape contract as classify_lookups."""
    n = ids.numel()
    by = ws.by_tier[: ws.n_tiers * n].view(ws.n_tiers, *ids.shape)
    by.fill_(-1)
    by[MY_TIER] = torch.where(ids % 2 == 0, ids // 2, torch.full_like(ids, -1))
    return by


class Ledger:
    def __init__(self):
        self.booked = []

    def book(self, name, mib, phase="serve", source=""):
        self.booked.append((name, float(mib), phase, source))


def geometry(**kw):
    d = dict(host_rank=0, peers=(1, 2), hidden_size=H, top_k=TOPK, max_decode_rows=64, prefill_sub_chunk_rows=2048, buffer_depth=2,
             layers_per_round=LAYERS, window_bytes=1 << 20, prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    d.update(kw)
    return FormhpExchangeGeometry(**d)


class FakeEx:
    def __init__(self, g, pull=False):
        self.geometry, self.rank, self.dtype, self.exchange_mode, self.pull = g, 1, torch.bfloat16, "put", pull
        self.flag = 5
        self.header = (0, 0, 1, 0)
        self.liveness = None

    def _read_u32(self, off):
        return self.flag

    def _use(self, r, l, c):
        return 5

    def _read_header(self, base):
        return self.header


def make(monkeypatch, *, pull=False, lanes=None, cold=None, scratch=None, attach=None, ledger=None, free_mib=4000, g=None, build_only=False, src_bf16=True):
    """A PeerPfPieces over stand-ins, CAPTURED unless build_only. Returns (pieces, pf, experts, ex, rt, gr, logs)."""
    monkeypatch.setattr("flliper.srt.layers.moe.formhp_classify_kernel.classify_lookups", fake_classify)
    monkeypatch.setattr(PFG.PeerPfPieces, "_selftest_cpu", True, raising=False)   # the boot self-test also runs in a CPU world (fakes)
    FakeGraph.made, FakeGraph.capturing = [], None
    g = g or geometry()
    ex = FakeEx(g, pull=pull)
    experts = FakeExperts()
    rt = types.SimpleNamespace(exchange=ex, tier_map=types.SimpleNamespace(num_experts=16, num_layers=LAYERS), my_tier=MY_TIER, experts=experts,
                               pf_scratch=scratch, cold=cold, lanes=lanes, _cursor=fw._Cursor(LAYERS), _early_prev=object())
    gr = types.SimpleNamespace(peer=rt, exchange=ex, device=torch.device("cpu"), seat=0, rows=tuple(range(1, 65)), src_bf16=src_bf16, ep=pg.PeerEndpointC(),
                               state=GraphState("cpu"), mirror=pg._PyMirror(), errors=[], ws=types.SimpleNamespace(n_tiers=4), liveness_every_s=0.001,
                               clock_fn=__import__("time").monotonic, check_unmoved=lambda: None, graph_pool=None)
    gr.ep.deadline_ns = 10_000_000_000
    waiter = pg._RoundWaiter(torch.device("cpu"), "t-pfgraph")
    gr._waiter = lambda: waiter
    pf = FakePf()
    logs = []
    led = Ledger() if ledger is None else ledger
    pieces = PFG.PeerPfPieces(gr, lib=object(), attach=(attach or (lambda lib: pf)), emit=logs.append, new_graph=FakeGraph, new_event=FakeEvent, ledger=led)
    pf.bind(pieces)
    if pieces.pfg.off_why is None:
        monkeypatch.setattr(pieces, "_free_mib", lambda: free_mib)
        real_body = pieces._piece_body

        def recorder(L, B):
            g_ = FakeGraph.capturing
            if g_ is None:
                real_body(L, B)                       # the DRY warm-up: the abort word is set, the kernels drain
            else:
                g_.key = (L, B)
                g_.fn = lambda: real_body(L, B)       # the capture: the graph IS the body, run at every replay

        monkeypatch.setattr(pieces, "_piece_body", recorder)

        @contextlib.contextmanager
        def ctx(gg, pool):
            gg.pool_arg = pool
            FakeGraph.capturing = gg
            try:
                yield
            finally:
                FakeGraph.capturing = None

        monkeypatch.setattr(pieces, "_capture_ctx", ctx)
        if not build_only:
            gr.state.arm_dry()
            gr.graph_pool = POOL0
            pieces.capture(POOL0)
            gr.state.clear_dry()
    return pieces, pf, experts, ex, rt, gr, logs, led


def rand_chunks(sizes, seed=0):
    gen = torch.Generator().manual_seed(seed)
    out = []
    for n in sizes:
        out.append(((torch.randn(n, H, generator=gen) * 0.5).to(torch.bfloat16), torch.randint(0, 16, (n, TOPK), generator=gen, dtype=torch.int32),
                    torch.rand(n, TOPK, generator=gen)))
    return out


def window(pieces, pf, ex, rt, chunks, round_no=None):
    """One declined prefill window through the hook: the request of layer 0 is up (flag + header), the cursor is at layer 0."""
    pf.wire = Wire(chunks)
    pf.log.clear()
    pf.partials.clear()
    n0 = int(chunks[0][0].shape[0])
    C = len(chunks)
    if round_no is not None:
        rt._cursor.round = round_no
    rt._cursor.next_layer = 0
    ex.header = (pg.seq_of(rt._cursor.round, 0, LAYERS), 0, C, n0)
    # formhp-v100set-1110 (review of pf3080 B3): what the armed layer-0 wait leaves behind when it declines a prefill window -- the sticky SOFT word in d_state[ABORT]. A window
    # that does not clear it drains every piece (the kernels respect the abort word) and ends in a protocol error: the reset in _arm_window is what this puts under test.
    gr_state = pieces.gr.state.d_state
    gr_state[ST_ABORT] = pg.soft_word(pg.SOFT_CHUNKS if C > 1 else pg.SOFT_ROWS, 99)
    return pieces.serve_window(rt)


def reference_partial(chunk):
    h, ids, w = chunk
    slots = torch.where(ids % 2 == 0, ids // 2, torch.full_like(ids, -1))
    wts = torch.where(slots >= 0, w, torch.zeros_like(w))
    live = (slots >= 0).float()
    return ((wts * live * (slots.float() + 1.0)).sum(dim=1, keepdim=True) * h.float()).to(torch.bfloat16).float()


# ======================================================================================================================================
# (1) ONE code
# ======================================================================================================================================
def test_the_ladder_is_formhp_rows_and_the_v100s_for_the_same_numbers(monkeypatch):
    pieces, *_ = make(monkeypatch, build_only=True)
    assert pieces.ladder == R.prefill_ladder(64, 2048) == (128, 256, 512, 1024, 2048)
    for mdr in (8, 48, 64):
        assert P.prefill_ladder(mdr, 2048) == R.prefill_ladder(mdr, 2048)
    lad = pieces.ladder
    for dense in list(range(1, 2049, 13)) + [64, 65, 128, 129, 2048]:
        assert pieces.pfg.bucket_for(lad, dense, 1) == P.prefill_bucket_for(lad, dense, 1) == R.prefill_bucket_for(lad, dense, 1)
        assert pieces.pfg.bucket_for(lad, dense, 3) == P.prefill_bucket_for(lad, dense, 3) == 2048


def test_mutant_an_own_ladder_is_caught(monkeypatch):
    def check():
        pieces, *_ = make(monkeypatch, build_only=True)
        assert pieces.ladder == R.prefill_ladder(64, 2048) == tuple(P.prefill_ladder(64, 2048))

    check()
    m = mutant(PFG, "self.ladder = _rows.prefill_ladder(self.mdr, self.S)", "self.ladder = (96, 192, 384, 768, 1536, 2048)", "pfg_own_ladder")
    monkeypatch.setattr(sys.modules[__name__], "PFG", m)
    assert caught(check), "a ladder of its own (not formhp_rows') must be seen"
    monkeypatch.undo()


def test_the_v100_and_the_3080_use_the_very_same_pattern_and_binding_files():
    assert issubclass(P.PrefillGraphs, P._pfpieces.PrefillGraphs)
    assert pathlib.Path(P._pfpieces.__file__).resolve() == (MOE / "formhp_peer_pfpieces.py").resolve() == pathlib.Path(pfp.__file__).resolve()
    assert P.load_pfpieces_lib() is P._pfpieces is pfp and P.load_pfkern_lib() is pfk       # einecode S2: the very module objects, not equal files
    assert pathlib.Path(P.load_pfkern_lib().__file__).resolve() == (MOE / "formhp_peer_pfkern.py").resolve() == pathlib.Path(pfk.__file__).resolve()
    assert not (set(dir(PFG)) & {"PrefillGraphs", "prefill_ladder", "prefill_bucket_for", "split_prefill_header", "window_order"}), "a second copy lives here"
    tree = ast.parse(SRC_PFG)
    defs = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    assert not (defs & {"PrefillGraphs", "prefill_ladder", "prefill_bucket_for", "split_prefill_header", "window_order"})
    assert pfp.window_order(2, 3) == P.window_order(2, 3) == [(0, 0), (0, 1), (0, 2), (1, 0), (1, 1), (1, 2)]
    assert pfp.split_prefill_header((1 << 31) | (700 << 16) | 233) == P.split_prefill_header((1 << 31) | (700 << 16) | 233) == (700, 233, True)


def test_the_shared_files_are_stdlib_only_and_the_old_name_is_gone():
    for name in ("formhp_peer_pfkern.py", "formhp_peer_pfpieces.py"):
        tree = ast.parse((MOE / name).read_text())
        for n in ast.walk(tree):
            mods = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""] if isinstance(n, ast.ImportFrom) else []
            assert not any(m.split(".")[0] == "flliper" for m in mods), (name, mods)
    assert not (MOE / "formhp_v100_pfkern.py").exists(), "the V100-named shim (a by-path twin of formhp_peer_pfkern) is deleted (einecode S2)"
    assert pfk.PfKernels.__name__ == "PfKernels" and "wait_pf" in dir(pfk.PfKernels)


def test_the_3080_endpoint_carries_the_exchange_layout_push_bf16_and_no_compact(monkeypatch):
    pieces, pf, *_ = make(monkeypatch, build_only=True)
    kw = pf.endpoint_kw
    g = pieces.g
    assert kw["req_slot_stride"] == g.req_chunk_bytes and kw["host_part_slot_stride"] == g.part_chunk_bytes
    d = pfk.strides_from_geometry(g)
    assert d["req_slot_stride"] == g.req_chunk_bytes and d["host_part_slot_stride"] == g.part_chunk_bytes, "the binding's derivation equals the exchange's layout"
    assert d["part_credit_flag_off"] == g.peer_part_consumed_flag(0)
    assert kw["compact"] is False and kw["consume_in_put"] is False and kw["hdr_rereads"] == 3
    base = kw["base"]
    assert base.part_bytes == g.prefill_partial_bytes == 2 and base.src_bf16 == 1 and not base.trace
    assert base.deadline_ns >= PFG.PF_MIN_DEADLINE_NS


# ======================================================================================================================================
# (2) the piece plan
# ======================================================================================================================================
def test_capture_is_biggest_bucket_first_into_the_decode_pool(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    pfg = pieces.pfg
    assert pfg.off_why is None and pfg.capture_order == [2048, 1024, 512, 256, 128]
    assert len(pfg.graphs) == LAYERS * 5 and {g.pool_arg for g in FakeGraph.made} == {POOL0}
    assert gr.graph_pool == POOL0 and pfg.pool_token == POOL0
    assert all(g.replays == 1 for g in FakeGraph.made), "one DRY replay per piece"
    assert pf.partials == {} and int(gr.state.d_state.abs().sum()) == 0 and int(pieces.pf_state.abs().sum()) == 0
    assert any("FORMHP-PEER-PFGRAPH ON" in s and "MEASURED" in s and "PUSHED" in s for s in logs)


def test_mutant_the_smallest_bucket_first_is_caught(monkeypatch):
    def order():
        pieces, *_ = make(monkeypatch)
        assert pieces.pfg.capture_order == [2048, 1024, 512, 256, 128]

    order()
    m = mutant(pfp, "for B in sorted(self.ladder, reverse=True):", "for B in sorted(self.ladder):", "pfp_small_first")
    monkeypatch.setattr(pfp, "PrefillGraphs", m.PrefillGraphs)
    assert caught(order)


def test_a_window_is_layer_major_chunk_minor_replays_of_the_same_piece(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    chunks = rand_chunks([2048, 2048, 700])
    rows = window(pieces, pf, ex, rt, chunks)
    assert rows == 2 * 2048 + 700, "the total rows of the window: (C-1) * S + the last chunk's dense rows (read back from the device word)"
    puts = [(e[1], e[2]) for e in pf.log if e[0] == "put"]
    assert puts == pfp.window_order(LAYERS, 3) == P.window_order(LAYERS, 3)
    rep = {key: g.replays for key, g in pieces.pfg.graphs.items()}
    assert all(rep[(L, 2048)] == 1 + 3 for L in range(LAYERS)) and all(rep[(L, 128)] == 1 for L in range(LAYERS)), "3 replays of the 2048 piece of EVERY layer"
    assert pieces.pfg.stats["pieces"] == LAYERS * 3 and pieces.pfg.stats["windows"] == 1 and pieces.pfg.stats["multi_windows"] == 1
    assert rt._cursor.round == 1 and rt._cursor.next_layer == 0, "a whole round passed at once"
    for (L, k), part in pf.partials.items():
        assert torch.equal(part, reference_partial(chunks[k])), (L, k)
    assert pieces._last_round == 0 and rt._early_prev is None
    gr.declined = 5
    window(pieces, pf, ex, rt, rand_chunks([300]))
    assert gr.declined == 4, "the decode graph's decline of a window the pieces served is taken back: PEERGRAPH eager_rounds counts real eager rounds"


@pytest.mark.parametrize("dense,bucket", [(65, 128), (128, 128), (129, 256), (300, 512), (1025, 2048), (2048, 2048)])
def test_one_chunk_takes_the_smallest_rung_that_holds_it_and_the_padding_is_masked(monkeypatch, dense, bucket):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    chunks = rand_chunks([dense], seed=dense)
    experts.calls.clear()
    assert window(pieces, pf, ex, rt, chunks) == dense
    assert pieces.pfg.stats["hist"] == {bucket: 1}
    assert pieces.pfg.stats["pad_rows"] == bucket - dense and pieces.pfg.stats["cap_rows"] == bucket
    assert all(c.M == bucket for c in experts.calls), "the experts run at the FIXED width B"
    for c in experts.calls:
        assert bool((c.slots[dense:] == -1).all()), "padded rows: no lane"
        assert bool((c.wts[dense:] == 0).all()), "padded rows: no weight"
    assert all(e[3] == dense for e in pf.log if e[0] == "put"), "put sends n rows, never B"
    assert all(torch.equal(part, reference_partial(chunks[0])) for part in pf.partials.values()), "garbage in the padded rows reaches no partial"


def test_mutant_the_padding_not_masked_is_caught(monkeypatch):
    def run():
        pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
        assert pieces.pfg.off_why is None, pieces.pfg.off_why
        experts.calls.clear()
        assert window(pieces, pf, ex, rt, rand_chunks([300])) == 300
        assert experts.calls
        for c in experts.calls:
            assert bool((c.slots[300:] == -1).all()) and bool((c.wts[300:] == 0).all())

    run()
    m = mutant(PFG, "        slots = slots.masked_fill(self.rows[:B] >= self.n_dev, -1)", "        pass", "pfg_nomask")
    monkeypatch.setattr(sys.modules[__name__], "PFG", m)
    assert caught(run)
    monkeypatch.undo()


def test_the_boot_self_test_runs_captured_against_eager_and_is_named(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    st = [s for s in logs if "FORMHP-PEER-PFGRAPH self-test" in s]
    assert len(st) == 1 and "PASSED" in st[0] and "captured == eager" in st[0] and "padded rows exactly 0" in st[0] and "128" in st[0] and "2048" in st[0]
    assert pieces.pfg.off_why is None and pieces.pfg.graphs


def test_the_self_test_alone_catches_unmasked_padding_and_turns_the_pieces_off_by_name(monkeypatch):
    m = mutant(PFG, "        slots = slots.masked_fill(self.rows[:B] >= self.n_dev, -1)   # the padding of a bucket wider than the chunk: no lane, no work, no weight\n        wts = torch.where(slots >= 0, w, self.zeros[:B])\n        with self._scope():\n            if self.gr.src_bf16:",
               "        wts = torch.where(slots >= 0, w, self.zeros[:B])\n        with self._scope():\n            if self.gr.src_bf16:", "pfg_nomask2")
    monkeypatch.setattr(sys.modules[__name__], "PFG", m)
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    assert pieces.pfg.off_why and pieces.pfg.off_why.startswith("self-test failed") and "padded rows are not 0" in pieces.pfg.off_why
    assert any("self-test FAILED -> eager defect path" in s for s in logs) and not pieces.pfg.graphs
    assert led.booked == [], "nothing is booked for pieces that are off"
    assert window(pieces, pf, ex, rt, rand_chunks([300])) is None and pieces.pfg.stats["eager_prefill"] == 1
    monkeypatch.undo()


def test_a_self_test_that_cannot_run_is_a_failure_not_a_pass(monkeypatch):
    def boom(L, B):
        raise RuntimeError("marlin capture invalid (test)")

    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)     # captured, self-test passed
    monkeypatch.setattr(pieces, "_middle", boom)
    ok, why = pieces.selftest(POOL0)
    assert ok is False and "marlin capture invalid" in why


def test_credit_memory_is_dropped_when_other_rounds_lay_between(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    p0 = KC["FORMHP_PF_PREV_USE0"]
    window(pieces, pf, ex, rt, rand_chunks([200]), round_no=7)
    pieces.pf_state[p0: p0 + 2] = (1 << 32) | 99                      # what the put left
    window(pieces, pf, ex, rt, rand_chunks([200]), round_no=8)         # the immediately next round: kept (wait sees it before _arm_window? armed words only)
    pieces.pf_state[p0: p0 + 2] = (1 << 32) | 99
    pieces._arm_window(9, 2)
    assert int(pieces.pf_state[p0]) == (1 << 32) | 99, "consecutive windows keep the credit memory"
    pieces._last_round = 9
    pieces._arm_window(40, 2)
    assert int(pieces.pf_state[p0]) == 0 and int(pieces.pf_state[p0 + 1]) == 0, "decode rounds between: the memory is dropped (V100 review D2)"
    assert int(pieces.pf_state[KC["FORMHP_PF_NCHUNKS"]]) == 2 and int(pieces.pf_state[KC["FORMHP_PF_K"]]) == 0 and int(pieces.pf_state[KC["FORMHP_PF_RDY"]]) == 0


# ======================================================================================================================================
# (4) named fall-backs, counted; the live eager line
# ======================================================================================================================================
def eager_ok(pieces, pf, ex, rt, why_part, n=1):
    chunks = rand_chunks([300], seed=1)
    n0 = pieces.pfg.stats["eager_prefill"]
    for _ in range(n):
        assert window(pieces, pf, ex, rt, chunks) is None, "the eager loop serves it"
    assert pieces.pfg.stats["eager_prefill"] == n0 + n, "COUNTED at every window"
    assert any(why_part in k for k in pieces.pfg.stats["eager_why"]), pieces.pfg.stats["eager_why"]
    assert all(e[0] != "put" for e in pf.log) and not pf.partials, "nothing was served by the pieces"


def test_the_pull_transport_is_refused_by_name_and_counted(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, pull=True)
    assert pieces.pfg.off_why and "pull-mode partials" in pieces.pfg.off_why and "no second protocol" in pieces.pfg.off_why
    assert any("OFF" in s and "pull-mode" in s and "EAGER defect path, counted" in s for s in logs) and FakeGraph.made == []
    eager_ok(pieces, pf, ex, rt, "pull-mode partials")


def test_lanes_are_refused_by_name_at_the_build_and_at_the_window(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, lanes=object())
    assert pieces.pfg.off_why and "pdconc lanes" in pieces.pfg.off_why
    eager_ok(pieces, pf, ex, rt, "pdconc lanes")
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)           # built without lanes, lanes appear later
    rt.lanes = object()
    eager_ok(pieces, pf, ex, rt, "pdconc lanes active")


def test_an_active_cold_share_runs_eager_by_name(monkeypatch):
    cold = types.SimpleNamespace(share=types.SimpleNamespace(active=False))
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, cold=cold)
    assert window(pieces, pf, ex, rt, rand_chunks([300])) == 300, "an INACTIVE share (PEERCOLD off) is no reason"
    cold.share.active = True
    eager_ok(pieces, pf, ex, rt, "cold share active")


def test_a_compact_header_is_refused_by_name(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    pf.wire = Wire(rand_chunks([300]))
    ex.header = (pg.seq_of(0, 0, LAYERS), 0, 1, (1 << 31) | (300 << 16) | 120)
    assert pieces.serve_window(rt) is None
    assert any("compact request header" in k for k in pieces.pfg.stats["eager_why"]) and pieces.pfg.stats["eager_prefill"] == 1


def test_a_use_budget_break_is_named_before_a_million_replays(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    g = pieces.g
    C = g.buffer_depth * g.max_uses_per_window + 1
    pf.wire = Wire(rand_chunks([2048]))
    ex.header = (pg.seq_of(0, 0, LAYERS), 0, C, 2048)
    assert pieces.serve_window(rt) is None
    assert any("use budget" in k for k in pieces.pfg.stats["eager_why"]) and all(g_.replays == 1 for g_ in FakeGraph.made)


@pytest.mark.parametrize("mode", ["no_attach", "no_launchers"])
def test_missing_kernels_are_the_named_defect_path(monkeypatch, mode):
    if mode == "no_attach":
        def boom(lib):
            raise pfk.PfKernError("formhp_peer_pf_abi missing")

        pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, attach=boom)
        assert pieces.pfg.off_why.startswith("prepare: PfKernError") and "formhp_peer_pf_abi" in pieces.pfg.off_why
    else:
        nl = FakePf()
        nl.has_launchers = False
        pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, attach=lambda lib: nl)
        assert "no wait_pf / put_pf launchers" in pieces.pfg.off_why
    pf = pf if mode == "no_attach" else FakePf()
    eager_ok(pieces, pf, ex, rt, "prepare:")


def test_a_failed_bucket_stays_out_by_name_and_the_others_serve(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, build_only=True)
    real = pieces._piece_body

    def flaky(L, B):
        if B == 512 and FakeGraph.capturing is not None:
            raise RuntimeError("cudaErrorStreamCaptureInvalidated (test)")
        real(L, B)

    monkeypatch.setattr(pieces, "_piece_body", flaky)
    gr.state.arm_dry()
    pieces.capture(POOL0)
    gr.state.clear_dry()
    assert 512 in pieces.pfg.missing and "FALLBACK next-larger (bucket 512" in "\n".join(logs)
    assert pieces.pfg.capture_order == [2048, 1024, 256, 128]
    # formhp-v100set-1110 (the shared route of formhp-v100eagerlive-1110): the window of the failed bucket 512 runs in the next larger CAPTURED one (1024), under the
    # graph, counted as bucket_up -- not the eager defect path; the boot line names the substitute
    assert any("NOT-CAPTURED" in x and "buckets=[512]" in x and "-> served by 1024" in x for x in logs), logs
    assert window(pieces, pf, ex, rt, rand_chunks([300], seed=3)) == 300, "bucket 512 is served by 1024"
    assert pieces.pfg.stats["bucket_up"] == 1 and pieces.pfg.stats["eager_prefill"] == 0 and pieces.pfg.stats["hist"] == {1024: 1}
    assert any(" UP " in x and "bucket 512 runs in the captured bucket 1024" in x for x in logs)
    assert window(pieces, pf, ex, rt, rand_chunks([200], seed=4)) == 200, "bucket 256 still serves"
    assert pieces.pfg.stats["hist"] == {1024: 1, 256: 1} and pieces.pfg.stats["bucket_up"] == 1


def test_decode_size_windows_and_stale_requests_are_not_this_paths(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    for rows in (1, 5, 9, 63, 64):
        pf.wire = Wire(rand_chunks([rows]))
        ex.header = (pg.seq_of(0, 0, LAYERS), 0, 1, rows)
        assert pieces.serve_window(rt) is None
    assert pieces.pfg.stats["eager_prefill"] == 0 and pieces.pfg.stats["windows"] == 0, "a decode window the graph lacks is the decode graph's counter"
    assert window(pieces, pf, ex, rt, rand_chunks([65])) == 65
    pf.wire = Wire(rand_chunks([300]))
    ex.header = (pg.seq_of(0, 0, LAYERS), 0, 1, 300)          # the round is 1 now; this header is the old round's
    assert pieces.serve_window(rt) is None and pieces.pfg.stats["eager_prefill"] == 0
    ex.header = (pg.seq_of(rt._cursor.round, 0, LAYERS), 0, 1, 300)
    ex.flag = 0                                                # no flag, no request
    assert pieces.serve_window(rt) is None and pieces.pfg.stats["eager_prefill"] == 0


def test_the_live_eager_line_comes_at_the_first_and_every_64th_window_per_reason(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, pull=True)
    logs.clear()
    for i in range(130):
        pieces.pfg.note_eager("pull-mode partials", 300, 1)
    lines = [s for s in logs if "EAGER" in s]
    assert len(lines) == 3, lines                                   # 1, 64, 128
    assert "this reason 1x" in lines[0] and "this reason 64x" in lines[1] and "this reason 128x" in lines[2]
    pieces.pfg.note_eager("another reason", 10, 2)
    assert len([s for s in logs if "EAGER" in s]) == 4, "a new reason is named at once"
    assert pieces.pfg.stats["eager_prefill"] == 131


def test_mutant_a_silent_eager_is_caught(monkeypatch):
    def run():
        pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, pull=True)
        eager_ok(pieces, pf, ex, rt, "pull-mode partials")

    run()
    m = mutant(PFG, "            pfg.note_eager(why or \"not routed\", dense0, h_n)\n", "", "pfg_silent")
    monkeypatch.setattr(sys.modules[__name__], "PFG", m)
    assert caught(run)
    monkeypatch.undo()


# ======================================================================================================================================
# (5) VRAM
# ======================================================================================================================================
def test_the_measured_cost_is_booked_in_the_ledger_and_printed(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, build_only=True)
    total = LAYERS * len(pieces.ladder)
    # the card's free MiB fall by 100 over the capture (a function of the graphs made so far): the pool growth is 100 MiB
    monkeypatch.setattr(pieces, "_free_mib", lambda: 4000 - (100 * len(FakeGraph.made)) // total)
    gr.state.arm_dry()
    pieces.capture(POOL0)
    pfg = pieces.pfg
    assert pfg.pool_mib == 100 and pfg.static_mib > 0
    name, mib, phase, source = led.booked[-1]
    assert name == PFG.LEDGER_ITEM and phase == "capture" and "measured" in source
    assert mib == pfg.static_mib + pfg.pool_mib == pieces.booked_mib
    on = [s for s in logs if "FORMHP-PEER-PFGRAPH ON" in s][0]
    assert f"static buffers {pfg.static_mib} MiB" in on and "pool growth 100 MiB MEASURED" in on and "booked in the card ledger" in on


def test_mutant_no_pool_booking_is_caught(monkeypatch):
    def run():
        pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
        assert led.booked and led.booked[-1][0] == PFG.LEDGER_ITEM and led.booked[-1][1] == pieces.pfg.static_mib + pieces.pfg.pool_mib

    run()
    m = mutant(PFG, "                led.book(LEDGER_ITEM, self.booked_mib, \"capture\", \"measured after the prefill piece capture\")", "                pass", "pfg_nobook")
    monkeypatch.setattr(sys.modules[__name__], "PFG", m)
    assert caught(run)
    monkeypatch.undo()


def test_the_vram_guard_leaves_a_bucket_out_by_name_and_keeps_the_rest(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, build_only=True)
    need = {B: PFG.pool_estimate_mib(B, H, TOPK) for B in pieces.ladder}
    monkeypatch.setattr(pieces, "_free_mib", lambda: PFG.FREE_FLOOR_MIB + 9)   # room for the small buckets' estimate only
    gr.state.arm_dry()
    pieces.capture(POOL0)
    pfg = pieces.pfg
    left_out = sorted(B for B in pieces.ladder if PFG.FREE_FLOOR_MIB + 9 - need[B] < PFG.FREE_FLOOR_MIB)
    assert left_out and set(pfg.missing) == set(left_out) and all("physical floor" in w for w in pfg.missing.values())
    assert sorted(pfg.capture_order, reverse=True) == sorted(set(pieces.ladder) - set(left_out), reverse=True)
    assert any("FALLBACK next-larger" in s and "VRAM:" in s for s in logs)


def test_the_floor_is_the_400_mib_near_oom_line():
    assert PFG.FREE_FLOOR_MIB == 400


def test_the_scratch_carve_is_allowed_in_the_piece_scope_only():
    s = pscr.PeerPrefillScratch(rows=2048, top_k=TOPK, hidden=H, moe_intermediate=16, device="cpu")
    n13, n2 = pscr.cache_numels(2048, TOPK, H, 16)
    pscr._capturing = lambda: True
    try:
        assert s.take(n13, n2, torch.bfloat16, "cpu") is None and s.stats["misses"] == 1, "a capture outside the scope: refused as before"
        with s.piece_scope():
            got = s.take(n13, n2, torch.bfloat16, "cpu")
            assert got is not None and got[0].data_ptr() == s.buf.data_ptr()
            assert s._stream is None, "no stream pin inside the scope: the eager window keeps its own"
        assert s.take(n13, n2, torch.bfloat16, "cpu") is None
    finally:
        pscr._capturing = lambda: False


def test_the_piece_body_runs_in_the_scratch_scope(monkeypatch):
    s = pscr.PeerPrefillScratch(rows=2048, top_k=TOPK, hidden=H, moe_intermediate=16, device="cpu")
    seen = []

    class Spy(FakeExperts):
        def call_bf16_masked(self, layer, h, slots, wts):
            seen.append((s._piece_ok, pscr.current() is s))
            return super().call_bf16_masked(layer, h, slots, wts)

    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch, scratch=s, build_only=True)
    rt.experts = Spy()
    gr.state.arm_dry()
    pieces.capture(POOL0)
    assert seen and all(t == (True, True) for t in seen)
    assert s._piece_ok is False and pscr.current() is None, "the scope is left"


# ======================================================================================================================================
# (6) verdict, cursor, hook, wiring
# ======================================================================================================================================
def run_failing(monkeypatch, reason, who=D.C["FORMHP_PARTICIPANT_HOST"], live=None):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    ex.liveness = live
    pf.wire = Wire(rand_chunks([300]))
    pf.wire.fail = (3, reason, who)
    ex.header = (pg.seq_of(0, 0, LAYERS), 0, 1, 300)
    return pieces, rt, gr, pf


def test_a_deadline_is_named_and_poisons_the_cursor(monkeypatch):
    pieces, rt, gr, pf = run_failing(monkeypatch, D.C["FORMHP_ABORT_DEADLINE_REQ"])
    with pytest.raises(FormhpPeerDeadline, match="prefill window 0.*piece_error=-"):
        pieces.serve_window(rt)
    assert rt._cursor.broken is not None and gr.errors, "any failure poisons the cursor, as the decode graph's rounds do"
    assert rt._cursor.round == 0, "a failed window is not a passed round"


def test_a_dead_host_behind_a_deadline_is_peer_gone_by_name(monkeypatch):
    pieces, rt, gr, pf = run_failing(monkeypatch, D.C["FORMHP_ABORT_DEADLINE_REQ"], live=lambda host: "host process exited")
    with pytest.raises(FormhpPeerGone, match="host process exited"):
        pieces.serve_window(rt)


def test_the_mirror_word_is_peer_gone_by_name(monkeypatch):
    pieces, rt, gr, pf = run_failing(monkeypatch, D.C["FORMHP_ABORT_PEER_GONE"])
    with pytest.raises(FormhpPeerGone, match="abort mirror"):
        pieces.serve_window(rt)


def test_a_protocol_break_names_the_piece_error(monkeypatch):
    pieces, rt, gr, pf = run_failing(monkeypatch, D.C["FORMHP_ABORT_PROTOCOL"])
    pieces.pf_state[KC["FORMHP_PF_ERR"]] = KC["FORMHP_PF_ERR_NCHUNKS_DRIFT"]      # sticky: what a refusing kernel leaves
    with pytest.raises(FormhpHeaderMismatch, match="piece_error=NCHUNKS_DRIFT"):
        pieces.serve_window(rt)


def test_an_out_of_range_router_id_is_counted_on_the_device_and_raised_after_the_window(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    real = pieces._arm_window

    def arm(round_no, n_chunks):
        real(round_no, n_chunks)
        pieces.ws.err.fill_(1)                           # what classify_lookups leaves for an id outside 0..E-1

    pieces._arm_window = arm
    with pytest.raises(TierMapError, match="outside 0..15"):
        window(pieces, pf, ex, rt, rand_chunks([200]))
    assert rt._cursor.broken is not None


def test_the_device_counters_ride_the_effect_line_and_the_line_has_the_required_fields(monkeypatch):
    pieces, pf, experts, ex, rt, gr, logs, led = make(monkeypatch)
    logs.clear()
    for r in range(3):
        window(pieces, pf, ex, rt, rand_chunks([2048, 300] if r == 0 else [300]))
    effect = [s for s in logs if s.startswith("FEATURE-EFFECT name=peer-pf-graph")]
    assert len(effect) == 2, "the first two windows, then every 512th"
    line = pieces.pfg.effect_line()
    for field in ("windows=3", "eager_prefill=0", "pad_ratio=", "pool_mib=", "win_ms_p50=", "win_ms_p90=", "ms_per_piece=", "static_mib=", "hist=",
                  "booked_mib=", "phase=full", "lanes=0", "dev_pieces=", "dev_windows=", "dev_err=-"):
        assert field in line, field
    assert pieces.pfg.dev["windows"] == 3 * LAYERS, "the kernel counts (round, layer) windows"
    assert pieces.pfg.dev["pieces"] == pieces.pfg.stats["pieces"] == LAYERS * (2 + 1 + 1), "device count == Python count"
    assert pieces.pfg.win_pct(0.9) >= pieces.pfg.win_pct(0.5) >= 0.0


class _Self:
    """A FormhpPeerRuntime without its constructor: only what _serve_rest reads."""

    def __init__(self, graph, rows=5):
        self.graph, self._cursor, self.rounds_served, self.eager_layers = graph, fw._Cursor(2), 0, []
        self.rows = rows
        self.exchange = types.SimpleNamespace(rank=1)

    _eager_live_note = fw.FormhpPeerRuntime._eager_live_note

    def serve_layer(self, layer):
        self.eager_layers.append(layer)
        self._cursor.advance()
        return self.rows


def test_the_hook_asks_the_pieces_after_the_decode_graph_declined():
    asked = []
    pf = types.SimpleNamespace(serve_window=lambda rt: asked.append(rt) or 4242)
    s = _Self(types.SimpleNamespace(serve_round=lambda: None, pf=pf))
    assert fw.FormhpPeerRuntime._serve_rest(s, 2) == 4242 and asked == [s] and s.rounds_served == 1 and s.eager_layers == []
    s = _Self(types.SimpleNamespace(serve_round=lambda: 7, pf=pf))
    assert fw.FormhpPeerRuntime._serve_rest(s, 2) == 7 and len(asked) == 1, "a round the decode graph served never reaches the pieces"
    s = _Self(types.SimpleNamespace(serve_round=lambda: None, pf=types.SimpleNamespace(serve_window=lambda rt: None)))
    assert fw.FormhpPeerRuntime._serve_rest(s, 2) == 5 and s.eager_layers == [0, 1], "None = the eager loop below"
    s = _Self(types.SimpleNamespace(serve_round=lambda: None, pf=None))
    assert fw.FormhpPeerRuntime._serve_rest(s, 2) == 5, "no pieces (switch off / a stand-in): as before"


def test_the_wiring_order_in_the_graph_runtime_and_the_attach():
    cap = inspect.getsource(pg.FormhpPeerGraphRuntime.capture)
    assert cap.index("arm_graphs[r] = g") < cap.index("self.pf.capture(pool)") < cap.index("self.state.clear_dry()") < cap.index("trim_after_capture")
    att = inspect.getsource(pg.attach_peer_graph)
    assert att.index("_pfg.build(gr, lib=L)") < att.index("gr.capture()") and "capture_graphs" in att
    assert pg.FormhpPeerGraphRuntime.pf is None and "graph_pool" in vars(pg.FormhpPeerGraphRuntime)


def test_the_switch_is_on_by_default_and_off_builds_nothing(monkeypatch):
    assert PFG.enabled() is True
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_PEER_PFGRAPH.get() is True
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_PFGRAPH", "0")
    gr = types.SimpleNamespace(exchange=types.SimpleNamespace(rank=1))
    assert PFG.build(gr) is None


def test_the_effect_name_and_marks_are_each_cards_own(monkeypatch):
    pieces, *_ = make(monkeypatch, build_only=True)
    assert pieces.pfg.mark == "FORMHP-PEER-PFGRAPH" and pieces.pfg.effect_name == "peer-pf-graph"
    v = P.PrefillGraphs(48, (64, 2048), 2048)
    assert v.mark == "FORMHP-V100-PFGRAPH" and v.effect_name == "v100-pf-graph" and v.error is P.V100PeerError and v.bucket_for is P.prefill_bucket_for
    assert "name=v100-pf-graph" in v.effect_line() and "name=peer-pf-graph" in pieces.pfg.effect_line()
    with pytest.raises(P.V100PeerError):
        v.route(3000, 1)
    with pytest.raises(ValueError):
        pieces.pfg.route(3000, 1)
