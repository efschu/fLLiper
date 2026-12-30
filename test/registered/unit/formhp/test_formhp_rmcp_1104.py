# SPDX-License-Identifier: Apache-2.0
"""formhp-rmcp3-1104 (P-e, H2 v3): the cold stream's convert cache, keyed by the CPU ROW GENERATION.

Legs, CPU only (CUDA_VISIBLE_DEVICES="", never -n; TRITON_INTERPRET=1 for the format parity loop):
(1) parity: cached rounds (miss / hit / reorder / GGUF ``wants_layer``) equal the plain convert bitwise AND in shape;
(2) the GENERATION: every CPU-row write path of the real ``HostSwapStore`` (write, write_cpu_rows, write_cpu_bytes+finish,
    ``_finish_cpu_row`` = the flip adoption and the LIVE-CORRUPT rescue, ``row_writing``, the foreign-store fallbacks, the reserve
    release, ``Nvfp4ArenaStore.write``) moves it, and a row rewritten IN PLACE with equal scales serves the NEW bytes
    (the reviewer's repro of r-h2h3-review-1104; red for the mutant "generation missing from the key");
(3) not provable = plain: no generation (a peer's view), a busy row, a row that moved between copy and convert, no copy record,
    rows out of the estimate pool;
(4) budget: ceiling / measured free (+ the pool's own bytes) - keep line, re-measured once a second; budget 0 FREES the pool and resets
    the ledger hold to 0; a pool below two waves backs off; what is held is booked;
(5) cost: the lookup on the scheduler thread is microseconds (the v2 byte probe was 0.59 ms per expert);
(6) format parity over every Form B format through the boot's own cold converter."""

from __future__ import annotations

import os
import re
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=45, suite="base-a-test-cpu")

from flliper.srt import formhp_construct as FC  # noqa: E402
from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU  # noqa: E402
from flliper.srt.layers.moe import formhp_row_gen as RG  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave  # noqa: E402
from flliper.srt.layers.quantization import nvfp4_expert_layouts as nl  # noqa: E402

FIELDS = ("w13", "w2", "s13", "s2", "gs13", "gs2", "gs13_f32", "gs2_f32", "z13", "z2", "g13idx", "g2idx", "sort13", "sort2")
ENV = "FLLIPER_FORMHP_COLD_MCP_MIB"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from flliper.srt import feature_effect as _fe

    _fe.reset_for_tests()
    # the pre-shadow tests below pin the ARMED cache: arm at once (the shadow gate has its own tests, ``_shadow_cfg``)
    monkeypatch.setattr(GpuStreamColdWave, "_MCP_MIN_ROWS", 0)
    monkeypatch.setattr(GpuStreamColdWave, "_MCP_ARM_RATE", 0.0)
    monkeypatch.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", 1)   # exact shadow here; the 1-in-4 sampling has its own tests
    old = os.environ.get(ENV)
    os.environ[ENV] = "8"
    yield
    _fe.reset_for_tests()
    if old is None:
        os.environ.pop(ENV, None)
    else:
        os.environ[ENV] = old


class _Row:
    """A CPU row like the arena's: ggml bytes gu / down, three global scales, and (stamped) a generation."""

    def __init__(self, i=0, sg=1.0, su=1.0, sd=2.0, stamped=True):
        self.gu = torch.arange(i * 4, i * 4 + 4, dtype=torch.uint8).reshape(2, 2).clone()
        self.down = torch.arange(i * 2, i * 2 + 2, dtype=torch.uint8).reshape(2, 1).clone()
        self.sg, self.su, self.sd = sg, su, sd
        if stamped:
            RG.stamp(self)


def _staged(v, sg=1.0, su=1.0, sd=2.0):
    return types.SimpleNamespace(gu=torch.full((2, 2), v, dtype=torch.uint8), down=torch.full((2, 1), v + 1, dtype=torch.uint8),
                                 sg=sg, su=su, sd=sd)


class StubConv:
    wants_layer = False

    def __call__(self, w13, w2, gs13, gs2):
        e = int(w13.shape[0])
        mk = lambda t: torch.stack([t[j].float() + 1.0 for j in range(e)])  # noqa: E731
        return nl.MarlinExpertBlock(mk(w13), mk(w2), mk(gs13).reshape(e, 1), mk(gs2).reshape(e, 1), fmt="nvfp4")


class GgufStub(StubConv):
    wants_layer = True
    seen = None

    def __call__(self, w13, w2, gs13, gs2, layer=None):
        GgufStub.seen = layer
        return StubConv.__call__(self, w13, w2, gs13, gs2)


def _mk(conv=None):
    st = GpuStreamColdWave.__new__(GpuStreamColdWave)
    st.stats = {}
    st.convert = conv if conv is not None else StubConv()
    st.cuda = False
    st.device = torch.device("cpu")
    return st


def _inputs(ids, experts):
    return (torch.stack([experts[r].gu for r in ids]), torch.stack([experts[r].down for r in ids]),
            torch.tensor([float(experts[r].sg) for r in ids]), torch.tensor([float(experts[r].sd) for r in ids]))


def _wave(st, layer, experts, ids, token=1, note=True):
    """What ``__call__`` does for one wave: the copy records the row generations (``_copy_wave``), the convert looks them up."""
    if note:
        st._mcp_note_copy(token, experts, ids)
    a13, a2, asg, asd = _inputs(ids, experts)
    return st._convert_cached(layer, experts, ids, a13, a2, asg, asd, token=token)


def _direct(st, layer, experts, ids):
    a13, a2, asg, asd = _inputs(ids, experts)
    return st._convert_raw(layer, a13, a2, asg, asd)


def _assert_bits(a, b):
    for f in FIELDS:
        ta, tb = getattr(a, f), getattr(b, f)
        assert (ta is None) == (tb is None), f
        if ta is not None:
            assert tuple(ta.shape) == tuple(tb.shape), f
            assert torch.equal(ta, tb), f
    assert a.fmt == b.fmt


# ---------------------------------------------------------------------------------------------------------------------------
# (1) parity
# ---------------------------------------------------------------------------------------------------------------------------
def test_rounds_equal_plain_convert_and_shape():
    st = _mk()
    ex = [_Row(0), _Row(1), _Row(2)]
    a = _wave(st, 3, ex, [0, 1, 2])
    _assert_bits(a, _direct(st, 3, ex, [0, 1, 2]))
    assert st.stats["mcp_miss"] == 3
    b = _wave(st, 3, ex, [0, 1, 2])
    assert st.stats["mcp_hits"] == 3
    _assert_bits(b, _direct(st, 3, ex, [0, 1, 2]))
    c = _wave(st, 3, ex, [2, 0])                      # reorder + subset: all hits
    _assert_bits(c, _direct(st, 3, ex, [2, 0]))
    assert st.stats["mcp_hits"] == 5
    d = _wave(st, 3, ex, [1, 2, 0])                   # partly the same
    _assert_bits(d, _direct(st, 3, ex, [1, 2, 0]))
    # the returned block VIEWS the staging buffer: no second full-wave block lives beside the cache parts
    assert d.w13.data_ptr() == st._mcp_scr[0].w13.data_ptr()


def test_partial_hit_wave_equals_plain():
    st = _mk()
    ex = [_Row(0), _Row(1), _Row(2), _Row(3)]
    _wave(st, 0, ex, [0, 1])
    got = _wave(st, 0, ex, [1, 2, 0, 3])              # hits 1, 0 + misses 2, 3 in the middle of the wave
    _assert_bits(got, _direct(st, 0, ex, [1, 2, 0, 3]))
    assert st.stats["mcp_miss"] == 4 and st.stats["mcp_hits"] == 2


def test_gguf_wants_layer_leg():
    st = _mk(GgufStub())
    ex = [_Row(0), _Row(1)]
    GgufStub.seen = None
    _wave(st, 7, ex, [0, 1])
    assert GgufStub.seen == 7  # miss leg: the layer kw reaches the GGUF converter
    GgufStub.seen = None
    w2 = _wave(st, 7, ex, [0, 1])
    assert GgufStub.seen is None  # full hit: nothing reconverts
    _assert_bits(w2, _direct(st, 7, ex, [0, 1]))
    assert GgufStub.seen == 7  # the direct leg still passes the layer


def test_env_zero_runs_the_plain_path():
    os.environ[ENV] = "0"
    st = _mk()
    ex = [_Row(0), _Row(1)]
    a = _wave(st, 0, ex, [0, 1])
    assert st.stats.get("mcp_hits", 0) == 0 and st.stats.get("mcp_miss", 0) == 0 and getattr(st, "_mcp", None) is None
    _assert_bits(a, _wave(st, 0, ex, [0, 1]))


# ---------------------------------------------------------------------------------------------------------------------------
# (2) the generation: every write path moves it, a rewritten row serves fresh bytes
# ---------------------------------------------------------------------------------------------------------------------------
def _store(n=4):
    rows = [_Row(i, stamped=False) for i in range(n)]
    # NO artificial stamp: the boot's rows get their generation from the store's constructor (review 05.11. MUST W)
    store = SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows})
    return store, rows


def _rewrite_write(store, rows, r, v):
    store.write(TIER_CPU, 0, r, _staged(v))


def _rewrite_rows_batch(store, rows, r, v):
    store.write_cpu_rows([(0, r, _staged(v))])


def _rewrite_bytes_then_finish(store, rows, r, v):
    st = _staged(v)
    store.write_cpu_bytes(0, r, st)
    store.write_cpu_finish(0, r, st)


def _rewrite_flip_adoption(store, rows, r, v):
    """The flip's staging lands bytes in a spare row (window opened first), ``_commit_flip`` then sets the scales; the LIVE-CORRUPT
    rescue refills the row from host storage and ends in the same ``_finish_cpu_row``."""
    SC._seq_open(store, [(0, r)])
    rows[r].gu.copy_(torch.full((2, 2), v, dtype=torch.uint8))
    rows[r].down.copy_(torch.full((2, 1), v + 1, dtype=torch.uint8))
    store._finish_cpu_row(0, r, 1.0, 1.0, 2.0)


def _rewrite_row_writing(store, rows, r, v):
    """The room-RAM copy / KV-AHEAD worker: bytes inside ``row_writing``, adoption (``_adopt_row``) after."""
    with store.row_writing(0, r):
        rows[r].gu.copy_(torch.full((2, 2), v, dtype=torch.uint8))
        rows[r].down.copy_(torch.full((2, 1), v + 1, dtype=torch.uint8))
    KE._adopt_row(store, 0, r, (1.0, 1.0, 2.0)) if hasattr(store, "adopt_row") else store.write(
        TIER_CPU, 0, r, KE._RowView(rows[r].gu, rows[r].down, 1.0, 1.0, 2.0))


def _rewrite_foreign_store(store, rows, r, v):
    """A store without ``_finish_cpu_row`` / ``_row_written`` (tests): the flip's fallback marks the row through the module helper."""
    rows[r].gu.copy_(torch.full((2, 2), v, dtype=torch.uint8))
    rows[r].down.copy_(torch.full((2, 1), v + 1, dtype=torch.uint8))
    SC._mark_row_written(rows[r])


def _rewrite_kv_elastic_mark(store, rows, r, v):
    rows[r].gu.copy_(torch.full((2, 2), v, dtype=torch.uint8))
    rows[r].down.copy_(torch.full((2, 1), v + 1, dtype=torch.uint8))
    KE.mark_row_written(rows[r])


def _rewrite_arena_store(store, rows, r, v):
    """``Nvfp4ArenaStore.write`` (CPU tier): the class is exported, never instantiated live -- stamped anyway."""
    new = _staged(v)
    ar = FC.Nvfp4ArenaStore({}, {0: rows})
    orig = FC._expert_fmt
    FC._expert_fmt = lambda nes: types.SimpleNamespace(ggml_from_native=lambda g, u, d: new)
    try:
        ar.write(TIER_CPU, 0, r, types.SimpleNamespace(gate=None, up=None, down=None))
    finally:
        FC._expert_fmt = orig


WRITE_PATHS = [_rewrite_write, _rewrite_rows_batch, _rewrite_bytes_then_finish, _rewrite_flip_adoption, _rewrite_row_writing,
               _rewrite_foreign_store, _rewrite_kv_elastic_mark, _rewrite_arena_store]


@pytest.mark.parametrize("path", WRITE_PATHS, ids=lambda f: f.__name__[len("_rewrite_"):])
def test_every_write_path_moves_the_generation_and_the_cache_serves_the_new_bytes(path):
    """The reviewer's repro (r-h2h3-review-1104, H2 v1): SAME row address, SAME scales, another expert's bytes. Mutant "generation
    missing from the key" / "this path does not stamp" -> the old block is served."""
    store, rows = _store()
    st = _mk()
    _wave(st, 0, rows, [0, 1])                     # expert A of rows 0 and 1 is converted and cached
    g0 = RG.gen(rows[0])
    assert g0 > 0
    path(store, rows, 0, 77)                       # a swap puts ANOTHER expert into row 0 (equal scales)
    assert RG.gen(rows[0]) > g0, "this write path did not move the row's generation"
    assert RG.gen(rows[1]) > 0
    got = _wave(st, 0, rows, [0, 1])
    _assert_bits(got, _direct(st, 0, rows, [0, 1]))           # row 0: the NEW bytes
    assert st.stats["mcp_miss"] == 3 and st.stats["mcp_hits"] == 1   # row 1 still hits, row 0 re-converted


def test_release_makes_the_row_busy_until_the_next_write():
    store, rows = _store()
    rows[2]._reserve, rows[2]._filled = True, True
    store.madvise_fn = lambda start, size: 0
    g = RG.gen(rows[2])
    assert g > 0
    store.release_cpu_row(0, 2)                  # tiny test rows own no whole page: returns 0 bytes, the row is released all the same
    assert rows[2]._filled is False and RG.gen(rows[2]) == RG.BUSY
    store.write(TIER_CPU, 0, 2, _staged(5))
    assert RG.gen(rows[2]) > g


def test_a_write_window_makes_the_row_busy_and_the_complete_write_stamps_a_new_one():
    store, rows = _store()
    g = RG.gen(rows[1])
    with store.row_writing(0, 1):
        assert RG.gen(rows[1]) == RG.BUSY          # open window: no cache may use the row
    assert RG.gen(rows[1]) == RG.BUSY              # stays open after the block (bytes new, scales not yet)
    store._finish_cpu_row(0, 1, 1.0, 1.0, 2.0)
    assert RG.gen(rows[1]) > g


def test_generation_counter_is_unique_across_rows_and_threads():
    rows = [types.SimpleNamespace() for _ in range(400)]
    seen, lock = [], threading.Lock()

    def work(chunk):
        out = [RG.stamp(r) for r in chunk]
        with lock:
            seen.extend(out)

    ths = [threading.Thread(target=work, args=(rows[i::4],)) for i in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert len(seen) == 400 and len(set(seen)) == 400 and min(seen) > 0
    assert RG.gen(types.SimpleNamespace()) == 0 and RG.gen(types.SimpleNamespace(_row_gen=True)) == 0


def test_key_changes_with_the_generation_alone():
    store, rows = _store()
    st = _mk()
    st._mcp_note_copy(1, rows, [0, 1])
    k1 = st._mcp_keys(0, rows, [0, 1], 1)
    store._row_written(0, 0, rows[0])               # nothing but a generation move (bytes and scales equal)
    st._mcp_note_copy(1, rows, [0, 1])
    k2 = st._mcp_keys(0, rows, [0, 1], 1)
    assert k1[0] != k2[0] and k1[1] == k2[1]
    assert k1[0][:2] == k2[0][:2] and k1[0][3:] == k2[0][3:] and k1[0][2] != k2[0][2]


def test_writer_census_no_unlisted_cpu_row_writer():
    """Tripwire (broadened, review 05.11. S-c): (a) the places that OPEN a CPU-row write window (``_row_seq_open`` / ``_seq_open`` /
    ``row_writing``) and (b) every statement that copies bytes into a CPU row -- ``.copy_`` / ``view(-1).copy_`` into old / d / row / dst, the
    ``_foreach_copy_`` into the spare rows (``for d in dsts for t in (d.gu, d.down)``), the engine landing (``d.gu.data_ptr() for d in dsts``),
    ``os.preadv`` / ``_pread_into`` / ``_pread_record`` of the room copy -- counted per file against the audited number. A new writer must open
    a window (-> busy) and end in ``_row_written`` / ``_finish_cpu_row`` (-> stamp) and be added here."""
    root = os.path.join(os.path.dirname(FC.__file__), "..")
    pat_a = re.compile(r"\b_?row_seq_open\(|\b_seq_open\(|\brow_writing\(")
    pat_b = re.compile(r"\b(?:old|d|row|dst)\.(?:gu|down)(?:\.view\(-1\))?\.copy_\(|for d in dsts for t in \(d\.gu, d\.down\)|"
                       r"\(d\.(?:gu|down)\.data_ptr\(\) for d in dsts\)|\bos\.preadv\(|_pread_into\(|_pread_record\(")
    want_a = {"srt/layers/moe/formhp_swap_cascade.py": 7,    # _seq_open x3 (flip staging), _row_seq_open x4 (write_cpu_rows / row_writing / bytes / finish)
              "srt/layers/moe/formhp_nan_response.py": 1,    # the quarantine's rescue
              "srt/formhp_kv_elastic.py": 0, "srt/formhp_room_copy.py": 0}   # these two call ``w(l, r)`` = the store's row_writing
    # room_copy 9 (line state with RC v3): the READ side of RC v3 matches the pattern -- ``_pread_into`` (definition + 2 uses), ``os.preadv``
    # (in ``_pread_into`` and in ``_pread_record``), ``_pread_record`` (definition + the call in ``_from_store``) and the checkpoint's
    # ``row.gu/down.copy_`` -- but every one of them writes only through ``RowSource.fill``, which is called from a lane INSIDE ``row_writing``
    # (busy), from the LIVE-CORRUPT rescue into an already opened spare row / a scratch row, and from the audit into a scratch row ``ref``.
    want_b = {"srt/layers/moe/formhp_swap_cascade.py": 13, "srt/formhp_kv_elastic.py": 2, "srt/formhp_construct.py": 2,
              "srt/formhp_room_copy.py": 9}
    got_a, got_b = {}, {}
    for rel in set(want_a) | set(want_b):
        with open(os.path.join(root, rel)) as f:
            src = f.read()
        if rel in want_a:
            got_a[rel] = len([ln for ln in src.split("\n") if pat_a.search(ln) and "def " not in ln and not ln.strip().startswith("#")])
        if rel in want_b:
            got_b[rel] = len(pat_b.findall(src))
    assert got_a == want_a, ("a write-window opener was added/removed -- audit it (busy/stamp), then update this census", got_a)
    assert got_b == want_b, ("a CPU-row byte writer was added/removed -- audit it against formhp_row_gen (stamp / busy), then update "
                             "this census", got_b)


# ---------------------------------------------------------------------------------------------------------------------------
# (3) not provable -> plain
# ---------------------------------------------------------------------------------------------------------------------------
def test_rows_without_a_generation_never_enter_the_cache():
    """A peer sees the host's bytes through shared memory and no generation travels with them; the review's alias repro
    (rows are plain namespaces) must stay exact and the pool must not even exist."""
    st = _mk()
    row = types.SimpleNamespace(sg=1.0, su=1.0, sd=1.0, gu=torch.full((2, 2), 3, dtype=torch.uint8),
                                down=torch.full((2, 1), 3, dtype=torch.uint8))
    first = _wave(st, 5, [row], [0])
    _assert_bits(first, _direct(st, 5, [row], [0]))
    row.gu = torch.full((2, 2), 9, dtype=torch.uint8)            # another expert's bytes, same row, same scales
    row.down = torch.full((2, 1), 9, dtype=torch.uint8)
    got = _wave(st, 5, [row], [0])
    _assert_bits(got, _direct(st, 5, [row], [0]))
    assert st.stats.get("mcp_nogen", 0) == 2 and st.stats.get("mcp_miss", 0) == 0 and getattr(st, "_mcp", None) is None


def test_a_busy_row_takes_the_plain_path():
    store, rows = _store()
    st = _mk()
    _wave(st, 0, rows, [0, 1])
    SC._seq_open(store, [(0, 1)])                                # a window opened on row 1 (bytes in flight)
    got = _wave(st, 0, rows, [0, 1])
    _assert_bits(got, _direct(st, 0, rows, [0, 1]))
    assert st.stats["mcp_nogen"] == 2  # rows


def test_a_row_that_moved_between_copy_and_convert_is_not_cached():
    """The H2D reads the row at some moment after the copy was queued; a commit between the copy and the convert makes the
    generation read at convert time describe different bytes than the DMA moved. Mutant: keys from the CONVERT-time generation."""
    store, rows = _store()
    st = _mk()
    st._mcp_note_copy(1, rows, [0, 1])                           # copy queued under generation g
    store.write(TIER_CPU, 0, 0, _staged(55))                     # a swap commit lands before the convert runs
    a13, a2, asg, asd = _inputs([0, 1], rows)
    got = st._convert_cached(0, rows, [0, 1], a13, a2, asg, asd, token=1)
    _assert_bits(got, _direct(st, 0, rows, [0, 1]))
    assert st.stats["mcp_nogen"] == 2 and st.stats.get("mcp_miss", 0) == 0
    after = _wave(st, 0, rows, [0, 1])                           # the next copy sees the new generation: cached from here on
    _assert_bits(after, _direct(st, 0, rows, [0, 1]))
    assert st.stats["mcp_miss"] == 2


def test_no_copy_record_or_another_wave_in_the_half_is_plain():
    store, rows = _store()
    st = _mk()
    a13, a2, asg, asd = _inputs([0, 1], rows)
    _assert_bits(st._convert_cached(0, rows, [0, 1], a13, a2, asg, asd, token=None), _direct(st, 0, rows, [0, 1]))
    _assert_bits(st._convert_cached(0, rows, [0, 1], a13, a2, asg, asd, token=9), _direct(st, 0, rows, [0, 1]))
    st._mcp_note_copy(9, rows, [2, 3])                           # the half now holds ANOTHER wave
    _assert_bits(st._convert_cached(0, rows, [0, 1], a13, a2, asg, asd, token=9), _direct(st, 0, rows, [0, 1]))
    assert st.stats["mcp_nogen"] == 6


def test_rows_out_of_the_estimate_pool_are_not_provable():
    """formhp-copyahead2: pool rows moved device -> device carry the bytes of an EARLIER copy -- no generation to trust."""
    store, rows = _store()
    st = _mk()
    st._mcp_note_copy(1, rows, [0, 1], unknown=True)
    a13, a2, asg, asd = _inputs([0, 1], rows)
    got = st._convert_cached(0, rows, [0, 1], a13, a2, asg, asd, token=1)
    _assert_bits(got, _direct(st, 0, rows, [0, 1]))
    assert st.stats["mcp_nogen"] == 2


def test_copy_wave_records_the_generations_before_the_copy_is_queued():
    """``_copy_wave`` itself (CPU: no stream) leaves the record the convert later reads."""
    store, rows = _store(3)
    st = _mk()
    st.spans = types.SimpleNamespace(mark=lambda *a, **k: 0, add=lambda *a, **k: None)
    st._copy_stream = None
    w13b = torch.zeros((3, 2, 2), dtype=torch.uint8)
    w2b = torch.zeros((3, 2, 1), dtype=torch.uint8)
    st._copy_wave(rows, [0, 2], (w13b, w2b), None)
    rec = st._mcp_cg[id(w13b)]
    assert rec == (id(rows), (0, 2), (RG.gen(rows[0]), RG.gen(rows[2])))
    st._copy_wave(rows, [1], (w13b, w2b), None, picked=([0], torch.zeros(1, 2, 2, dtype=torch.uint8), torch.zeros(1, 2, 1, dtype=torch.uint8)))
    assert st._mcp_cg[id(w13b)][2] is None


# ---------------------------------------------------------------------------------------------------------------------------
# (4) budget, release, booking
# ---------------------------------------------------------------------------------------------------------------------------
def _ledger(monkeypatch):
    from flliper.srt import formhp_vram_ledger as _fvl

    booked = []
    monkeypatch.setattr(_fvl, "hold", lambda name, mib, *a, **k: booked.append((name, float(mib))))
    return booked


def test_budget_and_ledger_booking(monkeypatch):
    booked = _ledger(monkeypatch)
    st = _mk()
    store, rows = _store(2)
    os.environ[ENV] = "256"
    assert st._mcp_budget_mib() == 256              # CPU: measured against nothing, the ceiling stands
    _wave(st, 0, rows, [0, 1])
    assert booked and booked[-1][0] == "cold MCP convert pool" and booked[-1][1] > 0.0
    held = (st._mcp_bytes + st._mcp_scr_bytes) / 2 ** 20
    assert booked[-1][1] == pytest.approx(held)


def test_measured_free_caps_the_pool_and_a_tight_peer_disables_it(monkeypatch):
    st = _mk()
    st.cuda = True
    os.environ[ENV] = "256"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (512 * 2 ** 20, 32768 * 2 ** 20))   # little free
    assert st._mcp_budget_mib(now=100.0) == 0       # 512 free - 1024 keep: no pool on this card
    st._mcp_budget_memo = None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (4096 * 2 ** 20, 32768 * 2 ** 20))
    assert st._mcp_budget_mib(now=200.0) == 256     # the ceiling binds before the free line
    # the pool's own bytes are added back: free 1100 MiB after the pool took 300 MiB -> (1100 + 300) - 1024 = 376 -> 256
    st._mcp_budget_memo = None
    st._mcp_bytes, st._mcp_scr_bytes = 200 * 2 ** 20, 100 * 2 ** 20
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (1100 * 2 ** 20, 32768 * 2 ** 20))
    assert st._mcp_budget_mib(now=300.0) == 256
    st._mcp_budget_memo = None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: (900 * 2 ** 20, 32768 * 2 ** 20))
    assert st._mcp_budget_mib(now=400.0) == 176     # (900 + 300) - 1024


def test_budget_is_measured_once_per_second_not_per_wave(monkeypatch):
    st = _mk()
    st.cuda = True
    calls = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev=None: calls.append(1) or (4096 * 2 ** 20, 32768 * 2 ** 20))
    os.environ[ENV] = "256"
    for i in range(100):
        st._mcp_budget_mib(now=10.0 + i * 0.005)
    assert len(calls) == 1
    st._mcp_budget_mib(now=12.0)
    assert len(calls) == 2


def test_budget_zero_frees_the_pool_and_resets_the_ledger_hold(monkeypatch):
    """Review (c): at budget 0 the old pool and the staging block stayed allocated and booked (up to 256 MiB on a tight 3080).
    Mutant: the plain path without the release."""
    booked = _ledger(monkeypatch)
    st = _mk()
    store, rows = _store(3)
    _wave(st, 0, rows, [0, 1, 2])
    _wave(st, 0, rows, [0, 1, 2])                 # the second (all hit) wave builds the staging block
    assert st._mcp and st._mcp_scr is not None and st._mcp_bytes > 0 and st._mcp_scr_bytes > 0
    booked.clear()
    st._mcp_budget_memo = (time.monotonic(), 0)                  # the card got tight: budget 0
    got = _wave(st, 0, rows, [0, 1, 2])
    _assert_bits(got, _direct(st, 0, rows, [0, 1, 2]))
    assert st._mcp is None and st._mcp_scr is None and st._mcp_bytes == 0 and st._mcp_scr_bytes == 0
    assert booked and booked[-1] == ("cold MCP convert pool", 0.0)
    assert st.stats["mcp_released"] == 1
    st._mcp_budget_memo = None                                    # and it comes back when the card has room again
    again = _wave(st, 0, rows, [0, 1, 2])
    _assert_bits(again, _direct(st, 0, rows, [0, 1, 2]))
    assert st._mcp and st.stats["mcp_miss"] == 6


def test_a_pool_below_two_waves_backs_off_and_holds_nothing(monkeypatch):
    booked = _ledger(monkeypatch)
    st = _mk()
    store, rows = _store(4)
    st._mcp_budget_memo = (time.monotonic(), 1)                  # 1 MiB: fine for the stub rows ...
    _wave(st, 0, rows, [0, 1, 2, 3])
    assert st._mcp is not None
    row_b = next(iter(st._mcp.values())).nbytes()
    st._mcp_budget_memo = (time.monotonic(), 0)
    st._mcp_release("test")
    big = [_Row(i) for i in range(4)]
    for r in big:
        r.gu = torch.zeros((2, 2), dtype=torch.uint8)
    st2 = _mk(); st2.stats = {}
    class Fat(StubConv):
        def __call__(self, w13, w2, gs13, gs2):
            e = int(w13.shape[0])
            return nl.MarlinExpertBlock(torch.zeros((e, 1 << 18)), w2.float(), gs13.reshape(e, 1), gs2.reshape(e, 1), fmt="nvfp4")
    st2.convert = Fat()
    st2._mcp_budget_memo = (time.monotonic(), 1)                 # 1 MiB budget, 1 MiB per row
    got = _wave(st2, 0, big, [0, 1, 2, 3])
    assert st2.stats.get("mcp_toosmall") == 1 and getattr(st2, "_mcp", None) is None and st2._mcp_held_bytes() == 0
    assert got.w13.shape[0] == 4
    _wave(st2, 0, big, [0, 1, 2, 3])                              # backed off: no second attempt inside the window
    assert st2.stats.get("mcp_toosmall") == 1


def test_lru_hits_stay_and_the_oldest_go_when_over_budget():
    st = _mk()
    store, rows = _store(6)
    st._mcp_budget_memo = (time.monotonic(), 1)                  # 1 MiB: the stub rows are tiny, shrink via monkey budget below
    # tiny budget in BYTES through a fake row size: make entries ~64 KiB each
    class Fat(StubConv):
        def __call__(self, w13, w2, gs13, gs2):
            e = int(w13.shape[0])
            return nl.MarlinExpertBlock(torch.zeros((e, 16384)), w2.float(), gs13.reshape(e, 1), gs2.reshape(e, 1), fmt="nvfp4")
    st.convert = Fat()
    st._mcp_budget_memo = (time.monotonic(), 1)                  # 1 MiB = 16 entries of 64 KiB, wave of 2 + staging 2 -> plenty
    for ids in ([0, 1], [2, 3], [4, 5], [0, 1], [2, 3]):
        _wave(st, 0, rows, ids)
    assert st.stats["mcp_hits"] == 4 and st.stats["mcp_miss"] == 6
    keys = [k[1] for k in st._mcp]
    assert keys[-2:] == [2, 3]                                    # the last hits are the most recently used


# ---------------------------------------------------------------------------------------------------------------------------
# (5) cost of the lookup on the scheduler thread
# ---------------------------------------------------------------------------------------------------------------------------
def test_lookup_cost_is_microseconds_per_expert():
    """H2 v2's byte probe was measured 0.59 ms per expert on the rig (tolist + tuple + hash over 7200 values). The generation key
    is a getattr per row: a 32-expert wave's lookup (copy note + key build + dict probes) must stay far under that."""
    rows = [_Row(i % 7) for i in range(32)]
    for r in rows:   # the real Form B row shape (gu [1280, 40, 36], down [2560, 10, 36] uint8): the v2 probe read 7200 values of it
        r.gu = torch.zeros((1280, 40, 36), dtype=torch.uint8)
        r.down = torch.zeros((2560, 10, 36), dtype=torch.uint8)
    st = _mk()
    ids = list(range(32))
    st._mcp_note_copy(1, rows, ids)
    keys = st._mcp_keys(0, rows, ids, 1)
    cache = {k: object() for k in keys}
    ts = []
    for _ in range(50):
        t0 = time.perf_counter()
        st._mcp_note_copy(1, rows, ids)
        ks = st._mcp_keys(0, rows, ids, 1)
        for k in ks:
            cache.get(k)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    med_us = ts[len(ts) // 2] * 1e6
    print("lookup 32 experts: median %.1f us = %.2f us/expert" % (med_us, med_us / 32))
    assert med_us / 32 < 100.0   # v2's probe: 590 us/expert


def test_reference_chain_row_batched():
    """(4a) the real NVFP4 reference chain: batch == stacked singles, bitwise (the premise of the view block)."""
    g = torch.Generator().manual_seed(7)
    gu = torch.randint(0, 256, (2, 128, 1, 36), dtype=torch.uint8, generator=g)
    dn = torch.randint(0, 256, (2, 64, 1, 36), dtype=torch.uint8, generator=g)
    gs13 = torch.tensor([1.0, 2.0 ** -3], dtype=torch.float32)
    gs2 = torch.tensor([0.5, 1.0], dtype=torch.float32)
    from flliper.srt.layers.moe.formhp_cold_stream import reference_ggml_gate_up_to_marlin as ref

    batch = ref(gu, dn, gs13, gs2)
    singles = [ref(gu[j:j + 1], dn[j:j + 1], gs13[j:j + 1], gs2[j:j + 1]) for j in range(2)]
    for f in batch.fields():
        assert torch.equal(getattr(batch, f), torch.cat([getattr(s, f) for s in singles], dim=0)), f


def test_per_format_converter_row_batched(tmp_path):
    """(4b) every Form B format through its OWN boot's cold converter: batch == stacked singles bitwise; every carried field
    (incl. zeros / g_idx / sort) has the leading expert dimension the assemble relies on."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
    import formhp_conformance_synth_1031 as Y
    from flliper.srt import expfmt as E

    for c in list(Y.CASES) + [next(x for x in Y.CASES if x.id == "nvfp4")]:
        d = Y.Data(c)
        d.root = d.write(str(tmp_path / c.id))
        os.environ.pop("FLLIPER_FORMHP_EXPERT_FORMAT", None)
        f = E.activate_from_checkpoint(d.root)
        try:
            conv = f.cold_convert()
            wl = bool(getattr(conv, "wants_layer", False))

            def gb(e):  # the production chain: checkpoint rows -> the boot format's CPU row (formhp_construct's loader)
                pr = tuple(f.load_projection(d.root, 0, e, p) for p in ("gate_proj", "up_proj", "down_proj"))
                return f.ggml_from_native(*pr)

            ga, gbx = gb(0), gb(1)
            mk_batch = lambda xs, fld: torch.stack([getattr(x, fld) for x in xs])  # noqa: E731
            sc = lambda xs, nm: torch.tensor([getattr(x, nm) for x in xs], dtype=torch.float32)  # noqa: E731
            kw = {"layer": 0} if wl else {}
            batch = conv(mk_batch([ga, gbx], "gu"), mk_batch([ga, gbx], "down"), sc([ga, gbx], "sg"), sc([ga, gbx], "sd"), **kw)
            singles = []
            for x in (ga, gbx):
                kw1 = {"layer": 0} if wl else {}
                singles.append(conv(x.gu.unsqueeze(0), x.down.unsqueeze(0), torch.tensor([x.sg]), torch.tensor([x.sd]), **kw1))
            for fld in batch.fields() + tuple(t for t in ("gs13_f32", "gs2_f32") if getattr(batch, t, None) is not None):
                tb = getattr(batch, fld)
                assert int(tb.shape[0]) == 2, (c.id, fld, tuple(tb.shape))  # leading expert dim on EVERY carried field
                assert torch.equal(tb, torch.cat([getattr(s, fld) for s in singles], dim=0)), (c.id, fld)
        finally:
            E.set_current(None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))


# ---------------------------------------------------------------------------------------------------------------------------
# review 05.11.: MUST W (boot rows), MUST K (no blocking device call), S-a (hit rate), S-b (transients)
# ---------------------------------------------------------------------------------------------------------------------------
def test_boot_rows_are_stamped_by_the_store_and_the_second_wave_hits():
    """MUST W: rows the loader filled (and ``relocate_into_share`` rebound) carry no generation; the store's constructor stamps them. No
    artificial stamp here. Mutant: no ``stamp_boot_rows`` -> every wave is ``nogen`` (plain)."""
    rows = [_Row(i, stamped=False) for i in range(3)]
    assert all(RG.gen(r) == 0 for r in rows)
    store = SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows})
    assert store.boot_rows_stamped == 3 and all(RG.gen(r) > 0 for r in rows)
    st = _mk()
    _wave(st, 0, rows, [0, 1, 2])
    assert st.stats["mcp_miss"] == 3 and st.stats.get("mcp_nogen", 0) == 0
    _wave(st, 0, rows, [0, 1, 2])
    assert st.stats["mcp_hits"] == 3


def test_unfilled_reserve_rows_stay_unstamped_until_written():
    full = _Row(0, stamped=False)
    lazy = _Row(1, stamped=False)
    lazy._reserve, lazy._filled = True, False
    store = SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: [full, lazy]})
    assert RG.gen(full) > 0 and RG.gen(lazy) == 0 and store.boot_rows_stamped == 1
    store.write(TIER_CPU, 0, 1, _staged(5))
    assert RG.gen(lazy) > 0


def _spy_device_calls(monkeypatch):
    """Count every call that would block the host on CUDA in the miss path: ``torch.as_tensor(..., device=...)`` and ``Tensor.to(device)``."""
    calls = []
    real_as = torch.as_tensor

    def as_tensor(data, *a, **k):
        calls.append(("as_tensor", k.get("device")))
        return real_as(data, *a, **k)

    monkeypatch.setattr(torch, "as_tensor", as_tensor)
    real_to = torch.Tensor.to

    def to(self, *a, **k):
        if (a and not isinstance(a[0], torch.dtype)) or "device" in k:
            calls.append(("to", a[:1] or k.get("device")))
        return real_to(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "to", to)
    return calls


def test_full_miss_wave_makes_no_device_call_and_returns_the_plain_block(monkeypatch):
    """MUST K: a cold wave (the usual wide pass) builds no index tensor and no select -- ``torch.as_tensor(list, device=cuda)`` is a
    blocking copy + stream sync on the scheduler thread (the review counted 1 + n_miss per wave). Mutant: ``index_select`` / ``select`` back."""
    store, rows = _store(4)
    st = _mk()
    calls = _spy_device_calls(monkeypatch)
    got = _wave(st, 0, rows, [0, 1, 2, 3])
    assert st.stats["mcp_miss"] == 4
    assert calls == [], calls                       # 0 per wave (the review counted 5)
    _assert_bits(got, _direct(st, 0, rows, [0, 1, 2, 3]))
    assert getattr(st, "_mcp_scr", None) is None    # a full miss needs no staging copy: the plain block is the answer


def test_all_hit_wave_makes_no_device_call(monkeypatch):
    store, rows = _store(4)
    st = _mk()
    _wave(st, 0, rows, [0, 1, 2, 3])
    calls = _spy_device_calls(monkeypatch)
    _wave(st, 0, rows, [3, 1, 0, 2])
    assert calls == [] and st.stats["mcp_hits"] == 4


def test_partial_miss_index_is_pinned_and_non_blocking(monkeypatch):
    """The only index tensor left (a wave with hits AND misses) goes to the card pinned and ``non_blocking=True``."""
    seen = {}
    real_pin = torch.Tensor.pin_memory

    def pin(self, *a, **k):
        seen["pinned"] = True
        return self

    monkeypatch.setattr(torch.Tensor, "pin_memory", pin)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self, *a, **k: seen.get("pinned", False))      # (the stand-in hands the same tensor back: it says that it is page-locked now)
    real_to = torch.Tensor.to

    def to(self, *a, **k):
        if a and getattr(a[0], "type", None) == "cuda":
            seen["to"] = dict(k)
            return self
        return real_to(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "to", to)
    idx = GpuStreamColdWave._mcp_index([2, 5], types.SimpleNamespace(type="cuda"))
    assert seen.get("pinned") and seen["to"] == {"non_blocking": True} and idx.tolist() == [2, 5]
    monkeypatch.setattr(torch.Tensor, "pin_memory", real_pin)
    seen.clear()
    assert GpuStreamColdWave._mcp_index([1], torch.device("cpu")).tolist() == [1] and not seen   # cpu device: a plain tensor


def test_partial_miss_wave_has_no_as_tensor_and_equals_plain(monkeypatch):
    store, rows = _store(4)
    st = _mk()
    _wave(st, 0, rows, [0, 1])
    calls = _spy_device_calls(monkeypatch)
    got = _wave(st, 0, rows, [0, 2, 1, 3])
    assert [c for c in calls if c[0] == "as_tensor"] == []
    _assert_bits(got, _direct(st, 0, rows, [0, 2, 1, 3]))


def test_cache_entries_own_their_storage():
    """``clone()`` of a slice, not a view: evicting an entry frees ITS bytes and the wave block can be dropped (a view of the wave block
    would pin every wave in the LRU)."""
    store, rows = _store(3)
    st = _mk()
    mb = _wave(st, 0, rows, [0, 1, 2])
    ent = next(iter(st._mcp.values()))
    assert ent.w13.untyped_storage().data_ptr() != mb.w13.untyped_storage().data_ptr()
    assert ent.w13.untyped_storage().nbytes() == ent.w13.numel() * ent.w13.element_size()


def test_feature_effect_names_the_hit_rate_and_a_dead_pool_is_no_effect():
    from flliper.srt import feature_effect as fe

    fe.reset_for_tests()
    st = _mk()
    for k in range(6):                                # eight distinct rows per wave, never repeated: every row a miss
        r2 = [_Row(i, stamped=False) for i in range(8)]
        SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: r2})
        _wave(st, 0, r2, list(range(8)), token=10 + k)
    f = fe._FEATURES["cold_convert_cache"]
    v = f.verdict_fn(f, 60)
    assert v[0] == "NO_EFFECT" and "hit_rate=0.000" in v[2] and "pure extra work" in v[1]
    fe.reset_for_tests()
    store, rows = _store(4)
    for _ in range(4):                                # the same rows again and again: 1 miss wave, 3 hit waves
        _wave(st, 1, rows, [0, 1, 2, 3])
    f = fe._FEATURES["cold_convert_cache"]
    v = f.verdict_fn(f, 60)
    assert v[0] == "OK" and "hit_rate=0.750" in v[2]
    assert f.samples["metric"] == [0.0, 1.0, 1.0, 1.0]       # the per-wave hit fraction series (the FEATURE-EFFECT metric itself)
    fe.reset_for_tests()
    st2 = _mk()
    _wave(st2, 0, [types.SimpleNamespace(sg=1.0, su=1.0, sd=1.0, gu=torch.zeros(2, 2, dtype=torch.uint8),
                                         down=torch.zeros(2, 1, dtype=torch.uint8))], [0])
    f = fe._FEATURES["cold_convert_cache"]
    v = f.verdict_fn(f, 60)
    assert v[0] == "NO_EFFECT" and "no usable generation" in v[1]
    fe.reset_for_tests()


def test_partial_miss_transient_is_booked_while_it_lives_and_dropped_after(monkeypatch):
    from flliper.srt import formhp_vram_ledger as _fvl

    booked = []
    monkeypatch.setattr(_fvl, "hold", lambda name, mib, *a, **k: booked.append((name, float(mib))))
    store, rows = _store(4)
    st = _mk()
    _wave(st, 0, rows, [0, 1])
    booked.clear()
    _wave(st, 0, rows, [0, 1, 2, 3])                  # 2 hits + 2 misses
    t = [b for b in booked if b[0] == "cold MCP convert transient"]
    assert len(t) == 2 and t[0][1] > 0.0 and t[1][1] == 0.0      # booked before the miss convert, dropped after
    booked.clear()
    _wave(st, 0, rows, [2, 3])                        # all hit: no transient at all
    assert not [b for b in booked if b[0] == "cold MCP convert transient"]


# ---------------------------------------------------------------------------------------------------------------------------
# review 05.11. (H2 v4 FIX): the shadow LRU -- clones, pool and staging only while the cache WOULD pay (windowed shadow rate >= 5 %)
# ---------------------------------------------------------------------------------------------------------------------------
def _shadow_cfg(mp, win=8, min_rows=16, dwell=2):
    mp.setattr(GpuStreamColdWave, "_MCP_MIN_ROWS", min_rows)
    mp.setattr(GpuStreamColdWave, "_MCP_ARM_RATE", 0.05)
    mp.setattr(GpuStreamColdWave, "_MCP_WIN_WAVES", win)
    mp.setattr(GpuStreamColdWave, "_MCP_DWELL_WAVES", dwell)
    mp.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", 1)


def _clone_spy(mp):
    calls = []
    real = torch.Tensor.clone

    def clone(self, *a, **k):
        calls.append(1)
        return real(self, *a, **k)

    mp.setattr(torch.Tensor, "clone", clone)
    return calls


def _hold_spy(mp):
    from flliper.srt import formhp_vram_ledger as _fvl

    booked = []
    mp.setattr(_fvl, "hold", lambda name, mib, *a, **k: booked.append((name, float(mib))))
    return booked


def test_cold_waves_at_hit_rate_zero_clone_nothing_and_hold_no_pool(monkeypatch):
    """The wide pass: every row new. 0 ``clone()`` calls, no pool, no staging, no ledger booking, the plain block returned. Mutant: always
    armed (the v4 behaviour: n x F clones per wave)."""
    _shadow_cfg(monkeypatch)
    store, rows = _store(4)                          # (the rows' own setup clones: build them before the spy)
    st = _mk()
    clones = _clone_spy(monkeypatch)
    booked = _hold_spy(monkeypatch)
    for k in range(30):                              # a new (layer, row) key set every wave: hit rate 0
        got = _wave(st, k, rows, [0, 1, 2, 3], token=100 + k)
        _assert_bits(got, _direct(st, k, rows, [0, 1, 2, 3]))
    assert clones == [] and getattr(st, "_mcp", None) is None and st._mcp_held_bytes() == 0
    assert getattr(st, "_mcp_scr", None) is None
    assert [b for b in booked if b[1] > 0.0] == [], booked
    assert st._mcp_sh["armed"] is False and st._mcp_sh["rate"] == 0.0 and st.stats["mcp_shadow_waves"] == 30


def test_a_rising_shadow_rate_arms_the_cache_and_a_falling_one_frees_it(monkeypatch):
    _shadow_cfg(monkeypatch)
    store, rows = _store(4)
    st = _mk()
    clones = _clone_spy(monkeypatch)
    booked = _hold_spy(monkeypatch)
    n_shadow = 0
    for k in range(40):                              # the same four rows again and again: the shadow hits
        _wave(st, 0, rows, [0, 1, 2, 3], token=1)
        if st._mcp_sh["armed"]:
            break
        n_shadow += 1
    assert st._mcp_sh["armed"] and st._mcp_sh["rate"] >= 0.05, st._mcp_sh
    assert n_shadow >= 1 and len(clones) > 0 and st._mcp          # the arming wave already filled the pool (the clones) ...
    _wave(st, 0, rows, [0, 1, 2, 3], token=1)                     # ... and the next one serves
    assert st.stats["mcp_hits"] >= 4
    got = _wave(st, 0, rows, [3, 2, 1, 0], token=1)
    _assert_bits(got, _direct(st, 0, rows, [3, 2, 1, 0]))
    # the traffic turns cold: new keys every wave -> the windowed rate falls under 5 % -> the pool is freed, no more clones
    booked.clear()
    for k in range(40):
        _wave(st, 1 + k, rows, [0, 1, 2, 3], token=2 + k)
        if not st._mcp_sh["armed"]:
            break
    assert not st._mcp_sh["armed"]
    _wave(st, 99, rows, [0, 1, 2, 3], token=500)     # the next wave runs in shadow and frees the pool
    assert st._mcp is None and st._mcp_held_bytes() == 0 and booked and booked[-1] == ("cold MCP convert pool", 0.0)
    n = len(clones)
    for k in range(5):
        _wave(st, 200 + k, rows, [0, 1, 2, 3], token=600 + k)
    assert len(clones) == n and st._mcp is None


def test_shadow_capacity_is_the_pools_so_a_long_reuse_distance_never_arms(monkeypatch):
    """Cyclic reuse over 30 pairs against a pool of ~14 entries: LRU hit rate 0. A shadow with a bigger capacity than the pool would report
    100 % and arm a cache that cannot hit. Mutant: unbounded shadow."""
    _shadow_cfg(monkeypatch, win=64, min_rows=32, dwell=2)
    store, rows = _store(30)
    st = _mk()

    class Fat(StubConv):
        def __call__(self, w13, w2, gs13, gs2):
            e = int(w13.shape[0])
            return nl.MarlinExpertBlock(torch.zeros((e, 16384)), w2.float(), gs13.reshape(e, 1), gs2.reshape(e, 1), fmt="nvfp4")

    st.convert = Fat()
    st._mcp_budget_memo = (time.monotonic() + 1e6, 1)       # 1 MiB pool, ~64 KiB rows -> ~14 entries beside the 2-row staging
    for cyc in range(4):
        for i in range(15):
            _wave(st, 0, rows, [2 * i, 2 * i + 1], token=1000 + cyc * 15 + i)
    sh = st._mcp_sh
    assert sh["rate"] == 0.0 and sh["armed"] is False, sh
    assert st.stats["mcp_shadow_waves"] == 60 and getattr(st, "_mcp", None) is None


def test_shadow_with_a_short_reuse_distance_does_arm(monkeypatch):
    _shadow_cfg(monkeypatch, win=64, min_rows=32, dwell=2)
    store, rows = _store(8)
    st = _mk()
    for k in range(30):                                      # 8 rows cycling: distance 8 << the pool
        _wave(st, 0, rows, [(2 * k) % 8, (2 * k + 1) % 8], token=2000 + k)
    assert st._mcp_sh["armed"] and st._mcp_sh["rate"] > 0.5


def test_rows_without_a_generation_leave_the_shadow_untouched(monkeypatch):
    _shadow_cfg(monkeypatch)
    st = _mk()
    row = types.SimpleNamespace(sg=1.0, su=1.0, sd=1.0, gu=torch.zeros(2, 2, dtype=torch.uint8), down=torch.zeros(2, 1, dtype=torch.uint8))
    for k in range(5):
        _wave(st, 0, [row], [0], token=k)
    assert getattr(st, "_mcp_sh", None) is None and getattr(st, "_mcp", None) is None and st.stats["mcp_nogen"] == 5


def test_feature_effect_reports_state_and_shadow_rate(monkeypatch):
    from flliper.srt import feature_effect as fe

    _shadow_cfg(monkeypatch)
    store, rows = _store(4)
    st = _mk()
    for k in range(20):
        _wave(st, k, rows, [0, 1, 2, 3], token=300 + k)
    f = fe._FEATURES["cold_convert_cache"]
    v = f.verdict_fn(f, 60)
    assert v[0] == "NO_EFFECT" and "state=shadow" in v[2] and "shadow_rate=0.000" in v[2] and "NOT held" in v[1]
    fe.reset_for_tests()
    for k in range(40):
        _wave(st, 0, rows, [0, 1, 2, 3], token=1)
        if st._mcp_sh["armed"]:
            break
    _wave(st, 0, rows, [0, 1, 2, 3], token=1)
    _wave(st, 0, rows, [0, 1, 2, 3], token=1)
    f = fe._FEATURES["cold_convert_cache"]
    v = f.verdict_fn(f, 60)
    assert "state=armed" in v[2] and "shadow_rate=" in v[2]


def test_shadow_bookkeeping_costs_microseconds_per_row():
    """A cold 32-row wave's shadow step (probe + insert + window) on the scheduler thread."""
    rows = [_Row(i % 7) for i in range(32)]
    st = _mk()
    ids = list(range(32))
    ts = []
    for k in range(60):
        st._mcp_note_copy(k, rows, ids)
        keys = st._mcp_keys(k, rows, ids, k)
        t0 = time.perf_counter()
        st._mcp_shadow_step(keys, 32, 2_800_000, 256 * 2 ** 20)
        ts.append(time.perf_counter() - t0)
    ts.sort()
    us = ts[len(ts) // 2] * 1e6 / 32
    print("shadow step: %.2f us per row" % us)
    assert us < 20.0


def test_convert_cached_is_defined_once():
    import inspect

    src = inspect.getsource(GpuStreamColdWave)
    assert src.count("    def _convert_cached(") == 1 and src.count("def _convert_cached_locked(") == 1


# ---------------------------------------------------------------------------------------------------------------------------
# review 05.11. (H2 v5 re-review): the shadow's price -- 1-in-4 SAMPLING while not armed, every row when armed
# ---------------------------------------------------------------------------------------------------------------------------
def test_shadow_probes_one_row_in_four_when_not_armed_and_every_row_when_armed(monkeypatch):
    """k = 4 (the env default): ~1/4 of the rows reach the shadow's dict work. Armed: all of them. Mutant: sampling ignored."""
    _shadow_cfg(monkeypatch, win=256, min_rows=10 ** 9, dwell=10 ** 9)    # never decides: pure counting
    monkeypatch.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", 4)
    rows = [_Row(i % 7) for i in range(32)]
    SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows})
    st = _mk()
    for k in range(40):
        st._mcp_note_copy(k, rows, list(range(32)))
        keys = st._mcp_keys(k, rows, list(range(32)), k)
        st._mcp_shadow_step(keys, 32, 2_800_000, 256 * 2 ** 20)
    sh = st._mcp_sh
    assert sh["seen"] == 40 * 32 and 0.15 < sh["fed"] / sh["seen"] < 0.35, (sh["fed"], sh["seen"])
    sh["armed"] = True                                                   # armed: every row is probed
    f0, s0 = sh["fed"], sh["seen"]
    st._mcp_note_copy(99, rows, list(range(32)))
    st._mcp_shadow_step(st._mcp_keys(99, rows, list(range(32)), 99), 32, 2_800_000, 256 * 2 ** 20)
    assert sh["fed"] - f0 == 32 and sh["seen"] - s0 == 32


def test_sampled_shadow_rate_stays_right(monkeypatch):
    """The rate read as hits / sampled rows is the true rate: a cold stream stays at 0, a stream whose reuse period (3 waves) is NOT a multiple
    of 4 -- which a WAVE sample would read as 0 -- reads high and arms, and the hit-rate estimate is close to the exact (k = 1) one."""
    for every in (1, 4):
        _shadow_cfg(monkeypatch, win=256, min_rows=64, dwell=2)
        monkeypatch.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", every)
        store, rows = _store(48)
        st = _mk()
        for k in range(120):                                              # reuse period 3 waves: 3 waves x 8 rows, then again
            ids = [(8 * (k % 3) + j) for j in range(8)]
            _wave(st, 0, rows, ids, token=k)
        assert st._mcp_sh["armed"], every
        if every == 1:
            exact = st._mcp_sh["rate"]
        else:
            est = st._mcp_sh["rate"]
    assert exact > 0.9 and abs(est - exact) < 0.15, (exact, est)
    # the estimate WHILE STILL IN SHADOW (a threshold nothing reaches keeps the 1-in-4 sampling on): hits / sampled rows ~ the exact rate.
    # Mutant: hits / all rows reads a quarter of it.
    for every in (1, 4):
        _shadow_cfg(monkeypatch, win=256, min_rows=64, dwell=2)
        monkeypatch.setattr(GpuStreamColdWave, "_MCP_ARM_RATE", 9.0)
        monkeypatch.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", every)
        store, rows = _store(48)
        st = _mk()
        for k in range(120):
            _wave(st, 0, rows, [(8 * (k % 3) + j) for j in range(8)], token=k)
        assert not st._mcp_sh["armed"]
        if every == 1:
            exact_sh = st._mcp_sh["rate"]
        else:
            est_sh = st._mcp_sh["rate"]
    assert exact_sh > 0.9 and abs(est_sh - exact_sh) < 0.15, (exact_sh, est_sh)
    # a cold stream (new layer every wave) stays at 0 under sampling
    _shadow_cfg(monkeypatch, win=256, min_rows=64, dwell=2)
    monkeypatch.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", 4)
    store, rows = _store(8)
    st = _mk()
    for k in range(80):
        _wave(st, k, rows, list(range(8)), token=k)
    assert st._mcp_sh["rate"] == 0.0 and not st._mcp_sh["armed"]


def test_sampling_waves_instead_of_rows_would_read_zero_for_a_period_not_divisible_by_four():
    """Why the sample is by ROW class and not by wave: with reuse period 3 and a wave sample 1-in-4 no sampled wave ever repeats a key."""
    # the sampled waves 0, 4, 8, ... see the keys 0, 1, 2, 0, 1, 2 (4 mod 3 = 1): a reuse distance of 3 SAMPLED waves = 12 real ones, and an LRU
    # that holds the pool's 2 entries per sampled stream reads 0 where the real stream (period 3) hits
    cap = 2
    lru, h = {}, 0
    for k in range(0, 120, 4):
        key = k % 3
        if key in lru:
            h += 1
            lru[key] = lru.pop(key)
        else:
            lru[key] = True
        while len(lru) > cap:
            del lru[next(iter(lru))]
    assert h == 0                                                         # the real stream (period 3, cap 3) hits ~100 %


def test_env_default_is_four(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", None)      # (the fixture pins 1 for the exact-shadow tests)

    assert int(envs.FLLIPER_FORMHP_COLD_MCP_SHADOW_EVERY.get()) == 4
    st = _mk()
    assert st._mcp_shadow_every() == 4


def test_sampled_shadow_capacity_scales_with_the_sample(monkeypatch):
    """1-in-4 rows reach the LRU, so its capacity is the pool's / 4. Cyclic reuse over 30 pairs against a ~14-entry pool: the sampled LRU holds
    ~3 entries while ~8 sampled pairs cycle through it: rate 0. Mutant: unscaled capacity (all sampled pairs fit -> 100 %, arms wrongly)."""
    _shadow_cfg(monkeypatch, win=64, min_rows=32, dwell=2)
    monkeypatch.setattr(GpuStreamColdWave, "_MCP_SHADOW_EVERY", 4)
    store, rows = _store(30)
    st = _mk()

    class Fat(StubConv):
        def __call__(self, w13, w2, gs13, gs2):
            e = int(w13.shape[0])
            return nl.MarlinExpertBlock(torch.zeros((e, 16384)), w2.float(), gs13.reshape(e, 1), gs2.reshape(e, 1), fmt="nvfp4")

    st.convert = Fat()
    st._mcp_budget_memo = (time.monotonic() + 1e6, 1)
    for cyc in range(8):
        for i in range(15):
            _wave(st, 0, rows, [2 * i, 2 * i + 1], token=3000 + cyc * 15 + i)
    sh = st._mcp_sh
    assert sh["rate"] == 0.0 and sh["armed"] is False and sh["fed"] > 0, sh
