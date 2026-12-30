# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223 (v100): flashinfer's finished top-k kernels for the SDSA indexer (kernels.ops.elementwise.topk_flashinfer) -- CUB for the recorded passes, the radix kernel for the
prefill's steps. pinned.

The library runs on a card only. Here a stand-in in torch has its call form, picks another key at a tie than ours, and gives the picks in the order of their scores; what is under test is
everything around it: which file is loaded, what the boot check accepts and what it catches, whose buffer a call gets, and the REAL ``_mqa_pool_attend`` over it."""
import os
import sys
import types
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))

from flliper.kernels.ops.attention import dsa_index_score as D  # noqa: E402
from flliper.kernels.ops.elementwise import sdsa_topk as K  # noqa: E402
from flliper.kernels.ops.elementwise import topk_flashinfer as F  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

TOPK = 48


class Library:
    """flashinfer's two entry points and the size query in torch. ``fault``: one way each of being wrong."""

    def __init__(self, fault=None, need=1):
        self.fault, self.need, self.calls, self.frozen = fault, need, [], None

    def _pick(self, sc, lens, k):
        n = sc.shape[1]
        key = torch.nan_to_num(sc, nan=1e9) if self.fault == "reads behind the row" else sc.masked_fill(torch.arange(n)[None] >= lens[:, None], float("-inf"))
        order = torch.argsort(key.flip(1), dim=1, descending=True, stable=True)[:, : min(k, n)]                 # flipped: a tie goes to the HIGHER position, ours takes the lower
        pos = n - 1 - order
        if self.fault == "the next best key":                                                                   # only in rows that have one more key than k
            deep = lens > k
            pos[deep, 0] = (n - 1 - torch.argsort(key.flip(1), dim=1, descending=True, stable=True)[:, min(k, n - 1)])[deep]
        out = torch.full((sc.shape[0], k), -1, dtype=torch.int32)
        out[:, : pos.shape[1]] = torch.where(key.gather(1, pos) == float("-inf"), torch.tensor(-1), pos).to(torch.int32)
        return out

    def radix_topk_ragged_transform(self, sc, out, off, lens, states, k, det, tie, safe, starts):
        assert (det, tie, safe, starts) == (False, 0, False, None) and off.shape == lens.shape and not off.any() and states.numel() == F.RADIX_STATE_BYTES
        assert out.is_contiguous() and lens.dtype == torch.int32
        self.calls.append(("radix", tuple(sc.shape), int(states.data_ptr())))
        got = self._pick(sc, lens, k)
        if self.fault == "leaves the row states dirty":
            if int(states[0]) != 0:
                got[-1, 0] = got[-1, 1]
            states[0] = 1
        out.copy_(got)

    def cub_topk_page_table_transform(self, sc, out, table, lens, raw, work, k, tie, page_size, batch, rs, ps):
        assert (raw, tie, page_size, rs, ps) == (None, 0, 1, None, None) and work is not None and work.numel() == F.CUB_WORK_BYTES and lens.dtype == batch.dtype == torch.int32
        self.calls.append(("cub", tuple(sc.shape), int(work.data_ptr())))
        if self.fault == "lengths of the first run":
            lens = self.frozen = lens.clone() if self.frozen is None or self.frozen.shape != lens.shape else self.frozen
        got = self._pick(sc, lens, k)
        row = torch.zeros_like(batch) if self.fault == "the first row of the page table" else batch
        out.copy_(torch.where(got < 0, got, table[row.long()].gather(1, got.clamp_min(0).long())))

    def cub_topk_page_table_transform_workspace_size(self, sc, lens, k, tie, raw, starts):
        return self.need


class Recorder:
    """A CUDA graph on the CPU: the recorded body runs again at every replay and writes into the recording's output."""

    def __init__(self, device):
        self.open = True

    def capture(self, fn):
        out = fn()
        return (lambda: out.copy_(fn())), out

    def close(self):
        self.open = False


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(F, "_OFF", [None])
    monkeypatch.setattr(F, "_ARMED", {})
    monkeypatch.setattr(F, "_SAID", [])
    monkeypatch.setattr(F, "_stream_key", lambda d: 0x10)
    monkeypatch.setattr(F, "MIN_KEYS", 100)
    monkeypatch.delenv(F.ENV, raising=False)


def _arm(monkeypatch, lib, width=1500, shapes=((101, 8), (900, 6)), **kw):
    monkeypatch.setattr(F, "_load", lambda p: lib)
    from pathlib import Path

    return F.arm("cpu", torch.empty(F.selftest_floats(width, shapes)), width, TOPK, path=Path("/x/120f/cached_ops/topk/topk.so"), record=Recorder, shapes=shapes, **kw)


# ---- the library -------------------------------------------------------------------------------------------------------------------------
def _cache(tmp_path, *with_topk, others=("86_120f", "120f", "86", "70")):
    for a in others:
        (tmp_path / a / "cached_ops" / "sampling").mkdir(parents=True)
    for a in with_topk:
        (tmp_path / a / "cached_ops" / "topk").mkdir(parents=True)
        (tmp_path / a / "cached_ops" / "topk" / "topk.so").write_bytes(b"")


@pytest.mark.parametrize("sees", ["86_120f", "120f"])
def test_a_rank_that_sees_three_cards_loads_the_library_of_its_own_card_and_builds_nothing(tmp_path, monkeypatch, sees):
    """The operation's volume as it lies there: topk.so under 120f and 86, only `sampling` under 86_120f -- the directory flashinfer names for a process that sees the 5090 and the 3080s."""
    _cache(tmp_path, "120f", "86")
    env = types.ModuleType("flashinfer.jit.env")
    env.FLASHINFER_JIT_DIR = tmp_path / sees / "cached_ops"
    jit = types.ModuleType("flashinfer.jit")
    jit.env = env
    for name, mod in (("flashinfer", types.ModuleType("flashinfer")), ("flashinfer.jit", jit), ("flashinfer.jit.env", env)):
        monkeypatch.setitem(sys.modules, name, mod)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (12, 0))
    assert F.library("cuda:0") == tmp_path / "120f" / "cached_ops" / "topk" / "topk.so"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (8, 6))
    assert F.library("cuda:1") == tmp_path / "86" / "cached_ops" / "topk" / "topk.so"
    # none for this card: an answer for the boot check, never a build
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (9, 0))
    with pytest.raises(RuntimeError, match="^ML5-TOPK-FLASHINFER SELFTEST no built topk library for compute capability 9.0"):
        F.library("cuda:0")


def test_a_library_for_several_cards_serves_when_there_is_no_own_one(tmp_path, monkeypatch):
    _cache(tmp_path, "86_120f")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda d: (12, 0))
    assert F.library("cuda:0", root=tmp_path).parents[2].name == "86_120f"


def test_what_does_not_work_with_the_library_is_the_checks_verdict_and_the_cards_errors_are_not(monkeypatch):
    def broken(exc):
        def load(p):
            raise exc
        return load

    from pathlib import Path

    args = ("cpu", torch.empty(64), 16, 4)
    for exc in (OSError("undefined symbol"), RuntimeError("Check failed: k")):
        monkeypatch.setattr(F, "_load", broken(exc))
        with pytest.raises(RuntimeError, match="^ML5-TOPK-FLASHINFER SELFTEST " + type(exc).__name__):
            F.arm(*args, path=Path("/x/120f/cached_ops/topk/topk.so"))
    monkeypatch.setattr(F, "_load", broken(torch.cuda.OutOfMemoryError("CUDA out of memory")))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        F.arm(*args, path=Path("/x/120f/cached_ops/topk/topk.so"))


# ---- the boot's check ----------------------------------------------------------------------------------------------------------------------
def test_the_check_holds_on_the_same_selection_with_other_picks_at_a_tie(monkeypatch):
    lib = Library()
    txt = _arm(monkeypatch, lib)
    assert txt.startswith("120f/topk.so, 76 cases:") and "1 to 8 requests of 4 rows at once" in txt and "CUB asks for 1 work byte(s)" in txt and txt.endswith("2 MiB booked")
    assert int(txt.split(" row(s) with another pick at a tie")[0].split()[-1]) > 10                              # the stand-in takes the other one of two equal keys
    assert {c[0] for c in lib.calls} == {"radix", "cub"} and F._ARMED[0].streams == {}                           # the check's streams gave their bytes back


@pytest.mark.parametrize("fault, says", [("the next best key", "the picked scores differ"), ("reads behind the row", "behind the row|the picked scores differ|another number"),
                                         ("leaves the row states dirty", "once more: a position picked twice"),
                                         ("lengths of the first run", "replayed with other lengths"), ("the first row of the page table", "slots of another request's row")])
def test_the_check_catches(monkeypatch, fault, says):
    with pytest.raises(RuntimeError, match=f"^ML5-TOPK-FLASHINFER SELFTEST .*({says})"):
        _arm(monkeypatch, Library(fault))


def test_more_work_bytes_than_a_stream_has_are_refused(monkeypatch):
    with pytest.raises(RuntimeError, match="CUB asks for 4096 work bytes, a stream has 256"):
        _arm(monkeypatch, Library(need=4096))


def test_a_comparison_that_sees_nothing_is_no_proof(monkeypatch):
    monkeypatch.setattr(F, "_spoiled", lambda sc, lens, p: p)
    with pytest.raises(RuntimeError, match="proves nothing"):
        _arm(monkeypatch, Library())


def test_the_verdict_on_picks():
    sc = torch.tensor([[5.0, 4.0, 4.0, 1.0, 9.0]])
    lens = torch.tensor([4], dtype=torch.int32)
    ref = torch.tensor([[0, 1]])
    ok = lambda *p: F.verdict(sc, lens, ref, torch.tensor([p]))
    assert ok(1, 0) == (None, 0) and ok(0, 2) == (None, 1)                                                      # another order; the other one of the two fours
    assert "scores differ" in ok(0, 3)[0] and "behind" in ok(0, 4)[0] and "twice" in ok(0, 0)[0] and "number" in ok(0, -1)[0]


# ---- whose buffer ----------------------------------------------------------------------------------------------------------------------------
def test_overlapping_passes_have_their_own_buffers(monkeypatch):
    """Two streams at once: CUB's work bytes are the stream's own. The radix kernel's row states belong to whoever holds the persistent score buffer: the second pass finds it held, allocates its
    steps' scores and keeps the SDSA kernel -- and once it gets the buffer, it waits behind the first one's last use."""
    from flliper.srt.models import mistral_large_5 as M

    lib = Library()
    _arm(monkeypatch, lib)
    now = {"s": 0xA}
    monkeypatch.setattr(F, "_stream_key", lambda d: now["s"])
    got = {}
    for s in (0xA, 0xB, 0xA, 0xC):
        now["s"] = s
        lib.calls.clear()
        F.decode_topk("cpu", 1500, TOPK)(torch.rand(4, 1500), torch.full((4,), 1500, dtype=torch.int32), torch.zeros(2, 1500, dtype=torch.int32), torch.zeros(4, dtype=torch.int32))
        got.setdefault(s, set()).add(lib.calls[-1][2])
    assert all(len(v) == 1 for v in got.values()) and len(set.union(*got.values())) == 3                         # the same bytes for a stream, other ones for another
    span = sorted(set.union(*got.values()))
    assert all(b - a >= F.CUB_WORK_BYTES for a, b in zip(span, span[1:]))
    # the score buffer and the row states
    waits, ev = [], []

    class Ev:
        def record(self, st):
            ev.append(st.cuda_stream)

    monkeypatch.setattr(torch.cuda, "Event", Ev)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda d=None: SimpleNamespace(cuda_stream=now["s"], wait_event=lambda e: waits.append(now["s"])))
    monkeypatch.setattr(M, "_INDEX_SCORE_BUF", {0: {"buf": torch.empty(8 * 1500), "owner": None, "ev": None, "busy": False, "handoffs": 0}})
    dev = torch.device("cuda", 0)
    now["s"] = 0xA
    held = M.index_score_buffer_acquire(dev)
    now["s"] = 0xB
    assert held is not None and M.index_score_buffer_acquire(dev) is None                                       # overlapping: range B gets neither the buffer nor, with it, the row states
    now["s"] = 0xA
    M.index_score_buffer_release(dev)
    now["s"] = 0xB
    assert M.index_score_buffer_acquire(dev) is held and waits == [0xB] and ev == [0xA]
    import inspect

    src = inspect.getsource(M)
    assert src.count("_tfi.prefill_topk(") == 1 and "_tfi.prefill_topk(buf.device" in inspect.getsource(M.index_request_picks)      # nobody else can reach the row states


def test_the_ninth_stream_keeps_our_kernel_and_says_so_once(monkeypatch, caplog):
    _arm(monkeypatch, Library())
    for s in range(12):
        monkeypatch.setattr(F, "_stream_key", lambda d, s=s: 0x100 + s)
        assert (F.decode_topk("cpu", 1500, TOPK) is None) == (s >= F.CUB_STREAMS)
    assert sum("gets none" in r.getMessage() for r in caplog.records) == 1


def test_where_they_answer(monkeypatch):
    assert F.prefill_topk("cpu", 1000, TOPK) is None and F.decode_topk("cpu", 1000, TOPK) is None               # nothing armed: the SDSA kernel
    _arm(monkeypatch, Library())
    for ask in (F.prefill_topk, F.decode_topk):
        assert ask("cpu", 100, TOPK) is None and ask("cpu", 101, TOPK) is not None and ask("cpu", (1 << 21) + 1, TOPK) is None
    F.off("a pick differs")
    assert F.prefill_topk("cpu", 1000, TOPK) is None and F.decode_topk("cpu", 1000, TOPK) is None and F.off_why() == "a pick differs"


# ---- the booking ---------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("env, split", [({}, (256, 2)), ({F.ENV: "0"}, (256, 0)), ({"FLLIPER_ML5_INDEX_SCORE_MIB": "0"}, (0, 2)), ({"FLLIPER_ML5_INDEX_KERNEL": "0"}, (0, 0)),
                                        ({"FLLIPER_ML5_SDSA_TOPK": "0"}, (0, 0))])
def test_the_buffers_are_part_of_the_booked_item(monkeypatch, env, split):
    from flliper.srt import formhp_construct as fc

    for name in ("FLLIPER_ML5_INDEX_SCORE_MIB", "FLLIPER_ML5_INDEX_KERNEL", "FLLIPER_ML5_SDSA_TOPK", F.ENV):
        monkeypatch.delenv(name, raising=False)
    for name, val in env.items():
        monkeypatch.setenv(name, val)
    assert D.index_score_buffer_split()[:2] == split and fc.ml5_index_score_item()[:2] == (D.INDEX_SCORE_ITEM, sum(split))
    a = F._Armed(None, "cpu")
    assert a.states.numel() + a.zeros.numel() * 4 + a.cub.numel() <= 2 << 20 and not a.states.any()             # what is made is what is booked; the row states start at zero


# ---- the prefill's steps and the recorded pass, through the model's own code -----------------------------------------------------------------
def _tile(qc, qw, keys, page, n_ctx, pos, prow=None, pb=0, out=None):
    sc = D.scores_tile_reference(qc, qw, keys, page, n_ctx, pos).float()
    v = out[: sc.numel()].view(sc.shape)
    v.copy_(sc)
    return v


@pytest.mark.parametrize("ctx, used", [(100, False), (101, True), (700, True)])
def test_a_prefill_step_takes_the_radix_kernel_above_the_threshold(monkeypatch, ctx, used):
    from flliper.srt.models import mistral_large_5 as M
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import quant_index_rows

    lib = Library()
    _arm(monkeypatch, lib)
    lib.calls.clear()
    monkeypatch.setattr(D, "dsa_index_scores_tile", _tile)
    g = torch.Generator().manual_seed(3)
    rows = 60
    q, w = (torch.randn(rows, 4, 128, generator=g) * 2).to(torch.bfloat16), torch.rand(rows, 4, generator=g) + 0.1
    tile = D.q_fp8_rows(q, w)
    keys = quant_index_rows(torch.randn(800, 128, generator=g).to(torch.bfloat16))
    page = torch.randperm(800, generator=g)[:ctx].to(torch.int32)
    pos = torch.arange(ctx - rows, ctx)
    sel = torch.full((rows, TOPK), -1, dtype=torch.int32)
    M.index_request_picks(sel, torch.empty(17 * ctx), 0, rows, ctx, 4096, pos, tile, q, w, keys, page, {}, TOPK)
    assert ({c[0] for c in lib.calls} == {"radix"}) is used and (not used or len(lib.calls) == 4)                # 17 rows a step
    sc = D.scores_tile_reference(tile[0], tile[1], keys, page, ctx, pos.to(torch.int32)).float()
    why, _ = F.verdict(sc, (pos + 1).to(torch.int32), K.sdsa_topk_ref(sc, pos.to(torch.int32), None, TOPK), sel)
    assert why is None, why


class _OnCard(torch.Tensor):
    """Rows that say they are on a card: the pass takes its kernel path (test_formhp_ml5_onekernel_1219's way)."""

    is_cuda = True


def _scores(q, w, keys, page, n_ctx, pos=None, causal_only=False, prow=None, pb=0, out=None, rows_tile=None):
    """dsa_index_scores in torch: the persistent launch leaves what lies behind a row unwritten -- here scores no key can have. Head weights made positive: with a negative one a key can score
    exactly 0 through every head, and where the k-th score is 0 each kernel may take other ones of those keys -- the selection's freedom, but then the outputs say nothing about the wiring."""
    assert causal_only and prow is not None
    slot = page[int(prow[pb]), :n_ctx].long()
    s = (torch.einsum("thd,nd->thn", q.float(), keys[slot].float()).clamp_min(0) * (w.float().abs() + 0.01)[:, :, None]).sum(1).as_subclass(torch.Tensor)
    for t, n in enumerate((pos.as_subclass(torch.Tensor) + 1).tolist()):
        if n > 24:
            best = s[t, :n].topk(25).values
            assert best[23] > best[24], "a tie at the last pick"
    return s.masked_fill(torch.arange(n_ctx)[None] > pos.as_subclass(torch.Tensor)[:, None], 1e6)


@pytest.fixture(scope="module")
def eight():
    """Eight conversations of different lengths in one pool, each with its own row of the runtime's page table (rows in another order than the requests)."""
    import nc_ref as R

    from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import SparseMqaTokenToKVPool
    from flliper.srt.models import mistral_large_5 as M

    p = R.small_params()
    p["head_dim"] = 64
    p["dsa"] = dict(p["dsa"], head_dim=16)
    cfg = mistral_large_5_config_from_params(p)
    torch.manual_seed(11)
    mx = M.SparseMQAMixer(cfg, torch.bfloat16)
    for name, prm in mx.named_parameters():
        prm.data.fill_(1.0) if name.endswith("norm_weight") else prm.data.normal_(0.0, 0.1 if name.endswith("norm_bias") else float(prm.shape[-1]) ** -0.5)
    mx.layer_id, mx.kernel, mx.query_chunk = cfg.full_attention_layer_ids[0], "torch", 4
    lengths = [160, 9, 121, 40, 200, 77, 5, 143]
    pool = SparseMqaTokenToKVPool(dtype=torch.bfloat16, head_num=1, head_dim=cfg.head_dim, sparse_mqa_index_head_dim=cfg.index_head_dim, sparse_mqa_index_fp8=False, size=1200, page_size=1,
                                  full_attention_layer_ids=cfg.full_attention_layer_ids, device="cpu", mamba_pool=None)
    width, order = 256, torch.tensor([6, 2, 9, 0, 5, 8, 1, 3])
    slots = torch.randperm(1100)[: sum(lengths)] + 7
    table = torch.randint(0, 1200, (10, width), dtype=torch.int32)
    cells, a = [], 0
    for b, n in enumerate(lengths):
        cells.append(slots[a: a + n])
        table[order[b], :n] = cells[-1].to(torch.int32)
        a += n
    k_pool, v_pool, ik = pool.get_key_buffer(mx.layer_id), pool.get_value_buffer(mx.layer_id), pool.get_index_k_buffer(mx.layer_id)
    for t in (k_pool, v_pool, ik):
        t.normal_(0.0, 0.5)
    return M, cfg, mx, pool, table, order, cells, lengths, width


@pytest.mark.parametrize("bs", range(1, 9))
@pytest.mark.parametrize("w", [4, 1])
def test_a_recorded_pass_of_one_to_eight_seats_with_different_lengths(eight, monkeypatch, bs, w):
    """The REAL pool attention, w rows a request (4: a verify pass, 1: a draft step), every request with its own length and page-table row: over CUB the outputs the SDSA kernel gives."""
    M, cfg, mx, pool, table, order, cells, lengths, width = eight
    monkeypatch.setattr(D, "dsa_index_scores", _scores)
    monkeypatch.setattr(mx.indexer, "topk", 24)
    x = torch.randn(bs * w, cfg.hidden_size, generator=torch.Generator().manual_seed(bs)).to(torch.bfloat16).as_subclass(_OnCard)
    loc = torch.cat([c[-w:] for c in cells[:bs]])
    pos = torch.cat([torch.arange(n - w, n) for n in lengths[:bs]])
    prows = M.PageRows(table, order[:bs])
    run = lambda: M._mqa_pool_attend(mx, x, pool, loc, prows, [b * w for b in range(bs + 1)], pos, [width] * bs, save=False).as_subclass(torch.Tensor)  # noqa: E731
    want = run()
    lib = Library()
    _arm(monkeypatch, lib)
    lib.calls.clear()
    got = run()
    from flliper.srt.layers.formhp_tolerance import tol_pair

    ok, why, _ = tol_pair(want, got)
    assert ok, why
    assert [c[:2] for c in lib.calls] == [("cub", (w, width))] * bs                                             # one launch a request, all of them over the table's width
    # and the comparison sees a wrong length or a wrong row of the table
    if bs > 1:
        for name, wrong in (("lens", lambda self, b: torch.full((bs * w,), 5, dtype=torch.int32)), ("row", lambda self, b: self.rows[:1].to(torch.int32).expand(bs * w).contiguous())):
            with monkeypatch.context() as mp:
                if name == "row":
                    mp.setattr(M.PageRows, "batch32", wrong)
                else:
                    real = F.decode_topk
                    mp.setattr(F, "decode_topk", lambda d, n, k: (lambda sc, le, ta, ba: real(d, n, k)(sc, torch.full_like(le, 5), ta, ba)))
                assert not tol_pair(want, run())[0], name


def test_the_rows_of_the_page_table_a_pass_reads():
    from flliper.srt.models import mistral_large_5 as M

    pr = M.PageRows(torch.zeros(12, 16, dtype=torch.int32), torch.tensor([11, 3, 7]))
    got = pr.batch32([0, 4, 8, 12])
    assert got.dtype == torch.int32 and got.tolist() == [11] * 4 + [3] * 4 + [7] * 4
    assert pr.batch32([0, 1, 5, 6]).tolist() == [11, 3, 3, 3, 3, 7]
    assert pr.batch32([0, 4, 8, 12]) is not got and pr.__slots__ == ("table", "rows", "shape", "dtype")           # made anew in every pass: nothing a recording could keep


def test_the_decode_kernel_is_on_and_the_boot_checks_come_before_the_first_recording(monkeypatch):
    import inspect

    from flliper.srt.models import mistral_large_5 as M

    monkeypatch.delenv(D.ROWS_ENV, raising=False)
    monkeypatch.setattr(D, "_ROWS_OFF", [None])
    monkeypatch.setattr(D, "_PERSIST_OFF", [None])
    assert D.ROWS_DEFAULT == "1" and D.rows_kernel_on()
    src = "".join(inspect.getsource(M).split())
    assert src.index("sc_mib,wk_mib,sc_why=_dsi.index_score_buffer_split()") < src.index("_boot_check(_tfi.NAME,lambda:_tfi.arm(self.home,tbuf,wide,topk)")
    assert "off=_tfi.off)" in src and "index_score_buffer_make(self.home,sc_mib)" in src
