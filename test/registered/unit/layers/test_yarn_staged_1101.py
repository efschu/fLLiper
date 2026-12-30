"""formhp-yarnstages-1101: one cos/sin cache with a YaRN block per stage. Block 1 = the unscaled mRoPE bit for bit; block f = the YaRN
mRoPE at factor f bit for bit; partial row builds (growth / lazy fill) agree with the full cache; a request of stage f that adds its
block offset to its positions gets exactly the q / k of a standalone YaRN-f module. CPU only (small original length)."""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import torch  # noqa: E402

from flliper.srt.layers.rotary_embedding.mrope import MRotaryEmbedding, YaRNScalingMRotaryEmbedding  # noqa: E402
from flliper.srt.layers.rotary_embedding import yarn_staged as ys  # noqa: E402
from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler  # noqa: E402

ORIG, HEAD, ROT, BASE = 64, 256, 64, 10000000
SEC = [11, 11, 10]


def _args():
    set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))


def _staged(factor=4.0):
    return ys.StagedYaRNMRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, factor, torch.float32, mrope_section=SEC, mrope_interleaved=True)


def test_offsets_and_stage_for_length():
    assert ys.stage_offsets(262144, 4) == [0, 0, 262144, 786432, 1572864]
    assert [ys.stage_for_length(n, 262144, 4) for n in (1, 262144, 262145, 524288, 524289, 1048576, 2000000)] == [1, 1, 2, 2, 3, 4, 4]
    assert ys.offsets_for([1, 2, 3, 4, None], 262144, 4) == [0, 262144, 786432, 1572864, 0]


def test_blocks_equal_the_standalone_modules():
    _args()
    st = _staged()
    cache = st.cos_sin_cache
    # fix (3): the TOP block carries the spec lookahead on top of its width (a verify step writes past the block end;
    # the cache must cover it), so the row count is the sum of the block widths PLUS the lookahead -- one figure, fixed
    # at construction (ys.spec_lookahead), the same one the crossings check against.
    assert cache.shape[0] == ORIG * (1 + 2 + 3 + 4) + ys.spec_lookahead()
    plain = MRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, torch.float32, mrope_section=SEC, mrope_interleaved=True)
    assert torch.equal(cache[:ORIG], plain.cos_sin_cache[:ORIG])               # stage 1 = unscaled, bit for bit
    for f in (2, 3, 4):
        y = YaRNScalingMRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, float(f), torch.float32, mrope_section=SEC, mrope_interleaved=True)
        off = st.offset_for_stage(f)
        assert torch.equal(cache[off:off + ORIG * f], y.cos_sin_cache[:ORIG * f]), f


def test_partial_row_builds_match_the_full_cache():
    _args()
    st = _staged()
    full = st.cos_sin_cache
    for a, b in ((0, 10), (ORIG - 3, ORIG + 5), (ORIG * 3 - 1, ORIG * 6 + 2), (0, full.shape[0])):
        assert torch.equal(st._build_cos_sin_rows(a, b), full[a:b]), (a, b)


def test_a_stage_f_request_rotates_like_the_yarn_f_module():
    _args()
    st = _staged()
    g = torch.Generator().manual_seed(1)
    T = 7
    for f in (1, 2, 3):
        ref = (MRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, torch.float32, mrope_section=SEC, mrope_interleaved=True) if f == 1 else
               YaRNScalingMRotaryEmbedding(HEAD, ROT, ORIG, BASE, True, float(f), torch.float32, mrope_section=SEC, mrope_interleaved=True))
        pos = torch.randint(0, ORIG * f, (3, T), generator=g)
        q = torch.randn(T, 2 * HEAD, generator=g)
        k = torch.randn(T, 1 * HEAD, generator=g)
        q1, k1 = st.forward_native(pos + st.offset_for_stage(f), q.clone(), k.clone())
        q2, k2 = ref.forward_native(pos, q.clone(), k.clone())
        assert torch.equal(q1, q2) and torch.equal(k1, k2), f


def _fb_mrope(stages, mode, active):
    """_compute_mrope_positions on a minimal batch: two text requests (prefix 5 / 3, extend 2 / 4 rows; decode seq_lens 9 / 6)."""
    import types
    from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode

    _args()
    ys._ACTIVE["original"], ys._ACTIVE["stages"] = (ORIG, 4) if active else (None, None)
    fb = object.__new__(ForwardBatch)
    fb.forward_mode = ForwardMode.DECODE if mode == "decode" else ForwardMode.EXTEND
    fb.seq_lens_cpu = torch.tensor([9, 6])
    batch = types.SimpleNamespace(multimodal_inputs=[None, None], extend_lens=[2, 4], prefix_lens=[5, 3], rope_stages=stages)
    fb._compute_mrope_positions(types.SimpleNamespace(device="cpu"), batch)
    return fb.mrope_positions


def test_mrope_positions_get_the_stage_offset_only_when_staged():
    for mode in ("extend", "decode"):
        base = _fb_mrope(None, mode, active=False)
        assert torch.equal(_fb_mrope([1, 1], mode, active=True), base)          # stage 1: unchanged
        assert torch.equal(_fb_mrope([3, 3], mode, active=False), base)         # no staged rotary: unchanged
        got = _fb_mrope([1, 3], mode, active=True)
        n0 = 2 if mode == "extend" else 1
        assert torch.equal(got[:, :n0], base[:, :n0])                            # request 0 (stage 1) untouched
        assert torch.equal(got[:, n0:], base[:, n0:] + ys.stage_offsets(ORIG, 4)[3])   # request 1: + OFF[3] on all three axes
    ys._ACTIVE["original"], ys._ACTIVE["stages"] = None, None


# ---- 1101 follow-up: per-block lazy fill (finding 4) -------------------------------------------------


def _wrap_lazy(st, filled):
    """Attach a lazy state to the eager-built cache exactly as lazy_cos_sin_cache.reserve() does on CPU, then blank the
    rows past `filled` so the NEXT fills are observable: a row that stays zero was never committed."""
    from flliper.srt.layers.rotary_embedding.lazy_cos_sin_cache import LazyCosSinState

    ref = st.cos_sin_cache.clone()
    cache = st.cos_sin_cache
    cache[filled:] = 0.0
    st._lazy_cos_sin = LazyCosSinState(int(cache.shape[0]), filled, cache.data_ptr(), cache)
    return ref


def test_entering_a_stage_commits_only_its_own_block_window():
    _args()
    import types
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lazy

    st = _staged()
    offs = ys.stage_offsets(ORIG, 4)
    cap = int(st.cos_sin_cache.shape[0])
    monkey_chunk = types.SimpleNamespace(old=os.environ.get("FLLIPER_ROPE_LAZY_CHUNK_ROWS"))
    os.environ["FLLIPER_ROPE_LAZY_CHUNK_ROWS"] = "4"  # small steps, so every ensure writes exactly one visible window set
    try:
        ref = _wrap_lazy(st, filled=min(cap, lazy.lazy_chunk_rows()))
        # stage-2 bound: OFF[2] + a length inside block 2. Expected commit: finish block 1, open block 2 up to the bound.
        st._ensure_cos_sin_cache_length(offs[2] + ORIG + 7)
        b = min(cap, max(offs[2] + ORIG + 8, 4 + 4))
        cache = st.cos_sin_cache
        assert torch.equal(cache[:b], ref[:b]) and float(cache[b:].abs().sum()) == 0.0   # nothing past the bound committed
        # crossing into stage 4 straight from here: the window opens at the old fill level and ends at the HOST bound;
        # _build_cos_sin_rows splits the window per block, already-written rows are never re-written.
        prev = cache.clone()
        st._ensure_cos_sin_cache_length(offs[4] + ORIG * 3)
        b2 = min(cap, offs[4] + ORIG * 3 + 1)
        assert torch.equal(cache[:b2], ref[:b2]) and float(cache[b2:].abs().sum()) == 0.0
        # rows already filled in the first step did not move (stable address, windows only widen):
        assert torch.equal(cache[:b], prev[:b])
        assert st._lazy_cos_sin.filled == b2 <= cap
    finally:
        if monkey_chunk.old is None:
            os.environ.pop("FLLIPER_ROPE_LAZY_CHUNK_ROWS", None)
        else:
            os.environ["FLLIPER_ROPE_LAZY_CHUNK_ROWS"] = monkey_chunk.old


def test_full_lazy_fill_is_bit_identical_to_the_eager_cache():
    _args()
    import types
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lazy

    st = _staged()
    cap = int(st.cos_sin_cache.shape[0])
    old = os.environ.get("FLLIPER_ROPE_LAZY_CHUNK_ROWS")
    os.environ["FLLIPER_ROPE_LAZY_CHUNK_ROWS"] = "5"
    try:
        ref = _wrap_lazy(st, filled=min(cap, lazy.lazy_chunk_rows()))
        for needed in (ORIG - 2, ORIG * 3, offs4 := ys.stage_offsets(ORIG, 4)[3] + ORIG, cap - 1):
            st._ensure_cos_sin_cache_length(needed)
        assert torch.equal(st.cos_sin_cache, ref)               # arange continuation across windows: every row matches eager
        assert st._lazy_cos_sin.filled == cap
    finally:
        if old is None:
            os.environ.pop("FLLIPER_ROPE_LAZY_CHUNK_ROWS", None)
        else:
            os.environ["FLLIPER_ROPE_LAZY_CHUNK_ROWS"] = old


def test_lookahead_is_logged_once_and_the_fallback_warns(caplog):
    _args()
    import logging

    old_env = os.environ.get("FLLIPER_FORMHP_YARN_LOOKAHEAD")
    try:
        with caplog.at_level(logging.INFO, logger="flliper.srt.layers.rotary_embedding.yarn_staged"):
            ys._LA_CACHE["v"] = None
            assert ys.spec_lookahead() >= 0                 # the deterministic figure: server args, env override or margin
            assert len([r for r in caplog.records if "lookahead fixed" in r.getMessage()]) == 1
            ys.spec_lookahead()                             # cached: the figure is fixed for the whole process
            assert len([r for r in caplog.records if "lookahead fixed" in r.getMessage()]) == 1
            # fallback 8: env override cleared AND server args unreadable -> the weak margin must be heard, not silent
            os.environ["FLLIPER_FORMHP_YARN_LOOKAHEAD"] = ""   # blank counts as unset (strip()), forcing the args branch
            ys._LA_CACHE["v"] = None
            import flliper.srt.runtime_context as rc
            old = rc.get_server_args
            rc.get_server_args = lambda: (_ for _ in ()).throw(RuntimeError("no args"))
            try:
                assert ys.spec_lookahead() == 8
                assert any("bare margin 8" in r.getMessage() for r in caplog.records)
            finally:
                rc.get_server_args = old
    finally:
        if old_env is None:
            os.environ.pop("FLLIPER_FORMHP_YARN_LOOKAHEAD", None)
        else:
            os.environ["FLLIPER_FORMHP_YARN_LOOKAHEAD"] = old_env
