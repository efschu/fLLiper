"""fnFL2x2 (22.09.): the expert repack runs OUTSIDE the tag pool, only
the survivors are born in it.

Measured on x2 after loading, base pool `weights` per P stage: 15,15 / 8,85 /
7,04 GiB active next to 5,46 / 4,76 / 4,21 GiB INACTIVE (dead segments of the
repack), draft pool 1,35 GiB inactive. Stage 2 was missing 181 MiB for the first
KV token. `release_active_tag_pools` freed nothing in 48 of 48 calls:
a living MemPool has use_count >= 1.

The probe on the metal (pool_nest_probe.py, 3080, torch 2.11): out, 600 MiB
transient, back in, 100 MiB survivor, out, transient free ->
empty_cache leaves 400 MiB reserved, the pool holds exactly its 450 MiB.
Hermetic here: the order of the begin/end calls.
"""

import types

import pytest
import torch

from flliper.srt.managers import pdflip_memory_saver as MS


class _FakePool:
    def __init__(self, ident=(0, 7)):
        self.id = ident


@pytest.fixture
def stepped(monkeypatch):
    calls = []
    monkeypatch.setattr(MS, "_ACTIVE_TAG_POOL", _FakePool(), raising=False)
    monkeypatch.setattr(MS, "_STEPPED_OUT_POOLS", [], raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    mod = types.ModuleType("torch.cuda.memory")
    mod._cuda_endAllocateToPool = lambda dev, pid: calls.append("end")
    mod._cuda_beginAllocateCurrentThreadToPool = lambda dev, pid: calls.append(
        "begin"
    )
    monkeypatch.setitem(__import__("sys").modules, "torch.cuda.memory", mod)
    # Without card: no temporary pool (MemPool() fails) -- the
    # begin/end order of the tag pool is independent of it.
    monkeypatch.setattr(MS, "_transient_pool", _no_pool)
    return calls


from contextlib import contextmanager  # noqa: E402


@contextmanager
def _no_pool(reason):
    yield None


def test_back_into_without_exit_is_a_no_op(stepped):
    with MS.back_into_tag_pool() as inside:
        assert inside is False
    assert stepped == []


def test_survivor_is_born_in_pool(stepped):
    with MS.outside_tag_pool(reason="x"):
        assert stepped == ["end"]
        with MS.back_into_tag_pool() as inside:
            assert inside is True
            assert stepped == ["end", "begin"]
        assert stepped == ["end", "begin", "end"]
    assert stepped == ["end", "begin", "end", "begin"]
    assert MS._STEPPED_OUT_POOLS == []


def test_nested_outside_does_not_touch_allocator(stepped):
    """A second end for a pool already abandoned would remove a foreign
    capture entry -- the ct-stream wrapper and the schema wrapper
    are nested exactly like this."""
    with MS.outside_tag_pool(reason="ct-stream"):
        with MS.outside_tag_pool(reason="ct-moe-repack") as out:
            assert out is True
        assert stepped == ["end"]
        with MS.back_into_tag_pool():
            pass
    assert stepped == ["end", "begin", "end", "begin"]


def test_exception_in_survivor_restores_state(stepped):
    with pytest.raises(RuntimeError):
        with MS.outside_tag_pool():
            with MS.back_into_tag_pool():
                raise RuntimeError("alloc blew up")
    assert stepped == ["end", "begin", "end", "begin"]
    assert MS._STEPPED_OUT_POOLS == []


class _TmpPool:
    made = []

    def __init__(self):
        self.id = (0, 90 + len(_TmpPool.made))
        _TmpPool.made.append(self)


@pytest.fixture
def tmp_pools(monkeypatch):
    """The temporary pool: created, entered, and depending on the alive state
    deleted or kept."""
    _TmpPool.made.clear()
    entered = []

    @contextmanager
    def use_mem_pool(pool):
        entered.append(pool.id)
        yield

    monkeypatch.setattr(torch.cuda, "MemPool", _TmpPool, raising=False)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", use_mem_pool, raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(MS, "_LOAD_TRANSIENT_POOL", None, raising=False)
    monkeypatch.setattr(MS, "_KEPT_TRANSIENT_POOLS", [], raising=False)
    return entered


def test_one_load_pool_for_all_blocks(tmp_pools, monkeypatch):
    """Metal probe 22.09.: one pool per block asserts when deleting in the
    saver area (captures_underway.empty()). So ONE pool for loading."""
    monkeypatch.setattr(MS, "_LOAD_TRANSIENT_POOL", None, raising=False)
    for _ in range(3):
        with MS._transient_pool("x") as tmp:
            assert tmp is _TmpPool.made[0]
    assert len(_TmpPool.made) == 1
    assert tmp_pools == [(0, 90)] * 3


def test_release_refused_while_redirect_is_open(tmp_pools, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(MS, "_LOAD_TRANSIENT_POOL", _TmpPool(), raising=False)
    monkeypatch.setattr(MS, "_ACTIVE_TAG_POOL", _FakePool(), raising=False)
    monkeypatch.setattr(MS, "_tms_cdll_in_region", lambda: None)
    assert MS.release_load_transient_pool("x") == 0.0
    assert MS._LOAD_TRANSIENT_POOL is not None          # not touched
    monkeypatch.setattr(MS, "_ACTIVE_TAG_POOL", None, raising=False)
    monkeypatch.setattr(MS, "_tms_cdll_in_region", lambda: object())
    assert MS.release_load_transient_pool("x") == 0.0   # Saver area open
    assert MS._LOAD_TRANSIENT_POOL is not None


def test_release_keeps_pool_with_live_block(tmp_pools, monkeypatch):
    """Deleting with an alive block = v56 (invalid argument)."""
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    pool = _TmpPool()
    monkeypatch.setattr(MS, "_LOAD_TRANSIENT_POOL", pool, raising=False)
    monkeypatch.setattr(MS, "_ACTIVE_TAG_POOL", None, raising=False)
    monkeypatch.setattr(MS, "_STEPPED_OUT_POOLS", [], raising=False)
    monkeypatch.setattr(MS, "_tms_cdll_in_region", lambda: None)
    monkeypatch.setattr(MS, "_pool_has_live_blocks", lambda p, reason: True)
    assert MS.release_load_transient_pool("x") == 0.0
    assert MS._KEPT_TRANSIENT_POOLS == [pool]
    assert MS._LOAD_TRANSIENT_POOL is None


def test_model_runner_frees_load_pool_after_region():
    import inspect

    from flliper.srt.model_executor import model_runner as mr

    src = inspect.getsource(mr.ModelRunner.load_model)
    i = src.index('release_load_transient_pool(reason="after-load")')
    row_idx = src[: i].split("\n")[-1]
    # at method level (8 spaces), i.e. AFTER the with weights_region block
    assert row_idx == " " * 8, repr(row_idx)


def test_outside_leaves_tag_pool_before_entering_temporary(
    tmp_pools, monkeypatch
):
    """No duplicate entry of the same pool: end(tag) BEFORE use_mem_pool(tmp),
    begin(tag) AFTER its exit."""
    calls = []
    monkeypatch.setattr(MS, "_ACTIVE_TAG_POOL", _FakePool(), raising=False)
    monkeypatch.setattr(MS, "_STEPPED_OUT_POOLS", [], raising=False)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(MS, "_pool_has_live_blocks", lambda pool, reason: False)
    mod = types.ModuleType("torch.cuda.memory")
    mod._cuda_endAllocateToPool = lambda dev, pid: calls.append(("end", pid))
    mod._cuda_beginAllocateCurrentThreadToPool = lambda dev, pid: calls.append(
        ("begin", pid)
    )
    monkeypatch.setitem(__import__("sys").modules, "torch.cuda.memory", mod)
    with MS.outside_tag_pool(reason="x"):
        calls.append(("drin", tmp_pools[-1]))
        with MS.back_into_tag_pool():
            calls.append("ueberlebender")
    assert calls == [
        ("end", (0, 7)),
        ("drin", (0, 90)),
        ("begin", (0, 7)),
        "ueberlebender",
        ("end", (0, 7)),
        ("begin", (0, 7)),
    ]


def test_schema_wrapper_exits_and_repack_enters_for_survivors():
    import inspect

    from flliper.srt.layers.quantization.compressed_tensors.schemes import (
        compressed_tensors_wNa16_moe as moe,
    )

    cls = moe.CompressedTensorsWNA16MoE
    outer = inspect.getsource(cls.process_weights_after_loading)
    assert 'outside_tag_pool(reason="ct-moe-repack")' in outer
    assert "self._repack_to_marlin(layer)" in outer
    body = inspect.getsource(cls._repack_to_marlin)
    # Workspace and resize_ (if it grows, the new memory is a survivor)
    assert body.count("with back_into_tag_pool():") >= 3
    assert "marlin_make_workspace" in body.split("with back_into_tag_pool():")[-1]


def test_presplit_buffer_is_born_in_pool():
    import inspect

    from flliper.srt.layers.moe import expert_offload as eo

    src = inspect.getsource(eo.presplit_expert_offload_after_repack)
    i = src.index("with back_into_tag_pool():")
    assert "buf = torch.empty(" in src[i : i + 200]


def test_ct_stream_presplit_runs_outside():
    import inspect

    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    src = inspect.getsource(FusedMoE._ct_stream_presplit_now)
    i = src.index('reason="ct-stream-presplit"')
    assert "process_weights_after_loading(self)" in src[i : i + 300]


def _block_nach(src, header):
    """The indented rows of the with block that begins with `kopf`."""
    row_list = src.split("\n")
    k = next(n for n, z in enumerate(row_list) if header in z)
    depth = len(row_list[k]) - len(row_list[k].lstrip())
    block = []
    for z in row_list[k + 1 :]:
        if z.strip() and len(z) - len(z.lstrip()) <= depth:
            break
        block.append(z)
    return "\n".join(block)


def test_ct_stream_presplit_runs_in_layer_chunk():
    """fnFL2x5: the ct-stream presplit ran in the BASIS tag, the exchange names
    each piece from layer N after its chunk -> P's wake collected the
    expert prefix of layer 29 under weights_9 into pages that were only mapped
    with the basis tag (last) -> segfault in memcpy_async. The
    loader's final pass (loader.py) does it correctly; same frame here."""
    import inspect

    from flliper.srt.layers.moe.fused_moe_triton.layer import FusedMoE

    src = inspect.getsource(FusedMoE._ct_stream_presplit_now)
    code = "\n".join(z for z in src.split("\n") if not z.lstrip().startswith("#"))
    w = code.index("with weight_chunk_scope(self.layer_id)")
    o = code.index("outside_tag_pool(", w)
    p = code.index("self.quant_method.process_weights_after_loading(self)", o)
    # all three in the same with-head or nested within it: no colon-
    # End of a block between scope head and repack at the same depth
    head_depth = len(code[: w].split("\n")[-1])
    between = code[w:p].split("\n")[1:]
    assert all(
        len(z) - len(z.lstrip()) >= head_depth for z in between if z.strip()
    ), "the repack is not in chunk scope"
