# SPDX-License-Identifier: Apache-2.0
"""formhp-sideeager-1102 (strand 5): ROOT CAUSE of the host/device length gap beside a PDCONC side read.

The side read's chunk forward runs on thread B as an EAGER extend (formhp_pfgraph) and goes
through ``EagerRunner.load_batch``, which copies the live ForwardBatch into the eager registry's static input buffers and hands the forward VIEWS
of them (``seq_lens``, ``seq_lens_cpu``, ``req_pool_indices``, ``input_ids``, ``positions``, ``out_cache_loc``). That registry is built with
``share_pool=True`` under lane None, so it is the CANONICAL entry of the process-wide input pool, and the decode cuda-graph runner's bs-axis slots
(and every main-thread eager forward) land on the same memory (input_buffers.share_input_buffer: key = lane, name, numel, dtype, device; its
documented invariant: "the forwards that use them are sequential / mutually exclusive"). The side read breaks that invariant: while thread B's
chunk runs its layers, the scheduler thread's decode round fills the same buffers -- the chunk's ``seq_lens_cpu[0]`` becomes a decode seat's
length (230v: 427355 = 427326 + 29; 230z5: 110587 for a FIRST chunk of 1280 rows -> QSA-PREFIX-GRAIN prefix=109307), and
the decode round's static inputs receive the chunk's values (FI-PLAN-INDPTR, 230z). The pool is already keyed by lane for exactly this
case; the side lane did not use its own registry. Fix: ``EagerRunner.load_batch`` takes the registry of the CURRENT lane (the runner's own lane:
the registry as before; another lane, e.g. thread B under ``lane_scope(SIDE_LANE_ID)``: a registry of its own, built under that lane).

CPU only, real registry builders and the real ``EagerRunner.load_batch``; the decode graph runner is its real ``build_decode_registry``."""

from __future__ import annotations

import dataclasses
import threading
import types
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

ROOT = Path(__file__).resolve().parents[4] / "python" / "flliper" / "srt"
CPU = torch.device("cpu")


@dataclasses.dataclass
class FB:
    """The ForwardBatch fields the eager registry copies (a dataclass, as extract_buffer replaces it)."""

    batch_size: int
    input_ids: Optional[torch.Tensor] = None
    positions: Optional[torch.Tensor] = None
    out_cache_loc: Optional[torch.Tensor] = None
    req_pool_indices: Optional[torch.Tensor] = None
    seq_lens: Optional[torch.Tensor] = None
    seq_lens_cpu: Optional[torch.Tensor] = None
    mrope_positions: Optional[torch.Tensor] = None
    input_embeds: Any = None


def fb(lens, tokens, base):
    bs = len(lens)
    t = torch.arange(tokens, dtype=torch.int64)
    return FB(batch_size=bs, input_ids=t + base, positions=t + 2 * base, out_cache_loc=t + 3 * base,
              req_pool_indices=torch.arange(bs, dtype=torch.int64) + base, seq_lens=torch.tensor(lens, dtype=torch.int64),
              seq_lens_cpu=torch.tensor(lens, dtype=torch.int64))


FIELDS = ("input_ids", "positions", "out_cache_loc", "req_pool_indices", "seq_lens", "seq_lens_cpu")


def snap(f):
    return {k: getattr(f, k).clone() for k in FIELDS}


def same(f, s):
    return all(torch.equal(getattr(f, k), s[k]) for k in FIELDS)


@pytest.fixture()
def pool():
    from flliper.srt.model_executor import input_buffers as ib

    saved = dict(ib._forward_input_buffer_pool)
    ib._forward_input_buffer_pool.clear()
    yield ib
    ib._forward_input_buffer_pool.clear()
    ib._forward_input_buffer_pool.update(saved)


def eager_runner(max_bs=4, max_num_token=64, lane_tokens=32, built_lane=None):
    """An EagerRunner as __init__ leaves it (registry built under the runner's lane), without a model runner."""
    from flliper.srt.model_executor.cuda_graph_buffer_registry import build_eager_registry
    from flliper.srt.model_executor.runner.eager_runner import EagerRunner
    from flliper.srt.runtime_context import lane_scope

    er = object.__new__(EagerRunner)
    kw = dict(device=CPU, cache_loc_dtype=torch.int64)
    with lane_scope(built_lane):
        er._eager_registry = build_eager_registry(max_bs=max_bs, max_num_token=max_num_token, **kw)
    er._eager_registry_kwargs = kw
    er._eager_registry_lane = built_lane
    er._eager_max_bs = max_bs
    er._eager_max_num_token = max_num_token
    er._lane_default_tokens = lane_tokens
    return er


def decode_registry(max_bs=4):
    """The decode cuda-graph runner's input registry (bs axis at max_bs: lands on the eager registry's canonical buffers)."""
    from flliper.srt.model_executor.cuda_graph_buffer_registry import build_decode_registry

    return build_decode_registry(device=CPU, max_bs=max_bs, max_num_token=8, seq_len_fill_value=1, cache_loc_dtype=torch.int64,
                                 register_global_num_tokens=False, share_pool=True, source=None)


def slot_ptr(reg, name):
    return reg._slots[name].buffer.untyped_storage().data_ptr()


def test_the_decode_graph_inputs_land_on_the_eager_registry(pool):
    """The precondition (true before and after the fix): the serving lane's runners share one physical length buffer."""
    er = eager_runner()
    dec = decode_registry()
    for name in ("seq_lens", "seq_lens_cpu", "req_pool_indices"):
        assert slot_ptr(dec, name) == slot_ptr(er._eager_registry, name), name


def test_a_side_chunk_keeps_its_inputs_while_the_decode_round_fills_its_own(pool):
    """RED before the fix: the side chunk's ForwardBatch views are the canonical buffers, so the decode round's fill (graph runner) and a
    main-thread eager forward overwrite the chunk's lengths / slots / tokens in the middle of its forward (the 230z5 pattern: 1280 -> 110587)."""
    from flliper.srt.formhp_pdconc_tsafe import SIDE_LANE_ID
    from flliper.srt.model_executor.runner.eager_runner import EagerRunner
    from flliper.srt.runtime_context import lane_scope

    er = eager_runner()
    dec = decode_registry()
    side_in = fb([1280], 16, base=100)
    with lane_scope(SIDE_LANE_ID):  # thread B's scope (formhp_pdconc_tsafe.side_context)
        side = EagerRunner.load_batch(er, side_in)
    want = snap(side_in)
    assert same(side, want)
    # the scheduler thread's decode round, while the chunk is still in its layers: the graph runner's fill ...
    dec_in = fb([110587, 427355, 77, 5000], 4, base=900)
    dec.fill_from(dec_in, raw_bs=4, padded_bs=4, raw_num_tokens=4, padded_num_tokens=8)
    # ... and a main-thread eager forward (eager verify / decode beyond the captured sizes)
    EagerRunner.load_batch(er, fb([110587, 427355, 77], 12, base=700))
    got = snap(side)
    assert same(side, want), {k: (got[k].tolist()[:4], want[k].tolist()[:4]) for k in FIELDS if not torch.equal(got[k], want[k])}


def test_a_side_chunk_never_writes_the_decode_rounds_inputs(pool):
    """RED before the fix: the other direction (FI-PLAN-INDPTR) -- thread B's fill must not change the decode graph's static inputs."""
    from flliper.srt.formhp_pdconc_tsafe import SIDE_LANE_ID
    from flliper.srt.model_executor.runner.eager_runner import EagerRunner
    from flliper.srt.runtime_context import lane_scope

    er = eager_runner()
    dec = decode_registry()
    dec_in = fb([110587, 427355, 77, 5000], 4, base=900)
    dec.fill_from(dec_in, raw_bs=4, padded_bs=4, raw_num_tokens=4, padded_num_tokens=8)
    before = {n: dec._slots[n].buffer[:4].clone() for n in ("seq_lens", "seq_lens_cpu", "req_pool_indices")}
    with lane_scope(SIDE_LANE_ID):
        EagerRunner.load_batch(er, fb([1280], 16, base=100))
    for n, b in before.items():
        assert torch.equal(dec._slots[n].buffer[:4], b), (n, dec._slots[n].buffer[:4].tolist(), b.tolist())


def test_the_runners_own_lane_takes_its_registry_as_before(pool):
    """Bit-identical default path: under the runner's own lane load_batch hands out views of THE registry, values unchanged."""
    from flliper.srt.model_executor.runner.eager_runner import EagerRunner
    from flliper.srt.runtime_context import lane_scope

    for built in (None, 0):  # the serving group, and a dual-group lane's own runner (built under its lane)
        er = eager_runner(built_lane=built)
        f = fb([33, 44], 10, base=5)
        with lane_scope(built):
            out = EagerRunner.load_batch(er, f)
        assert same(out, snap(f))
        for n in ("seq_lens_cpu", "input_ids"):
            assert getattr(out, n).untyped_storage().data_ptr() == slot_ptr(er._eager_registry, n)
        assert not getattr(er, "_lane_registries", {})  # no second registry on the default path


def test_the_side_registry_is_private_and_grows_with_the_chunk(pool):
    from flliper.srt.formhp_pdconc_tsafe import SIDE_LANE_ID
    from flliper.srt.model_executor.runner.eager_runner import EagerRunner
    from flliper.srt.runtime_context import lane_scope

    er = eager_runner(lane_tokens=32)
    main_ptrs = {n: slot_ptr(er._eager_registry, n) for n in FIELDS}
    with lane_scope(SIDE_LANE_ID):
        small = EagerRunner.load_batch(er, fb([500], 16, base=1))
        big_in = fb([2000], 48, base=2)  # beyond the side registry's first size: it grows, never falls back onto the canonical buffers
        big = EagerRunner.load_batch(er, big_in)
    assert same(big, snap(big_in))
    for f in (small, big):
        for n in FIELDS:
            assert getattr(f, n).untyped_storage().data_ptr() not in main_ptrs.values(), n
    reg, max_bs, tokens = er._lane_registries[SIDE_LANE_ID]
    assert tokens >= 48 and max_bs >= 1


def test_thread_b_and_the_scheduler_thread_concurrently(pool):
    """The real interleaving on two threads: thread B loads its chunk under the side lane and holds the views while the scheduler thread
    fills the decode round several times; thread B then reads its lengths (what the QSA grain check / staging read)."""
    from flliper.srt.formhp_pdconc_tsafe import SIDE_LANE_ID
    from flliper.srt.model_executor.runner.eager_runner import EagerRunner
    from flliper.srt.runtime_context import lane_scope

    er = eager_runner()
    dec = decode_registry()
    loaded, decoded, out = threading.Event(), threading.Event(), {}

    def thread_b():
        with lane_scope(SIDE_LANE_ID):
            side = EagerRunner.load_batch(er, fb([1280], 16, base=100))
            loaded.set()
            decoded.wait(10)
            out["lens"] = (side.seq_lens_cpu.tolist(), side.seq_lens.tolist(), side.req_pool_indices.tolist())

    th = threading.Thread(target=thread_b)
    th.start()
    loaded.wait(10)
    for r in range(3):
        dec.fill_from(fb([110587 + r, 427355 + r, 77, 5000], 4, base=900), raw_bs=4, padded_bs=4, raw_num_tokens=4, padded_num_tokens=8)
    decoded.set()
    th.join(10)
    assert out["lens"] == ([1280], [1280], [100]), out


def test_the_side_backend_prebuilds_the_side_inputs_before_ready(pool):
    """The side registry is allocated on the scheduler thread with the side backend (before READY), booked in the side post."""
    from flliper.srt import formhp_pdconc, formhp_pdconc_tsafe as T
    from flliper.srt.formhp_pdconc_tsafe import SIDE_LANE_ID

    er = eager_runner(lane_tokens=24)
    assert T.prepare_side_eager_inputs(types.SimpleNamespace(eager_runner=er)) is True
    assert SIDE_LANE_ID in er._lane_registries and er._lane_registries[SIDE_LANE_ID][2] >= 24
    assert T.prepare_side_eager_inputs(types.SimpleNamespace()) is False  # no eager runner: named, never raises
    src = (ROOT / "formhp_pdconc_tsafe.py").read_text()
    body = src.split("def side_prefill_backend", 1)[1].split("\ndef ", 1)[0]
    assert "prepare_side_eager_inputs(model_runner)" in body
    assert formhp_pdconc.SIDE_EAGER_INPUT_MIB >= 1
    bsrc = (ROOT / "formhp_pdconc.py").read_text().split("def side_booking_mib", 1)[1].split("\ndef ", 1)[0]
    assert "SIDE_EAGER_INPUT_MIB" in bsrc
