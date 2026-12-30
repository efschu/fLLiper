# SPDX-License-Identifier: Apache-2.0
"""formhp-review7-1031: review of 03cdfc896 (formhp-ggufpad-1031, guard rows behind every GGUF slot). CPU only (no card).

* K1 (critical): the peer cold engine copy (formhp_peer_cold._cold_engine_copy) addressed the staging stacks as ``data_ptr + j * row
  bytes``. The GGUF down stack from ExpertFormat.slot_buffer carries a zeroed guard row behind every slot (its step = rows + guard), so
  slot j >= 1 landed shifted by j guard rows over the previous slot's guard -- the arena view (step = slot stride) then read wrong
  weights. Now: each slot at the buffer's own step; a buffer whose slot is not one run of the row bytes is not taken.
* H1: the swap mover's payload stack (device_rows_to_marlin) carries no guard (it is never an arena a kernel reads; a guarded w2 pushed
  every packer off its one-copy path).
* M1: a batch write into a guarded host stack (block_write_rows) and the KV-elastic batch move (_move_many) take the slot bytes at the
  slot step in one index_copy_ instead of falling back to per-expert copies; the guard is never written.
* N1: FORMHP-LOAD-LEDGER expert_gib counts the guard bytes the plan books.
One file, plain pytest, never -n.
"""

from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import ctypes  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.expfmt.formats import gguf as fg  # noqa: E402
from flliper.srt.expfmt.formats import gguf_types as gt  # noqa: E402
from flliper.srt.expfmt.kernel_impl import gguf_arena as ga  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

Q8_0, IQ4_NL, IQ3_S = 8, 20, 21
H, I = 512, 640


@pytest.fixture(autouse=True)
def _pad_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_GGUF_ROW_PAD", raising=False)
    old = dict(fg._BOOT)
    yield
    fg._BOOT.clear()
    fg._BOOT.update(old)


class _OnCard:
    """A CPU tensor that answers ``device`` as a card (the engine copy's gate) -- everything else is the tensor's."""

    def __init__(self, t: torch.Tensor):
        self._t = t
        self.device = torch.device("cuda", 0)

    def __getattr__(self, name):
        return getattr(self._t, name)

    def __getitem__(self, k):
        return self._t[k]


def _run_ops_on_host(_dev, _like, ops, _what):
    for d, s, w in zip(ops["dst"].tolist(), ops["src"].tolist(), ops["width"].tolist()):
        ctypes.memmove(int(d), int(s), int(w))
    return True


@pytest.mark.parametrize("td", [Q8_0, IQ4_NL])
def test_peer_cold_engine_copy_lands_every_slot_at_the_guarded_step(monkeypatch, td):
    from flliper.srt.layers.moe import formhp_peer_cold as pc
    from flliper.srt.layers.moe import formhp_swap_engine as se

    monkeypatch.setattr(pc, "_cold_engine_on", lambda: True)
    monkeypatch.setattr(se, "submit_copies", _run_ops_on_host)
    rd, rg = gt.row_bytes(td, I), gt.row_bytes(IQ3_S, H)
    g = torch.Generator().manual_seed(7)
    experts = [SimpleNamespace(gu=torch.randint(0, 256, (2 * I, rg), dtype=torch.uint8, generator=g),
                               down=torch.randint(0, 256, (H, rd), dtype=torch.uint8, generator=g)) for _ in range(5)]
    rows = [4, 0, 2]
    w13b = torch.empty((3, 2 * I, rg), dtype=torch.uint8)
    w2b = ga.alloc_slots(3, H, rd, ga.guard_rows(td, I))
    assert ga.slot_guard_bytes(w2b) == rd  # the buffer the peer stages into IS guarded (slot_buffer of the GGUF format)
    assert pc._cold_engine_copy(experts, rows, _OnCard(w13b), _OnCard(w2b), None) is True
    for j, r in enumerate(rows):
        assert torch.equal(w2b[j], experts[r].down) and torch.equal(w13b[j], experts[r].gu)
    assert bool((ga.slot_rows_full(w2b)[:, H:] == 0).all())  # every guard still zero (the old j * row-bytes step wrote slot j+1 there)


def test_peer_cold_engine_copy_refuses_a_slot_that_is_no_single_run(monkeypatch):
    from flliper.srt.layers.moe import formhp_peer_cold as pc
    from flliper.srt.layers.moe import formhp_swap_engine as se

    monkeypatch.setattr(pc, "_cold_engine_on", lambda: True)
    monkeypatch.setattr(se, "submit_copies", lambda *a: pytest.fail("a non-run slot must not reach the engine"))
    ex = [SimpleNamespace(gu=torch.zeros(4, 8, dtype=torch.uint8), down=torch.zeros(4, 8, dtype=torch.uint8))]
    w13b = torch.empty((1, 4, 8), dtype=torch.uint8)
    w2b = torch.empty((1, 4, 16), dtype=torch.uint8)[:, :, :8]  # rows strided inside a slot
    assert pc._cold_engine_copy(ex, [0], _OnCard(w13b), _OnCard(w2b), None) is False
    assert pc._slot_step(torch.empty(3, 4, 8, dtype=torch.uint8), 32) == 32
    assert pc._slot_step(ga.alloc_slots(3, 4, 8, 1), 32) == 40


def test_mover_payload_stack_stays_contiguous():
    rd, rg = gt.row_bytes(Q8_0, I), gt.row_bytes(IQ3_S, H)
    gu = torch.randint(0, 256, (3, 2 * I, rg), dtype=torch.uint8)
    dn = torch.randint(0, 256, (3, H, rd), dtype=torch.uint8)
    blk = fg._GgufOps.device_rows_to_marlin(gu, dn, key=(IQ3_S, IQ3_S, Q8_0))
    assert blk.w2.is_contiguous() and ga.slot_guard_bytes(blk.w2) == 0 and torch.equal(blk.w2, dn)
    assert blk.w2.data_ptr() != dn.data_ptr()  # still its own copy


def _guarded_host_block(seed: int):
    g = torch.Generator().manual_seed(seed)
    rd, rg = gt.row_bytes(Q8_0, I), gt.row_bytes(IQ3_S, H)
    w2 = ga.alloc_slots(6, H, rd, ga.guard_rows(Q8_0, I))
    w2.copy_(torch.randint(0, 256, (6, H, rd), dtype=torch.uint8, generator=g))
    w13 = torch.randint(0, 256, (6, 2 * I, rg), dtype=torch.uint8, generator=g)
    return ga.GgufArenaBlock(w2=w2, t1=IQ3_S, t3=IQ3_S, t2=Q8_0, w13=w13)


def test_block_write_rows_lands_a_batch_in_a_guarded_stack_in_one_copy():
    from flliper.srt.layers.moe import formhp_swap_cascade as sc

    blk = _guarded_host_block(1)
    rd, rg = gt.row_bytes(Q8_0, I), gt.row_bytes(IQ3_S, H)
    fields = {"w13": torch.randint(0, 256, (2, 2 * I, rg), dtype=torch.uint8),
              "w2": torch.randint(0, 256, (2, H, rd), dtype=torch.uint8),
              "tt": blk.tt[:2].clone()}
    calls = []
    real = torch.Tensor.index_copy_
    torch.Tensor.index_copy_ = lambda self, *a, **k: (calls.append(tuple(self.shape)), real(self, *a, **k))[1]
    try:
        before = blk.w2.clone()
        assert sc.block_write_rows(blk, [4, 1], fields, torch.full((2, 2), float("nan"))) is True
    finally:
        torch.Tensor.index_copy_ = real
    assert torch.equal(blk.w2[4], fields["w2"][0]) and torch.equal(blk.w2[1], fields["w2"][1])
    assert torch.equal(blk.w13[4], fields["w13"][0])
    for s in (0, 2, 3, 5):
        assert torch.equal(blk.w2[s], before[s])
    assert bool((ga.slot_rows_full(blk.w2)[:, H:] == 0).all())
    assert (6, H * rd) in calls  # the guarded field took ONE byte-row index_copy_ (not the per-expert fallback)


def test_kv_elastic_move_many_moves_guarded_slots_in_one_gather(monkeypatch):
    from flliper.srt import formhp_kv_elastic as ke

    monkeypatch.setattr(ke, "handback_async_on", lambda: True)
    blk = _guarded_host_block(2)
    before = blk.w2.clone(), blk.w13.clone()
    fake = SimpleNamespace(store=SimpleNamespace(host=SimpleNamespace(blocks={0: blk})), _move_sources_guard=lambda l, mv: None)
    fake._move = lambda *a: pytest.fail("the guarded stack must not fall back to the per-move loop")
    ke.HostKvElastic._move_many(fake, 0, [(10, 5, 0), (11, 4, 2)])
    assert torch.equal(blk.w2[0], before[0][5]) and torch.equal(blk.w2[2], before[0][4])
    assert torch.equal(blk.w13[0], before[1][5]) and torch.equal(blk.w13[2], before[1][4])
    for s in (1, 3, 4, 5):
        assert torch.equal(blk.w2[s], before[0][s])
    assert bool((ga.slot_rows_full(blk.w2)[:, H:] == 0).all())


def test_load_ledger_counts_the_guard_bytes(monkeypatch):
    from flliper.srt import formhp_construct as fc

    w2 = torch.nn.Parameter(ga.alloc_slots(4, H, gt.row_bytes(Q8_0, I), 1), requires_grad=False)
    experts = torch.nn.Module()
    experts.w2_qweight = w2
    layer = SimpleNamespace(mlp=SimpleNamespace(experts=experts))
    inner = SimpleNamespace(layers=[layer])
    boot = SimpleNamespace(expert_bytes_of=lambda role: 0)
    got = fc.log_load_ledger(SimpleNamespace(gpu_id=0, tp_rank=0, model=None), boot, "host", inner)
    assert got is not None
    want = 4 * (H + 1) * gt.row_bytes(Q8_0, I) / 2.0**30
    assert abs(got["expert_gib"] - want) < 1e-12
