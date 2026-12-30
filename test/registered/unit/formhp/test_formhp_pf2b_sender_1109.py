"""formhp-pf2b-runner-1108 REAL_RUNNER: the stage MoE sender and the owner side (formhp_pf2b_sender), CPU.

* request / partial slot format round trip (header {layer, rows, seq, chunk}, h bf16, ids int32, w fp32);
* chunk rows: a framed route carries fewer rows (Fix A tiles) and still fits both slots;
* TWO stage senders (3080a, 3080b) x FOUR owners (5090, both 3080, a V100 rank) on CPU threads, several layers and micro-batches with more
  rows than a chunk (slot re-use, credits), framed into every non-5090 receiver: every sender's MoE == the sequential masked-id sum;
* the seam in formhp_host_mlp: inside stage_sender_scope the stage sender answers, outside it the path is today's (no host runtime -> the
  named FormhpRuntimeMissing as before).
"""

from __future__ import annotations

import threading

import pytest
import torch

from flliper.srt import formhp_pf2b_sender as SD
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry
from flliper.srt.layers.moe.formhp_exchange_multi import MultiSenderGeometry
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H, K = 64, 2


def _ms(senders=(1, 2)):
    g = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3), hidden_size=H, top_k=K, dtype_bytes=2, max_decode_rows=8,
                               prefill_sub_chunk_rows=16, buffer_depth=2, layers_per_round=48, window_bytes=1 << 22,
                               prefill_partial_bytes=4, decode_partial_bytes=4, partial_slot_bytes=4)
    return MultiSenderGeometry(base=g, senders=tuple(senders))


def test_slot_round_trip():
    h = torch.randn(5, H).to(torch.bfloat16)
    ids = torch.randint(0, 16, (5, K), dtype=torch.int32)
    w = torch.rand(5, K)
    body = SD.pack_request(7, 3, 1, h, ids, w)
    layer, rows, seq, k, h2, ids2, w2 = SD.unpack_request(body, H, K)
    assert (layer, rows, seq, k) == (7, 5, 3, 1)
    assert torch.equal(h2, h) and torch.equal(ids2, ids) and torch.equal(w2, w)
    p = torch.randn(5, H)
    pb = SD.pack_partial(7, 3, 1, p, 4)
    assert torch.equal(SD.unpack_partial_rows(pb, 5, H, 4), p)


def test_chunk_rows_framed_fit():
    ms = _ms()
    plain = SD.chunk_rows(ms, 1, 0, framed_to=set())
    framed = SD.chunk_rows(ms, 1, 2, framed_to={1, 2, 3})
    assert plain == 16 and 0 < framed < plain
    from flliper.srt import formhp_pf2b_frame as FR

    b = ms.base
    assert FR.framed_bytes(SD.HDR_BYTES + framed * SD.req_row_bytes(H, K)) <= b.req_chunk_bytes
    assert FR.framed_bytes(SD.HDR_BYTES + framed * SD.part_row_bytes(H, 4)) <= b.part_chunk_bytes
    assert SD.chunks_of(37, 16) == [(0, 16), (16, 32), (32, 37)]


def _owner_of(ids: torch.Tensor) -> torch.Tensor:
    return ids % 4                                        # expert e lives on rank e % 4 (tier = rank here)


def _tier_partial(rank: int):
    def fn(layer, h, ids, w):
        out = torch.zeros(h.shape[0], H, dtype=torch.float32)
        hf = h.to(torch.float32)
        for j in range(ids.shape[1]):
            m = (_owner_of(ids[:, j]) == rank).to(torch.float32) * w[:, j]
            out += m.unsqueeze(1) * hf * (ids[:, j].to(torch.float32) + 1).unsqueeze(1) * (layer + 1)
        return out
    return fn


def _reference(layer, h, ids, w):
    return sum(_tier_partial(r)(layer, h, ids, w) for r in range(4))


def test_two_senders_four_owners_match_the_sequential_sum():
    from flliper.srt.layers.moe import formhp_pfcpp

    formhp_pfcpp.prepare(("cpu",), wait=True)              # the CPU stream ops loaded BEFORE the threads (lib() is lazy: a thread would see None)
    ms = _ms()
    ft = {1, 2, 3}                                         # every receiver but the 5090 reads framed (Fix A)
    owner_win = {o: torch.zeros(ms.required_owner_window_bytes(o), dtype=torch.uint8) for o in ms.owners}
    inbox = {s: torch.zeros(ms.required_sender_window_bytes(s), dtype=torch.uint8) for s in ms.senders}
    layers = {1: [3, 4, 5], 2: [10, 11]}
    blocks = [37, 20]                                      # rows of the pass's micro-batches (> a chunk: slot re-use and credits)
    torch.manual_seed(5)
    inputs = {(s, j, l): (torch.randn(R, H).to(torch.bfloat16), torch.randint(0, 16, (R, K), dtype=torch.int32), torch.rand(R, K))
              for s in ms.senders for j, R in enumerate(blocks) for l in layers[s]}
    senders = {}
    for s in ms.senders:
        senders[s] = SD.StageMoeSender(ms, s, owner_views=owner_win, inbox=inbox[s], own_partial=_tier_partial(s),
                                       route_fn=lambda mlp, h, fb: (mlp[1], mlp[2]), shared_fn=lambda mlp, h: None, framed_to=ft,
                                       timeout_s=20.0, card=f"r{s}")
    errors, out = [], {}

    def run_sender(s):
        try:
            for j, R in enumerate(blocks):
                for l in layers[s]:
                    h, ids, w = inputs[(s, j, l)]
                    out[(s, j, l)] = senders[s].moe((None, ids, w), h, None, l)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    owners = {o: SD.make_owner_service(ms, o, owner_win[o], {s: inbox[s] for s in ms.foreign_senders(o)}, _tier_partial(o),
                                       framed_to=ft, timeout_s=20.0) for o in ms.owners}

    def run_owner(o, s):
        try:
            owners[o].arm(SD.owner_windows(ms, o, s, blocks, layers[s], framed_to=ft))
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    th = [threading.Thread(target=run_sender, args=(s,)) for s in ms.senders]
    th += [threading.Thread(target=run_owner, args=(o, s)) for o in ms.owners for s in ms.foreign_senders(o)]
    for t in th:
        t.start()
    for t in th:
        t.join(60)
    assert not errors, sorted({f"{type(e).__name__}: {e}" for e in errors})
    assert not any(t.is_alive() for t in th)
    for (s, j, l), y in out.items():
        h, ids, w = inputs[(s, j, l)]
        ref = _reference(l, h, ids, w).to(torch.bfloat16)
        assert torch.allclose(y.float(), ref.float(), rtol=2e-2, atol=2e-2), (s, j, l)
    for s in ms.senders:
        assert senders[s].c["windows"] == len(blocks) * len(layers[s])
        assert "FORMHP-PF2B-SENDER" in senders[s].line(1)
        assert senders[s].frame_bad() == 0
    for o in ms.owners:
        assert owners[o].pf2b_counters["windows"] > 0


def test_host_mlp_seam():
    from flliper.srt import formhp_worker_forward as WF

    class Fake:
        def moe(self, mlp, h, fb, layer_id):
            return h * 2

    h = torch.ones(3, 4)
    with SD.stage_sender_scope(Fake()):
        assert torch.equal(WF.formhp_host_mlp(None, h, None, 0), h * 2)
    assert SD.current_stage_sender() is None
    WF.clear_formhp_runtimes()
    with pytest.raises(WF.FormhpRuntimeMissing):
        WF.formhp_host_mlp(None, h, None, 0)
