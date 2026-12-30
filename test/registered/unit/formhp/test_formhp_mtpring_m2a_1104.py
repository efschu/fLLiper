"""D4-M2a formhp-mtpring-1104: the MTP ring hooked into the NEXTN/EAGLE draft (Form B host). CPU only.

Danger direction pinned here: the draft reads WRONG or STALE ring cells -- a row mapped to another seat, a cell of the previous occupant
of a seat behind a prefix-cache hit, a cell read before this forward wrote it, a prefill chunk skipped although a later draft reads its
cells, or the ring path taken by a TARGET layer. None of these can change an emitted token (exact verify); they lower the acceptance.
"""

import math
from types import SimpleNamespace

import pytest
import torch

from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.speculative import formhp_mtp_ring as mr


def _ring(seats=3, window=64, max_t=4, kv_heads=2, head_dim=64):
    return mr.MtpDraftRing(mr.geometry(seats, window, max_t, kv_heads=kv_heads, head_dim=head_dim))


def _fb(mode, rpi, esl=None):
    return SimpleNamespace(forward_mode=mode, req_pool_indices=torch.tensor(rpi),
                           extend_seq_lens=None if esl is None else torch.tensor(esl))


def test_row_seats_extend_decode_and_draft_extend_v2():
    assert mr.row_seats(_fb(ForwardMode.EXTEND, [2, 0], [3, 2]), 5).tolist() == [2, 2, 2, 0, 0]
    assert mr.row_seats(_fb(ForwardMode.DECODE, [2, 0]), 2).tolist() == [2, 0]
    # EAGLE v2 draft extend: a fixed number of rows per request, request-major (is_extend() excludes DRAFT_EXTEND_V2)
    assert mr.row_seats(_fb(ForwardMode.DRAFT_EXTEND_V2, [1, 2], [4, 4]), 8).tolist() == [1, 1, 1, 1, 2, 2, 2, 2]


def test_prefill_chunk_skip_rule():
    assert mr.prefill_chunk_skippable([1000], [40000], 32768)          # 1000 <= 40000 - 32768
    assert not mr.prefill_chunk_skippable([8000], [40000], 32768)      # a later draft reads cells >= 7233
    assert not mr.prefill_chunk_skippable([1000, 8000], [40000, 40000], 32768)
    assert not mr.prefill_chunk_skippable([], [], 32768)


def test_note_prefill_resets_a_seat_only_when_its_request_changes():
    ring = _ring()
    mr.install(ring)
    try:
        assert mr.note_prefill(ring, [1], ["a"], [0]) == 1
        assert int(ring.valid_from[1]) == 0
        assert mr.note_prefill(ring, [1], ["a"], [500]) == 0          # second chunk of the same request
        assert int(ring.valid_from[1]) == 0
        assert mr.note_prefill(ring, [1], ["b"], [40]) == 1           # new occupant with a 40-token prefix-cache hit
        assert int(ring.valid_from[1]) == 40
    finally:
        mr.install(None)


def _attend(ring, q, k, v, pos, fb):
    t, hq, d = q.shape
    return mr.attend(q.reshape(t, hq * d), k.reshape(t, -1), v.reshape(t, -1), pos, fb, hq, k.shape[1], d, None).reshape(t, hq, d)


@pytest.fixture
def ref_path(monkeypatch):
    """The fp32 reference path (exact against the dequantised cells); a desktop runs with TRITON_INTERPRET=1, i.e. the fp16 kernel."""
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)


def test_attend_writes_before_reading_and_matches_the_reference(ref_path):
    ring = _ring()
    mr.install(ring)
    try:
        g = torch.Generator().manual_seed(0)
        n = 20
        k, v = torch.randn(n, 2, 64, generator=g), torch.randn(n, 2, 64, generator=g)
        q = torch.randn(n, 4, 64, generator=g)
        mr.note_prefill(ring, [2], ["r"], [0])
        out = _attend(ring, q, k, v, torch.arange(n), _fb(ForwardMode.EXTEND, [2], [n]))
        kd = mr.dequantize_rows(mr.quantize_rows(k), 2, 64)
        vd = mr.dequantize_rows(mr.quantize_rows(v), 2, 64)
        for r in (0, 7, 19):                                           # causal: row r sees cells 0..r, its own included
            for h in (0, 3):
                a = torch.softmax(q[r, h] @ kd[: r + 1, h // 2].t() / math.sqrt(64), -1)
                assert torch.allclose(out[r, h].float(), a @ vd[: r + 1, h // 2], atol=1e-4)
    finally:
        mr.install(None)


@pytest.mark.parametrize("path", ["reference", "kernel"])
def test_prefix_hit_never_reads_the_previous_occupant(monkeypatch, path):
    if path == "reference":
        monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    else:
        pytest.importorskip("triton")
        monkeypatch.setenv("TRITON_INTERPRET", "1")
    tol = 1e-4 if path == "reference" else 3e-2           # the kernel: fp16 products, fp32 accumulation
    ring = _ring()
    mr.install(ring)
    try:
        g = torch.Generator().manual_seed(1)
        old_k, old_v = torch.randn(30, 2, 64, generator=g) * 50, torch.randn(30, 2, 64, generator=g) * 50
        mr.note_prefill(ring, [0], ["old"], [0])
        ring.write(torch.zeros(30, dtype=torch.long), torch.arange(30), old_k, old_v)
        mr.note_prefill(ring, [0], ["new"], [25])                      # new request, prefix 0..24 from the cache
        k, v, q = torch.randn(3, 2, 64, generator=g), torch.randn(3, 2, 64, generator=g), torch.randn(3, 4, 64, generator=g)
        out = _attend(ring, q, k, v, torch.arange(25, 28), _fb(ForwardMode.EXTEND, [0], [3]))
        vd = mr.dequantize_rows(mr.quantize_rows(v), 2, 64)
        kd = mr.dequantize_rows(mr.quantize_rows(k), 2, 64)
        a = torch.softmax(q[2, 0] @ kd[:, 0].t() / math.sqrt(64), -1)
        assert torch.allclose(out[2, 0].float(), a @ vd[:, 0], atol=tol)   # only cells 25..27 (the old ones are x50: far off)
    finally:
        mr.install(None)


def test_rows_go_to_their_own_seat(ref_path):
    ring = _ring()
    mr.install(ring)
    try:
        g = torch.Generator().manual_seed(2)
        k, v = torch.randn(4, 2, 64, generator=g), torch.randn(4, 2, 64, generator=g)
        mr.note_prefill(ring, [1, 2], ["x", "y"], [0, 0])
        _attend(ring, torch.randn(4, 4, 64, generator=g), k, v, torch.tensor([0, 1, 0, 1]),
                _fb(ForwardMode.EXTEND, [1, 2], [2, 2]))
        c = ring.geo.cells
        assert torch.equal(ring.k[c + 0], mr.quantize_rows(k[0:1])[0]) and torch.equal(ring.k[2 * c + 1], mr.quantize_rows(k[3:4])[0])
        assert torch.all(ring.k[0:2] == 0)                             # seat 0 untouched
    finally:
        mr.install(None)


class _Sentinel(Exception):
    pass


def _layer_stub(is_nextn):
    calls = []

    def ring_path(positions, hidden_states, forward_batch, mod):
        calls.append("ring")
        return "ring-out"

    def prepare(**kw):
        raise _Sentinel()

    return SimpleNamespace(is_nextn=is_nextn, is_qsa=False, alt_stream=None, _self_attention_mtp_ring=ring_path,
                           _prepare_qkv_gate=prepare), calls


def test_only_the_mtp_layer_takes_the_ring_and_only_while_installed():
    from flliper.srt.models.qwen4_exp import Qwen4ExpAttentionDecoderLayer as L

    fn = L.self_attention
    mr.install(_ring())
    try:
        stub, calls = _layer_stub(True)
        assert fn(stub, torch.zeros(1), torch.zeros(1, 4), None) == "ring-out" and calls == ["ring"]
        stub, calls = _layer_stub(False)                               # a TARGET attention layer: never the ring
        with pytest.raises(_Sentinel):
            fn(stub, torch.zeros(1), torch.zeros(1, 4), None)
        assert calls == []
    finally:
        mr.install(None)
    stub, calls = _layer_stub(True)                                    # MTP layer, no ring installed: the pool path
    with pytest.raises(_Sentinel):
        fn(stub, torch.zeros(1), torch.zeros(1, 4), None)


def test_on_line_and_switch_defaults():
    from flliper.srt.environ import envs

    assert envs.FLLIPER_FORMHP_MTP_RING.get() is True and envs.FLLIPER_FORMHP_MTP_WINDOW.get() == 32768
    line = mr.on_line(mr.MtpDraftRing(mr.geometry(7, 32768, 4)))
    assert line.startswith("FORMHP-MTP-RING ON window=32768 seats=7") and "bf16_mib=" in line


# ----------------------------------------------------------------------------------------------- review M2a v3 (05.11.): MUSS 1 / MUSS 2
def test_install_once_reuses_the_ring_and_refuses_another_geometry():
    mr.install(None)
    try:
        g = mr.geometry(3, 64, mr.RING_MAX_T, kv_heads=2, head_dim=64)
        a = mr.install_once(g)
        b = mr.install_once(mr.geometry(3, 64, mr.RING_MAX_T, kv_heads=2, head_dim=64))   # a later init_attention_backend
        assert a is b and mr.active() is a and a.k.data_ptr() == b.k.data_ptr()
        with pytest.raises(RuntimeError, match="another geometry"):
            mr.install_once(mr.geometry(4, 64, mr.RING_MAX_T, kv_heads=2, head_dim=64))
        assert mr.active() is a                                         # the installed ring stays (captured graphs point into it)
    finally:
        mr.install(None)


def test_install_once_normalises_an_index_less_cuda_name(monkeypatch):
    # ModelRunner.device is the string "cuda"; a ring created on it reports cuda:<current>. The old str() compare ("cuda" vs "cuda:0")
    # refused every second install_once (review M2a v4 MUSS). Simulated: a ring whose tensors report cuda:0, no CUDA needed.
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    assert mr.norm_device("cuda") == torch.device("cuda", 0) and mr.norm_device("cuda:1") == torch.device("cuda", 1)
    assert mr.norm_device("cpu") == torch.device("cpu") and mr.norm_device(torch.device("cuda", 0)) == torch.device("cuda", 0)
    g = mr.geometry(3, 64, mr.RING_MAX_T, kv_heads=2, head_dim=64)
    fake = SimpleNamespace(geo=g, k=SimpleNamespace(device=torch.device("cuda", 0)))
    mr.install(None)
    mr._ACTIVE["ring"] = fake
    try:
        assert mr.install_once(mr.geometry(3, 64, mr.RING_MAX_T, kv_heads=2, head_dim=64), device="cuda") is fake
        assert mr.install_once(g, device="cuda") is fake                # every further call, not only the second
        assert mr.install_once(g, device=torch.device("cuda", 0)) is fake
        assert mr.install_once(g, device="cuda:0") is fake
        with pytest.raises(RuntimeError, match="same geometry is requested on cuda:1"):
            mr.install_once(g, device="cuda:1")
        with pytest.raises(RuntimeError, match="another geometry"):
            mr.install_once(mr.geometry(4, 64, mr.RING_MAX_T, kv_heads=2, head_dim=64), device="cuda")
        assert mr.active() is fake
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)    # "cuda" now means cuda:1 -> not the installed ring
        with pytest.raises(RuntimeError, match="same geometry"):
            mr.install_once(g, device="cuda")
    finally:
        mr.install(None)


def test_prefill_skip_boundary_is_exact():
    t, w = 40000, 32768
    assert mr.prefill_chunk_skippable([t - w], [t], w)                  # the last cell read by position t-1 is t-W: skippable up to it
    assert not mr.prefill_chunk_skippable([t - w + 1], [t], w)          # one more and position t-W is written by this chunk


def test_planner_books_the_ring_in_the_mtp_post(monkeypatch):
    from flliper.srt import formhp_construct as fc

    monkeypatch.setenv("FLLIPER_FORMHP_MTP_WINDOW", "32768")
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_KV_FORMAT", "int8_g64")  # formhp-kvdtype-1105: the ring follows --kv-cache-dtype
    on = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), drafter="mtp", seats=6))
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "0")
    off = fc.solve_boot_plan(fc.BootInputs(budgets_mib=(32607, 20480, 20480), drafter="mtp", seats=6))
    ring = mr.geometry(6 + 1, 32768, mr.RING_MAX_T).bytes_total
    assert abs((on.plan.posts.mtp_gib - off.plan.posts.mtp_gib) * 1024**3 - ring) < 1.0
