"""p2p-rest-1228: PF2b hands its blocks from card to card, a V100's too -- no pinned host memory in between unless somebody asks for it; what leaves a V100 leaves by its copy engine."""
import os
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_compute_1cat as C1
from flliper.srt import formhp_pf2b_frame as FR
from flliper.srt import formhp_pf2b_relay as RL
from flliper.srt import formhp_pf2b_stagesvc as SV


@pytest.fixture(autouse=True)
def _defaults(monkeypatch, tmp_path):
    monkeypatch.setenv(RL.DIR_ENV, str(tmp_path))
    for k in (RL.ENV, C1.V100_FRAME_LOCAL_ENV, "FLLIPER_FORMHP_PF2B_V100_ENGINE_COPY", FR.LOCAL_ENV):
        monkeypatch.delenv(k, raising=False)
    RL._BLOCKS.clear(), RL._SAID.clear()
    yield
    RL._BLOCKS.clear(), RL._SAID.clear()


@pytest.fixture
def engine(monkeypatch):
    """What the copy engine is given: (to, bytes)."""
    seen, real = [], FR.engine_copy

    def copy(dst, src):
        seen.append((int(dst.data_ptr()), int(src.numel())))
        real(dst, src)

    monkeypatch.setattr(FR, "engine_copy", copy)
    return seen


def _ops():
    launched = []
    ops = types.SimpleNamespace(counts={"frame_sends": 0, "fences": 0, "copies": 0}, _gate=lambda: [], _gate_wide=lambda: [],
                                _launch=lambda nm, args, grid=1, block=32: launched.append((nm, int(args[0].value))))
    return ops, launched


def test_no_edge_goes_through_host_memory_in_any_episode(tmp_path):
    ln = RL.host_boot()
    assert "host switch OFF" in ln and "from card to card" in ln and not RL.decided()
    for episode in (1, 2, 3, 9):
        for role in ("src", "dst"):
            assert RL.edge("hand", 4, 1, 2, 8192, role, episode, need_pinned=True) is None
    assert os.listdir(tmp_path) == ["flliper-pf2b-relay.on"], "no block, no mark"


def test_a_v100_frames_in_its_own_memory_and_its_engine_writes_the_frame(engine):
    ops, launched = _ops()
    n = 100_000
    fb = FR.framed_bytes(n)
    dst, img, fence = torch.zeros(fb + 64, dtype=torch.uint8), torch.full((fb,), 7, dtype=torch.uint8), torch.zeros(1, dtype=torch.int32)
    C1.CudaOps.frame_send(ops, dst, torch.zeros(n, dtype=torch.uint8), 5, 9, None, fence, img=img)
    assert launched == [("v100st_frame_send_k", int(img.data_ptr()))] and engine == [(int(dst.data_ptr()), fb)]
    assert bool((dst[:fb] == 7).all()) and not bool(dst[fb:].any()) and fence.view(torch.uint8).tolist() == [7] * 4, "the word read back behind it"
    lay = types.SimpleNamespace(framed=True, slot_bytes=43_350_016)
    st = types.SimpleNamespace(spec=types.SimpleNamespace(out=types.SimpleNamespace(layout=lay)), ops=types.SimpleNamespace(frame_send_local=True))
    assert C1.V100Stage.out_img_bytes(st) == 43_350_016, "the image is there without the relay's switch"


def test_what_a_v100_sends_unframed_goes_by_the_engine_and_only_a_few_bytes_by_the_kernel(engine, monkeypatch):
    ops, launched = _ops()
    big, small = (torch.arange(FR.ENGINE_BYTES) % 251).to(torch.uint8), torch.ones(432, dtype=torch.uint8)
    dst = torch.zeros(FR.ENGINE_BYTES + 16, dtype=torch.uint8)
    C1.CudaOps.copy(ops, dst, big)
    assert torch.equal(dst[:-16], big) and engine == [(int(dst.data_ptr()), FR.ENGINE_BYTES)] and not launched and ops.counts["engine_copies"] == 1
    C1.CudaOps.copy(ops, dst, small)
    assert launched == [("v100st_copy_k", int(dst.data_ptr()))] and len(engine) == 1 and ops.counts["copies"] == 1
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_V100_ENGINE_COPY", "0")
    C1.CudaOps.copy(ops, dst, big)
    assert len(launched) == 2 and len(engine) == 1
    with pytest.raises(C1.StageRefused):
        C1.CudaOps.copy(ops, dst[:8], big)


def test_a_frame_made_here_and_copied_in_one_piece_is_the_frame_of_before(engine, monkeypatch):
    class Kernels:
        def frame_send(self, slot, payload, n4, round_, salt_):
            FR.send(slot, payload, round_, salt_)

    monkeypatch.setattr(FR, "device_ops", lambda _d=None: Kernels())
    for n in (4096, 4090):
        pay = (torch.arange(n) % 249).to(torch.uint8)
        fb = FR.framed_bytes(n)
        there, straight = torch.zeros(fb, dtype=torch.uint8), torch.zeros(fb, dtype=torch.uint8)
        FR.device_send(there, pay, 11, 5, local=True)
        FR.device_send(straight, pay, 11, 5, local=False)
        assert torch.equal(there, straight)
        out = torch.zeros(-(-n // 16) * 16, dtype=torch.uint8)
        assert not FR.receive(there, n, 11, 5, out, deadline_s=0.5) and torch.equal(out[:n], pay)
    assert [b for _to, b in engine] == [FR.framed_bytes(4096), FR.framed_bytes(4090)], "only the local form copies"


@pytest.mark.parametrize("card, local", [("v100a", True), ("3080b", None)])
def test_a_card_that_sends_into_a_v100_frames_on_itself(monkeypatch, card, local):
    from flliper.srt.formhp_pf2b_program import HandoffLayout

    cards = {1: "3080a", 2: card}
    monkeypatch.setattr(SV, "_card_of_rank", lambda r: cards[int(r)])
    monkeypatch.setattr(SV, "_fstats", lambda *_a: None)
    L = HandoffLayout(width=64, depth=2, framed=True)
    route = types.SimpleNamespace(framed=True, nbytes=2 * L.slot_bytes)
    w = SV.StageWire.__new__(SV.StageWire)
    w.__dict__.update(me=1, cache={}, timeout_s=1.0, W=64, dev="cpu", order=types.SimpleNamespace(episode=3), rp=types.SimpleNamespace(route=lambda *_a: route),
                      bw=types.SimpleNamespace(view=lambda *_a: torch.zeros(4096, dtype=torch.uint8)))
    monkeypatch.setattr(SV.StageWire, "layout", lambda *_a: L, raising=False)
    monkeypatch.setattr(SV.StageWire, "credit_of", lambda *_a: None, raising=False)
    monkeypatch.setattr(SV.StageWire, "credit_index", lambda *_a: 0, raising=False)
    snd = w.sender("hand", 3, 2)
    assert snd.local is local and snd.relay is None
