"""formhp-pf2b-runner-1108: the framed V100 -> 3080 hand-off (formhp_pf2b_frame) is barlink's Fix-A frame BIT FOR BIT (pinned against the host
reference barlink_bar1_frame.frame_slot / verify_slot), rejects a stale packet / stale trailer / torn packet, and the receiver re-reads until
the tile matches (counters trailer_bad / reread / final_bad); the module imports nothing but torch (the V100 peer loads it by path)."""

from __future__ import annotations

import ast
import os
import pathlib

import torch

from flliper.srt import formhp_pf2b_frame as F
from flliper.srt.distributed.device_communicators import barlink_bar1_frame as R
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _payload(n, seed):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, 256, (n,), dtype=torch.uint8, generator=g)


def test_bit_identical_to_the_barlink_reference():
    for n, rnd, slt in ((16, 1, F.salt(0, 3)), (496, 7, F.salt(2, 1)), (1000, 2 ** 40 + 5, F.salt(9, 4)), (5000, 3, F.salt(1, 2))):
        p = _payload(n, n)
        mine = bytes(F.frame(p, rnd, slt).numpy())
        ref = R.frame_slot(bytes(p.numpy()), rnd, slt)
        assert mine == ref, n
        n4 = -(-n // 16)
        assert R.verify_slot(mine, n4, rnd, slt) == []
        assert not F.verify(torch.frombuffer(bytearray(ref), dtype=torch.uint8), n, rnd, slt).any()


def test_rejects_stale_and_torn_and_rereads():
    n, rnd, slt = 3000, 11, F.salt(1, 2)
    p = _payload(n, 1)
    good = F.frame(p, rnd, slt).clone()
    old = F.frame(_payload(n, 2), rnd - 1, slt)          # the slot's previous use
    win = good.clone()
    win[512 + 16 * 3: 512 + 16 * 4] = old[512 + 16 * 3: 512 + 16 * 4]   # tile 1: one data packet stale
    win[2 * 512 + 496: 3 * 512] = old[2 * 512 + 496: 3 * 512]           # tile 2: stale trailer
    win[3 * 512 + 8: 3 * 512 + 12] ^= 0x5A                              # tile 3: a torn packet (4 bytes new)
    assert F.verify(win, n, rnd, slt).nonzero().reshape(-1).tolist() == [1, 2, 3]
    st = F.FrameStats("v100b->3080a")
    out = torch.zeros(n, dtype=torch.uint8)
    arrivals = {"n": 0}

    def reread(tiles):        # the posted writes become visible after one re-read
        arrivals["n"] += 1
        win.copy_(good)
    assert F.receive(win, n, rnd, slt, out, stats=st, reread=reread) == 0
    assert torch.equal(out, p) and st.c["trailer_bad"] == 3 and st.c["reread"] == 1 and st.c["final_bad"] == 0
    assert "FORMHP-PF2B-FRAME link=v100b->3080a" in st.line() and "final_bad=0" in st.line()
    never = good.clone()
    never[100] ^= 1
    st2 = F.FrameStats("x")
    assert F.receive(never, n, rnd, slt, torch.zeros(n, dtype=torch.uint8), stats=st2, deadline_s=0.05, reread=lambda t: None) == 1
    assert st2.c["final_bad"] == 1 and st2.c["reread"] >= 1


def test_send_frames_and_fences_and_imports_only_torch():
    n = 1234
    p = _payload(n, 5)
    win = torch.zeros(F.framed_bytes(n) + 64, dtype=torch.uint8)
    st = F.FrameStats("v100a->3080b")
    fw = torch.zeros(1, dtype=torch.int32)
    F.send(win, p, 4, F.salt(0, 1), stats=st, fence_word=fw)
    assert not F.verify(win, n, 4, F.salt(0, 1)).any() and st.c["fences"] == 1
    tree = ast.parse(pathlib.Path(F.__file__).read_text())
    mods = {(n.module if isinstance(n, ast.ImportFrom) else a.name).split(".")[0]
            for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in getattr(n, "names", [])}
    assert mods <= {"__future__", "ast", "ctypes", "glob", "os", "time", "typing", "torch"}, mods


def test_device_source_is_barlinks_frame_code():
    """The kernels are built from barlink's OWN device code (one copy of the source text): FRAME_CUDA_SRC verbatim, the three primitives it
    needs text-identical to barlink_bar1_ext's."""
    from flliper.srt.distributed.device_communicators import barlink_bar1_ext as X

    src = F.cuda_source()
    # (167) the status word is frRecvTile's abort word, and a tile begins no re-read while it is set (lane 0 reads, the warp leaves together)
    assert R.FRAME_CUDA_SRC in src and "frRecvTile(slot, tile, lane, valid, key, round, &v, capCycles, (const unsigned int *)status)" in src
    assert "const int dead = __shfl_sync(FR_FULL, (lane == 0) ? *(const volatile int *)status : 0, 0);" in src
    assert "abortHost != nullptr" in R.FRAME_CUDA_SRC and "*(const volatile unsigned int *)abortHost != 0u" in R.FRAME_CUDA_SRC, \
        "barlink's frRecvTile leaves at its abort word -- the hook (167) uses"
    ext_src = X._CUDA_SRC if hasattr(X, "_CUDA_SRC") else open(X.__file__).read()
    for fn in ("__device__ __forceinline__ uint4 readV4(const void *p)", "__device__ __forceinline__ void writeV4(void *p, uint4 v)"):
        i = F.PRELUDE.index(fn)
        body = F.PRELUDE[i: F.PRELUDE.index("}", i) + 1]
        assert body in ext_src, fn
    assert src.index("readV4(const void") < src.index("frRecvTile") < src.index("pf2b_frame_recv_k")


def test_device_kernels_compile_with_nvrtc():
    """A real compile of the two kernels with NVRTC for the V100 (sm_70), the 3080 (sm_86) and the 5090 (sm_120) -- device code only, no GPU
    needed, no host headers (the host-nvcc build fails on the glibc / CUDA math headers, cospi/sinpi). Skipped only without libnvrtc."""
    import pytest

    try:
        F._nvrtc()
    except OSError as e:
        pytest.skip(f"no libnvrtc: {e}")
    for arch in ("sm_70", "sm_86", "sm_120"):
        try:
            cub = F.compile_cubin(arch)
        except RuntimeError as e:
            if arch in ("sm_70", "sm_120") and "invalid value for --gpu-architecture" in str(e):
                continue                       # an NVRTC older than 12.8 does not know the 5090, one of CUDA 13 the V100 no more -- each card's own does
            raise
        assert cub[:4] == b"\x7fELF" and b"pf2b_frame_recv_k" in cub and b"pf2b_frame_send_k" in cub, arch


def test_167_an_ended_episode_writes_the_failed_status_into_a_framed_receivers_word(monkeypatch):
    """Z1C73: "hand/2/r frame tiles=0 trailer_bad=22848 reread=22848 final_bad=19584 status=3" -- a receive kernel behind a released
    arrival re-read a frame that was never sent, every tile to its ~2 s deadline. ``FlagHandoffReceiver.release_frame`` writes barlink's failed
    status into the receiver's status word on the device's release stream, never waiting; a host frame / an unframed link: nothing."""
    import types

    from flliper.srt import formhp_pf2b_link as LK

    assert F.FR_STATUS_VALUE == 3 and "#define FR_STATUS 3u" in R.FRAME_CUDA_SRC
    calls = []

    class _T:                                   # a status word "on a card"
        is_cuda = True
        device = "cuda:1"

        def view(self, dt):
            return self

        def __getitem__(self, k):
            return self

    monkeypatch.setattr(LK._pf, "release_u32", lambda word, value, stream=None, wait=True: calls.append((word, value, stream, wait)) or "ev")
    monkeypatch.setattr(LK.DO, "release_stream", lambda d: ("release", d))
    rc = LK.FlagHandoffReceiver.__new__(LK.FlagHandoffReceiver)
    rc.frame_stats = types.SimpleNamespace(status=_T())
    assert rc.release_frame() == "ev" and calls == [(rc.frame_stats.status, 3, ("release", "cuda:1"), False)]
    rc.frame_stats = F.FrameStats("hand 0->1")                 # a host frame: no device status word
    assert rc.release_frame() is None
    rc.frame_stats = None                                      # an unframed link
    assert rc.release_frame() is None and len(calls) == 1


def test_207_a_framed_send_builds_its_frame_locally_and_ships_it_as_one_copy(monkeypatch):
    """(207) Z1D06: 'handoff_ms=152.964' for one 40-MiB block -- the send kernel stored 16 bytes at a time into the receiver's mapped slot.
    The frame is built on the sender's card and copied over in one piece; the slot's bytes are the SAME, the receiver verifies as before;
    FLLIPER_FORMHP_PF2B_FRAME_LOCAL=0 = the direct form."""
    calls = []

    class Ops:
        """A stand-in for the compiled kernels: the send kernel is the CPU reference, into whatever slot it is given."""

        def frame_send(self, slot, payload, n4, round_, salt_):
            calls.append(int(slot.data_ptr()))
            F.frame(payload[: int(n4) * F.PACKET], int(round_), int(salt_), out=slot[: F.framed_bytes(int(n4) * F.PACKET)])

    monkeypatch.setattr(F, "device_ops", lambda device=None: Ops())
    n = 5000                                             # not a multiple of the packet: the padded tail travels too
    p = _payload(n, 9)
    fb = F.framed_bytes(n)
    outs = {}
    for mode in ("1", "0"):
        monkeypatch.setenv(F.LOCAL_ENV, mode)
        win = torch.zeros(fb + 64, dtype=torch.uint8)
        fw = torch.zeros(1, dtype=torch.int32)
        st = F.FrameStats("3080a->v100a")
        F.device_send(win, p, 7, F.salt(1, 3), stats=st, fence_word=fw)
        assert not F.verify(win, n, 7, F.salt(1, 3)).any(), f"mode {mode}: the receiver's check passes"
        assert st.c["fences"] == 1 and bytes(fw.view(torch.uint8).tolist()) == bytes(win[fb - 4: fb].tolist()), "the fence read the slot's last bytes back"
        assert not win[fb:].any(), "nothing behind the frame is written"
        outs[mode] = (win.clone(), calls[-1] == int(win.data_ptr()))
    assert torch.equal(outs["1"][0], outs["0"][0]), "the slot holds the same bytes either way"
    assert outs["0"][1] is True and outs["1"][1] is False, "direct: the kernel writes the slot; local: it writes a buffer of the sender's"
    # a slot too small for the frame is left to the direct form (it raises / refuses as it always did -- no silent short copy)
    monkeypatch.setenv(F.LOCAL_ENV, "1")
    small = torch.zeros(fb - F.TILE, dtype=torch.uint8)
    try:
        F.device_send(small, p, 7, F.salt(1, 3))
    except Exception:  # noqa: BLE001 -- the reference refuses a short slot
        pass
    assert calls[-1] == int(small.data_ptr())
    # (207b) the caller's own word beats the switch: the weight chunks of the bulk lane keep the direct form
    win = torch.zeros(fb, dtype=torch.uint8)
    F.device_send(win, p, 7, F.salt(1, 3), local=False)
    assert calls[-1] == int(win.data_ptr()) and not F.verify(win, n, 7, F.salt(1, 3)).any()
    monkeypatch.delenv(F.LOCAL_ENV)
    assert F.local_frame_on() is False, "(213b) measured without gain: the default is the direct form again"
    monkeypatch.setenv(F.LOCAL_ENV, "1")
    assert F.local_frame_on() is True
