"""formhp-pf2b-v100relay-1128 (300): a V100's hand-off through pinned host memory -- both ends of an edge give the same answer at every episode
(formhp_pf2b_relay.edge), the receiver's check is the unchanged one, the sender frames on its card and never stores into the mapped slot."""
import inspect
import os
import types

import pytest
import torch

from flliper.srt import formhp_pf2b_relay as RL


class _Blk:
    """A shared block without CUDA: a file mapped like PinnedBlock does; ``pinned`` as the class says."""

    pinned_ok = True

    def __init__(self, nbytes, shm_path=None):
        import mmap

        fd = os.open(shm_path, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.ftruncate(fd, int(nbytes))
            self.mm = mmap.mmap(fd, int(nbytes))
        finally:
            os.close(fd)
        self.t = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.pinned = bool(type(self).pinned_ok)

    @classmethod
    def attach(cls, shm_path, nbytes):
        import mmap

        self = cls.__new__(cls)
        fd = os.open(shm_path, os.O_RDWR)
        try:
            if os.fstat(fd).st_size < int(nbytes):
                raise RuntimeError("not at its size yet")
            self.mm = mmap.mmap(fd, int(nbytes))
        finally:
            os.close(fd)
        self.t = torch.frombuffer(self.mm, dtype=torch.uint8)
        self.pinned = bool(cls.pinned_ok)
        return self

    def release(self):
        self.t = None


class _NoPin(_Blk):
    pinned_ok = False


@pytest.fixture()
def shm(tmp_path, monkeypatch):
    monkeypatch.setenv(RL.DIR_ENV, str(tmp_path))
    monkeypatch.setenv(RL.ENV, "1")                                     # (p2p-rest-1228: off by default)
    RL._BLOCKS.clear()
    RL._SAID.clear()
    yield tmp_path
    RL._BLOCKS.clear()
    RL._SAID.clear()


def _two_ends(E, snd_cls=_Blk, rcv_cls=_Blk, can=True, order="sr"):
    """Both ends' ARM of episode E (two processes in the device run: here the block cache is emptied between them so that each opens its own
    mapping). -> (the sender's answer, the receiver's answer)."""
    out = {}
    for who in order:
        RL._BLOCKS.clear()
        if who == "s":
            out["s"] = RL.edge("hand", 4, 1, 2, 8192, "src", E, can=can, block_cls=snd_cls, need_pinned=True)
        else:
            out["r"] = RL.edge("hand", 4, 1, 2, 8192, "dst", E, block_cls=rcv_cls, need_pinned=True)
    return out["s"], out["r"]


def test_300_the_host_writes_its_switch_at_boot_and_sweeps_older_relay_files(shm, monkeypatch):
    (shm / "flliper-pf2b-relay-hand-4-1-2-8192.bin").write_bytes(b"x" * 16)
    (shm / "flliper-pf2b-relay-hand-4-1-2-8192.bin.src").write_text("1")
    (shm / "other-file").write_text("stays")
    assert not RL.decided()
    ln = RL.host_boot()
    assert RL.decided() and "host switch ON" in ln and "2 older relay file(s) removed" in ln
    assert sorted(os.listdir(shm)) == ["flliper-pf2b-relay.on", "other-file"]
    monkeypatch.setenv(RL.ENV, "0")
    assert "host switch OFF" in RL.host_boot() and not RL.decided()


def test_300_first_episode_the_mapped_slot_from_the_second_on_the_block_on_both_ends(shm):
    RL.host_boot()
    for order in ("sr", "rs"):
        for n in os.listdir(shm):
            if n != "flliper-pf2b-relay.on":
                os.unlink(shm / n)
        s, r = _two_ends(1, order=order)
        assert s is None and r is None                                   # both became ready IN episode 1: not yet
        s, r = _two_ends(2, order=order)
        assert s is not None and r is not None and int(s.numel()) == int(r.numel()) == 8192
        s[100:104].copy_(torch.tensor([1, 2, 3, 4], dtype=torch.uint8))
        assert r[100:104].tolist() == [1, 2, 3, 4]                       # ONE set of pages behind the two mappings
        s, r = _two_ends(7, order=order)
        assert s is not None and r is not None


def test_300_an_end_that_joins_later_moves_the_first_block_episode_for_both(shm):
    RL.host_boot()
    RL._BLOCKS.clear()
    assert RL.edge("hand", 4, 1, 2, 8192, "src", 1, block_cls=_Blk, need_pinned=True) is None        # only the sender in episode 1
    RL._BLOCKS.clear()
    assert RL.edge("hand", 4, 1, 2, 8192, "src", 2, block_cls=_Blk, need_pinned=True) is None        # still alone
    s, r = _two_ends(3)
    assert s is None and r is None                                       # the receiver became ready in 3
    s, r = _two_ends(4)
    assert s is not None and r is not None


def test_300_without_the_switch_or_without_a_locked_block_no_end_ever_relays(shm, monkeypatch):
    for E in (1, 2, 3):                                                  # no host boot: no switch file
        assert _two_ends(E) == (None, None)
    monkeypatch.setenv(RL.ENV, "0")
    RL.host_boot()
    for E in (1, 2, 3):
        assert _two_ends(E) == (None, None)
    monkeypatch.setenv(RL.ENV, "1")
    RL.host_boot()
    for E in (1, 2, 3):                                                  # the receiver cannot lock its pages: it leaves no mark
        assert _two_ends(E, rcv_cls=_NoPin) == (None, None)
    assert not os.path.exists(RL.mark_path(RL.block_path("hand", 4, 1, 2, 8192), "dst"))
    RL.host_boot()
    for E in (1, 2, 3):                                                  # the sender has no image buffer: it leaves no mark
        assert _two_ends(E, can=False) == (None, None)
    assert RL.edge("hand", 4, 1, 2, 8192, "src", 0, block_cls=_Blk) is None and RL.edge("hand", 4, 1, 2, 8192, "x", 3, block_cls=_Blk) is None


def test_300_an_end_that_has_to_relay_and_cannot_refuses_by_name_never_the_mapped_slot(shm):
    RL.host_boot()
    _two_ends(1)
    RL._BLOCKS.clear()
    with pytest.raises(RL.RelayBroken, match="lacks its part of the relay"):
        RL.edge("hand", 4, 1, 2, 8192, "src", 2, can=False, block_cls=_Blk, need_pinned=True)
    RL._BLOCKS.clear()
    with pytest.raises(RL.RelayBroken, match="cannot open the block"):
        RL.edge("hand", 4, 1, 2, 8192, "dst", 2, block_cls=_NoPin, need_pinned=True)


def test_300_marks_of_an_earlier_server_make_both_ends_relay_alike(shm):
    """A server that restarted where the host's sweep did not reach (it always does in one container): the marks say 'ready' -- then BOTH ends
    open the block on demand and relay; no end falls back alone."""
    RL.host_boot()
    _two_ends(1)
    _two_ends(2)
    RL._BLOCKS.clear()                                                   # 'new processes': nothing open, the files and marks are there
    s, r = _two_ends(1)                                                  # their first episode is numbered 1 again: marks 1 are not < 1
    assert s is None and r is None
    s, r = _two_ends(2)
    assert s is not None and r is not None


def test_300_the_receiver_takes_the_frame_out_of_the_block_and_checks_it_as_before():
    from flliper.srt import formhp_pf2b_frame as FR
    from flliper.srt import formhp_pf2b_link as LK

    src = inspect.getsource(LK.FlagHandoffReceiver.take)
    assert src.index("rl = getattr(self, \"relay\", None)") < src.index("if self.inbox.is_cuda:")      # in front of BOTH receive forms
    assert "win[:nfr].copy_(rl[L.slot(k): L.slot(k) + nfr], non_blocking=True)" in src
    n = 4096
    pay = (torch.arange(n, dtype=torch.int64) % 251).to(torch.uint8)
    fb = FR.framed_bytes(n)
    block = torch.zeros(fb + 64, dtype=torch.uint8)                      # the relay block (host memory)
    slot = torch.zeros(fb + 64, dtype=torch.uint8)                       # the receiver's own slot
    FR.send(block[:fb], pay, 7, 3)                                       # the sender's frame lands in the BLOCK only
    out = torch.zeros(-(-n // 16) * 16, dtype=torch.uint8)
    assert FR.receive(slot[:fb], n, 7, 3, out, deadline_s=0.05)          # the slot alone holds no frame of round 7
    slot[:fb].copy_(block[:fb])                                          # what the receiver's relay copy does
    out.zero_()
    assert not FR.receive(slot[:fb], n, 7, 3, out, deadline_s=0.5) and torch.equal(out[:n], pay)
    out.zero_()
    assert FR.receive(slot[:fb], n, 8, 3, out, deadline_s=0.05)          # the frame of round 7 is no answer to a take of round 8


def test_300_the_v100_sender_frames_on_its_card_and_copies_into_the_block_no_store_into_the_peer_slot():
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    src = inspect.getsource(C1.CudaOps.frame_send)
    part = src[src.index("if relay is not None:"): src.index("local = img is not None")]
    assert "ctypes.c_uint64(img.data_ptr())" in part and "relay[:fb].copy_(img[:fb], non_blocking=True)" in part and "return" in part
    assert "dst" not in part.split("raise StageRefused")[1]              # behind the size check the relay form never touches the mapped slot
    snd = inspect.getsource(C1.V100Stage._send)
    assert snd.index("relay=_rl[base + L.slot(k): base + L.slot(k) + L.slot_bytes]") < snd.index("ops.write_u32(dst, base + L.arrive_flag(k), u)")
    ask = inspect.getsource(C1.V100Stage._relay_block)
    assert "\"src\", int(sp.episode), can=can" in ask and "raise StageRefused(str(exc)) from None" in ask
    assert "in (\"\", \"v100\")" in ask and "nb < int(L.slot_bytes)" in ask      # only into a Marlin card, never over the boot capture's view
    assert C1.block_clock_line.__defaults__[-1] == 0                     # the clock line counts the relay sends


def test_300_the_marlin_receiver_asks_with_the_same_edge_and_refuses_by_name():
    from flliper.srt import formhp_pf2b_stagesvc as SV

    src = inspect.getsource(SV.StageWire.receiver)
    assert "_card_of_rank(int(src)).startswith(\"v100\") and not _card_of_rank(int(self.me)).startswith(\"v100\")" in src
    assert "_rl.edge(\"hand\", int(src), int(self.me), int(li), int(rt.nbytes), \"dst\"," in src
    assert "raise StageServiceError(str(exc)) from None" in src


# ---- (301) the other direction: a Marlin card sends INTO a V100 through the block ---------------------------------------------------------


def test_301_relay_send_frames_where_the_payload_lies_and_the_frame_verifies_out_of_the_block():
    from flliper.srt import formhp_pf2b_frame as FR

    for n in (4096, 4090):                                               # the second is not a multiple of the packet: padded like the direct send
        pay = (torch.arange(n, dtype=torch.int64) % 249).to(torch.uint8)
        block = torch.zeros(FR.framed_bytes(n) + 128, dtype=torch.uint8)
        fb = FR.relay_send(block, pay, 11, 5)
        assert fb == FR.framed_bytes(n)
        slot = torch.zeros(fb, dtype=torch.uint8)
        slot.copy_(block[:fb])                                           # the receiver's copy into its own slot
        out = torch.zeros(-(-n // 16) * 16, dtype=torch.uint8)
        assert not FR.receive(slot, n, 11, 5, out, deadline_s=0.5) and torch.equal(out[:n], pay)
        direct = torch.zeros(fb, dtype=torch.uint8)
        FR.send(direct, pay, 11, 5)
        assert torch.equal(direct, block[:fb])                           # byte for byte the frame the direct send writes into the slot
    with pytest.raises(ValueError, match="smaller than the frame"):
        FR.relay_send(torch.zeros(64, dtype=torch.uint8), torch.zeros(4096, dtype=torch.uint8), 1, 1)


def test_301_the_marlin_sender_puts_through_the_block_and_the_v100_takes_out_of_it():
    from flliper.srt import formhp_pf2b_compute_1cat as C1
    from flliper.srt import formhp_pf2b_exec as EX
    from flliper.srt import formhp_pf2b_link as LK
    from flliper.srt import formhp_pf2b_stagesvc as SV

    put = inspect.getsource(LK.FlagHandoffSender.put)
    a, b = put.index("rl = getattr(self, \"relay\", None)"), put.index("aw = DO.Word.of(self.inbox, L.arrive_flag(k))")
    assert a < b                                                         # payload first (block or slot), THEN the arrive word, as before
    part = put[a: put.index("snd = _fr.device_send if self.inbox.is_cuda else _fr.send")]
    assert "_fr.relay_send(rl[L.slot(k): L.slot(k) + L.slot_bytes]" in part and "self.inbox[" not in part.split("_fr.relay_send(")[1].split(",")[0]
    snd = inspect.getsource(SV.StageWire.sender)
    assert "_card_of_rank(int(dst)).startswith(\"v100\") and not _card_of_rank(int(self.me)).startswith(\"v100\")" in snd
    assert "_rl.edge(\"hand\", int(self.me), int(dst), int(li), int(rt.nbytes), \"src\"," in snd and "raise StageServiceError(str(exc)) from None" in snd
    host = inspect.getsource(EX)
    i = host.index("# formhp-pf2b-v100relay-1128 (301): the 5090's hand-over into a V100")
    assert "_rl.is_v100_rank(int(dst))" in host[i: i + 900] and "\"src\"," in host[i: i + 900]
    take = inspect.getsource(C1.V100Stage._take)
    c, d = take.index("_rin = getattr(self, \"_in_relay\", None)"), take.index("ops.frame_recv(win[L.slot(k): L.slot(k) + L.slot_bytes]")
    assert take.index("ops.wait_u32(win, L.arrive_flag(k), u)") < c < d  # behind the arrival wait, in front of the unchanged check
    assert "win[L.slot(k): L.slot(k) + _nf].copy_(_rin[L.slot(k): L.slot(k) + _nf], non_blocking=True)" in take
    ask = inspect.getsource(C1.V100Stage._relay_block_in)
    assert "\"dst\", int(sp.episode))" in ask and "in (\"\", \"v100\")" in ask and "\"credit\" not in ref" in ask
    assert "{\"route\": [str(kind), int(src), int(dst), int(li)], \"side\": \"dst\"}" in ask          # the ROUTE's size, as the sender names it
    assert RL.is_v100_rank(-7) is False and isinstance(RL.card_of_rank(0), str)


def test_301_both_directions_of_a_chain_agree_edge_by_edge(shm):
    """5090 -> v100b -> 3080a -> v100a -> 3080b: four framed edges with a V100 end, eight ends -- each edge's two ends alone decide for it."""
    RL.host_boot()
    edges = [(0, 4, 1), (4, 1, 2), (1, 3, 3), (3, 2, 4)]

    def arm(E, skip=()):
        got = {}
        for src, dst, li in edges:
            for role in ("src", "dst"):
                if (src, dst, role) in skip:
                    continue
                RL._BLOCKS.clear()
                got[(src, dst, role)] = RL.edge("hand", src, dst, li, 4096, role, E, block_cls=_Blk, need_pinned=True)
        return got

    g = arm(1, skip={(1, 3, "dst")})                                     # v100a's inbox end is not there in episode 1
    assert all(v is None for v in g.values())
    g = arm(2)
    assert all(g[(s, d, r)] is not None for s, d, _l in edges if (s, d) != (1, 3) for r in ("src", "dst"))
    assert g[(1, 3, "src")] is None and g[(1, 3, "dst")] is None        # that edge: ready since 2 -> from 3 on, on BOTH ends
    g = arm(3)
    assert all(v is not None for v in g.values())


# ---- (302) the V100's wide kernels read the abort word's copy on the card, one thread latches it ------------------------------------------


def test_302_one_thread_latches_the_host_abort_word_and_the_wide_kernels_read_the_copy():
    from flliper.srt import formhp_pf2b_compute_1cat as C1

    src = C1.GATED_SRC
    assert "void v100st_latch_k(int *abort_d, const int *abort_w)" in src and "*abort_d = *(volatile const int *)abort_w;" in src
    ops = C1.CudaOps.__new__(C1.CudaOps)
    calls = []
    ops.counts = {"waits": 0, "writes": 0, "fences": 0, "copies": 0, "frame_sends": 0}
    ops.status = torch.zeros(1, dtype=torch.int32)
    ops.abort_d = torch.zeros(1, dtype=torch.int32)
    ops.abort_dptr = 0xABCD0000
    ops._launch = lambda nm, args, grid=1, block=32: calls.append((nm, [int(a.value) for a in args], grid, block))
    g = ops._gate_wide()
    assert calls == [("v100st_latch_k", [ops.abort_d.data_ptr(), 0xABCD0000], 1, 1)]          # ONE thread reads the host word
    assert [int(x.value) for x in g] == [ops.status.data_ptr(), ops.abort_d.data_ptr()]       # the wide kernel gets device memory only
    assert [int(x.value) for x in ops._gate()] == [ops.status.data_ptr(), 0xABCD0000]         # the single-thread kernels keep the live word
    calls.clear()
    ops.copy(torch.zeros(64, dtype=torch.uint8), torch.ones(64, dtype=torch.uint8))
    assert [c[0] for c in calls] == ["v100st_latch_k", "v100st_copy_k"] and calls[1][1][-1] == ops.abort_d.data_ptr()
    body = inspect.getsource(C1.CudaOps.frame_send)
    assert body.count("+ self._gate_wide(),") == 2 and "+ self._gate()," not in body           # both framed forms
    for nm in ("wait_u32", "write_u32"):
        assert "self._gate())" in inspect.getsource(getattr(C1.CudaOps, nm))                    # the arrive word never follows a raised abort
    assert "\"v100st_latch_k\")" in inspect.getsource(C1.CudaOps.__init__)


# ---- (303) where a framed put's time goes --------------------------------------------------------------------------------------------------


class _Ev:
    def __init__(self, t, done=True):
        self.t, self.done = float(t), bool(done)

    def query(self):
        return self.done

    def elapsed_time(self, other):
        return other.t - self.t


def test_303_the_frame_line_says_where_a_framed_put_and_the_relay_copy_spend_their_time():
    from flliper.srt import formhp_pf2b_link as LK
    from flliper.srt import formhp_pf2b_stagesvc as SV

    assert SV.send_clock_text(None, None) == "" and SV.send_clock_text([], []) == ""
    sm = [(_Ev(0), _Ev(20), _Ev(21)), (_Ev(100), _Ev(124), _Ev(124.5)), (_Ev(200), _Ev(222, done=False), _Ev(223))]
    rm = [(_Ev(0), _Ev(2)), (_Ev(10), _Ev(14))]
    txt = SV.send_clock_text(sm, rm)
    assert "send_ms a put: payload (frame + copy, behind the credit wait) mean 22.0 max 24.0 | arrive word mean 0.8 max 1.0 (n=2;" in txt
    assert "relay_copy_ms a hand-off: mean 3.0 max 4.0 (n=2;" in txt                  # the put whose event is not through is left out
    assert SV.send_clock_text([("x",)], [("y",)]) == ""                                # an instrument never raises
    put = inspect.getsource(LK.FlagHandoffSender.put)
    a = put.index("stream_wait_u32(cw.addr, u - 1, sid")
    marks = [i for i in range(len(put)) if put.startswith("            _mark()\n", i)]
    assert len(marks) == 3 and a < marks[0]                                            # behind the credit wait: reached, payload, arrive word
    assert marks[0] < put.index("_fr.relay_send(") < marks[1] < put.index("stream_write_u32(aw.addr") < marks[2]
    take = inspect.getsource(LK.FlagHandoffReceiver.take)
    assert take.index("_r0.record(") < take.index("win[:nfr].copy_(rl[") < take.index("_rm.append((_r0, _r1))")
    wire = inspect.getsource(SV.StageWire.sender) + inspect.getsource(SV.StageWire.receiver)
    assert "snd.frame_stats.send_marks = []" in wire and "rcv.frame_stats.relay_marks = []" in wire
