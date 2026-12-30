"""formhp-pf2b-runner-1108 S1g (part 3): the CROSS-PROCESS pieces of the stage runner over the real layers -- the stage hand-off on S-E5's flag
words (formhp_pfcpp.stream_wait_u32 / stream_write_u32 through formhp_devorder.DevOrderChain, desk/formhp-se5-fix-1108 @84410d997) and the
CUDA graph per (stage segment, micro-batch width).

HAND-OFF (one direction of one segment boundary; HandoffLayout = the receiver's inbox):
  sender  (its put stream):  WAIT its OWN credit word of slot k >= u - 1  (the receiver consumed the slot's previous use; the credit is written
                             into the WRITER's window -- the exchange's rule: nobody reads a remote window to learn it may write)
                             -> copy argument block + HC rows into the receiver's inbox slot (a BAR1 / P2P mapped view) -> WRITE arrive word = u
  receiver (DevOrderChain):  WAIT arrive word >= u -> LAND (the slot into the stage's input buffer) -> CREDIT = u into the sender's credit window
Neither host thread waits: both sides only queue (CUDA build); on the CPU the chain waits in the calling thread (tests).

GRAPHS: a stage's work for one micro-batch at the planned width is captured ONCE (after a warm-up) and replayed for every later micro-batch of
that width -- Python per micro-batch is then one copy into the static input + one replay (the plan's limit: <= 0.1 ms). A micro-batch of
another width (a pass's tail) runs eager: padding a recurrent (GDN) layer would change its state. The capture factory is injectable so the
cache logic is checked on the CPU; on the cards it is torch.cuda.CUDAGraph.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Dict, Hashable, Optional, Tuple

import torch

from flliper.srt import formhp_devorder as DO
from flliper.srt.formhp_pf2b_program import ARG_BYTES, HandoffLayout
from flliper.srt.layers.moe import formhp_pfcpp as _pf


def _kind(t: torch.Tensor) -> str:
    return "cuda" if t.is_cuda else "cpu"


#: formhp-pf2b-putkernel-1128 (325): a put's payload is assembled by KERNELS, not by same-device memory copies (1 = on; else the
#: slice assignments of before = cudaMemcpyAsync device -> device). Read per put (the runtime switch file: an A/B in one boot).
#: (328) DEFAULT OFF (the own trial feature without an effect is switched off). Lab 28.11. (werkzeug/probe_ce.py):
#: a copy inside the card parked behind a wait holds back nothing another stream queues later (0-1 ms). Device, Z1D88, one
#: boot: 31.8 s with it, 32.3 / 31.4 s without (124 801 tokens). The gate was the number of hardware queues (entrypoints/engine.py).
PUT_KERNEL_COPY_ENV = "FLLIPER_FORMHP_PF2B_PUT_KERNEL_COPY"
PUT_COPY_STATS = {"kernel": 0, "memcpy": 0}


def put_kernel_copy_on() -> bool:
    import os

    return str(os.environ.get(PUT_KERNEL_COPY_ENV, "0") or "0").strip().lower() in ("1", "true", "yes", "on")


def _put_copy(dst: torch.Tensor, src: torch.Tensor, kernel: bool) -> None:
    """``dst[...] = src`` of two byte tensors on ONE card. ``kernel``: an elementwise kernel writes it (``torch.add(src, 0, out=dst)``);
    else the slice assignment of before -- for two contiguous tensors of one card torch issues ``cudaMemcpyAsync(DeviceToDevice)``.

    formhp-pf2b-putkernel-1128 (325). Z1D86 (b18a329a01), chain g25u, the trace of (322) in 14 of 14 pieces and both orders of
    the hand-over: 'start 1249 | puts through at 14 60 77 164 666 859 1054 1249 | collects through at 47 63 79 652 846 1040 1236 1454',
    with FLLIPER_FORMHP_PF2B_COLLECT_BEHIND=4 'start 1049 | puts through at 2 41 45 166 312 656 852 1049 | collects ... 1047 1247' --
    the 5090's compute stream runs on at the millisecond the piece's LAST put is through, wherever that put stands; not the wait's kind
    (memop / kernel: (322)), not the relay's copy (the boot's first episode runs without it), not a shared stream or hardware queue
    ((317), (319)). What every put has: this function's copy of the block's 40 MiB inside the card. CUDA names "a memory copy between two
    addresses to the same device memory" among the calls between which commands of different streams do not run concurrently (implicit
    synchronisation). Whether that is the gate, the switch measures."""
    if kernel and dst.is_cuda and src.is_cuda and src.dtype == dst.dtype and src.shape == dst.shape:
        torch.add(src, 0, out=dst)
        PUT_COPY_STATS["kernel"] += 1
    else:
        dst.copy_(src)
        PUT_COPY_STATS["memcpy"] += 1


def _framed_payload(L: HandoffLayout, arg: bytes, hc: torch.Tensor, ids: Optional[torch.Tensor]) -> torch.Tensor:
    """[argument block | HC rows | ids] as one byte payload (the framed slot's content, formhp_pf2b_frame)."""
    dev = hc.device
    kc = put_kernel_copy_on()
    a = torch.zeros(ARG_BYTES, dtype=torch.uint8, device=dev)
    if isinstance(arg, torch.Tensor):      # S5a step 4: the block's argument bytes already ON the card (the 1Cat stage's Meta view: no pageable H2D in the queue path)
        _put_copy(a[: arg.numel()], arg.reshape(-1), kc)
    elif arg:
        from flliper.srt import formhp_blocking_sync as _bs     # (101) page-locked + non_blocking: no host wait behind the stream per put

        _raw = torch.frombuffer(bytearray(arg), dtype=torch.uint8)
        _put_copy(a[: len(arg)], _bs.h2d_small(_raw, dev) if _bs.pf2b_nosync("arg") else _raw.to(dev), kc)
    hb = torch.zeros(L.width * L.hc_row_bytes, dtype=torch.uint8, device=dev)
    h = hc.contiguous().view(torch.uint8).reshape(-1)
    _put_copy(hb[: h.numel()], h, kc)
    ib = torch.zeros(L.width * L.ids_row_bytes, dtype=torch.uint8, device=dev)
    if ids is not None and L.ids_row_bytes:
        i = ids.to(torch.int32).contiguous().view(torch.uint8).reshape(-1).to(dev)
        _put_copy(ib[: i.numel()], i, kc)
    return torch.cat([a, hb, ib])


class FlagHandoffSender:
    def __init__(self, layout: HandoffLayout, inbox: torch.Tensor, credit: torch.Tensor, *, stream: Any = None, timeout_s: float = 30.0,
                 frame_salt: int = 0, frame_stats: Any = None, episode: int = 0):
        """``inbox`` = the RECEIVER's inbox window as this process maps it (uint8), ``credit`` = this sender's own credit window (uint8;
        the receiver writes the consumed words into it at ``layout.consumed_flag(k)``). ``episode`` binds the framed round
        (formhp_pf2b_frame.frame_round: (episode << 32) | (seq + 1), review H2)."""
        self.L, self.inbox, self.credit, self.stream, self.timeout_s = layout, inbox, credit, stream, float(timeout_s)
        self.episode = int(episode)
        self.status = torch.zeros(2, dtype=torch.int32)
        self.frame_salt, self.frame_stats = int(frame_salt), frame_stats
        #: (301) the edge's block of pinned host memory when this episode's puts go through it (formhp_pf2b_relay.edge), None = the mapped slot
        self.relay: Optional[torch.Tensor] = None
        self.n_relay = 0
        #: True = a framed put is framed on this card and leaves as one copy of its engine (the receiver is a V100); None = formhp_pf2b_frame's switch
        self.local: Optional[bool] = None
        self._fence = torch.zeros(1, dtype=torch.int32, device=inbox.device)
        #: formhp-pf2b-end2-1109 O2 (A12.7): the credit waits this sender queued -- {word address: (Word, highest value waited for)} -- so
        #: ``release()`` can free a stage thread stuck behind one of them (the abort path of END2; a word is only ever raised)
        self._waits: Dict[int, Tuple[Any, int]] = {}

    def release(self) -> int:
        """formhp-pf2b-end2-1109 O2: write every queued credit wait's word from the host (``formhp_pfcpp.release_u32`` on the device's dedicated
        release stream, ``wait=False``) so a stream parked behind a credit that will never come runs on. Returns how many words were written."""
        waits, self._waits = self._waits, {}
        n = 0
        for _addr, (cw, v) in waits.items():
            stream = DO.release_stream(cw.view.device) if cw.view.is_cuda else None
            _pf.release_u32(cw.view, int(v), stream=stream, wait=False)
            n += 1
        return n

    def release_arrivals(self, value: int = 0x7FFFFFF0) -> list:
        """formhp-pf2b-end2-1109 R1 (host half, A12.6): write ``value`` into every ARRIVE word of the receiver's inbox this sender fills -- a receiver
        that queued waits for uses this sender will never post (the episode is aborted / cancelled) finds them satisfied, lands whatever the slot
        holds (a framed slot fails its round check by name; the results of an aborted pass are discarded) and ends. Words only rise: a fresh
        episode's regions start on zeros. ``formhp_pfcpp.release_u32`` on the device's dedicated release stream, ``wait=False`` -- never waits;
        returns the events (the caller syncs them before the region fence)."""
        evs = []
        for k in range(int(self.L.depth)):
            aw = DO.Word.of(self.inbox, self.L.arrive_flag(k))
            st = DO.release_stream(aw.view.device) if aw.view.is_cuda else None
            ev = _pf.release_u32(aw.view, int(value), stream=st, wait=False)
            if ev is not None:
                evs.append(ev)
        return evs

    def put(self, seq: int, arg: bytes, hc: torch.Tensor, ids: Optional[torch.Tensor] = None) -> None:
        L = self.L
        k, u = L.slot_of(seq), L.use_of(seq)
        if len(arg) > ARG_BYTES:
            raise ValueError(f"argument block of {len(arg)} B > {ARG_BYTES}")
        hb = hc.contiguous().view(torch.uint8).reshape(-1)
        if hb.numel() > L.width * L.hc_row_bytes:
            raise ValueError(f"HC rows of {hb.numel()} B exceed the slot ({L.width} x {L.hc_row_bytes} B)")
        # formhp-pf2b-streamorder-1122: a sender WITHOUT its own stream queues on the CALLER's current stream -- all three ops of a put (credit wait, payload
        # copy, arrive word). A NULL handle is not that stream: for the stream ops it is CUDA's legacy default stream, and the copy below ran on torch's
        # current stream. The host's forwards run under the scheduler's forward_stream, so its puts had the wait and the arrive word on stream 0 and the
        # payload on forward_stream, unordered (Z1B56 / Z1B57: state_in=BAD on every stage card, NaN from block 0).
        stream = self.stream if self.stream is not None else _caller_stream(self.inbox)
        sid = stream.cuda_stream if stream is not None else None
        cw = DO.Word.of(self.credit, L.consumed_flag(k))
        if u > 1:
            got = _pf.stream_wait_u32(cw.addr, u - 1, sid, device=cw.device, kind=_kind(self.credit), timeout_s=self.timeout_s,
                                      status_addr=self.status.data_ptr(), mode=str(getattr(self, "wait_mode", "auto") or "auto"))
            if got is None:
                raise RuntimeError("PF2B-LINK: the stream ops refused the credit wait")
            _wm = self.__dict__.setdefault("wait_modes", {})     # (322) how this sender's credit waits ran
            _wm[got[0]] = int(_wm.get(got[0], 0)) + 1
            if not self.inbox.is_cuda and int(self.status[0]) != 0:
                raise DO.DevOrderTimeout(f"PF2B-LINK: slot {k} use {u - 1} never consumed")
            old = self._waits.get(cw.addr)
            self._waits[cw.addr] = (cw, max(int(u - 1), old[1] if old is not None else 0))
        ctx = _stream_ctx(stream)
        if L.framed:
            from flliper.srt import formhp_pf2b_frame as _fr

            # formhp-pf2b-sendclock-1128 (303): where a framed put's time goes on THIS card's stream, when the stage asked for it (``send_marks``
            # on the stats object; three events a put, read at the stage's end -- nothing waits here). Z1D75 / Z1D77 28.11.: the 3080a's
            # 'its puts' 26-28 ms a block (the 3080b's, an unframed put into the 5090: 2 ms) whether the frame's stores went into v100a's
            # mapped window or into local memory + one copy into pinned host memory -- no line says which part of the put it is.
            _sm = getattr(self.frame_stats, "send_marks", None) if self.inbox.is_cuda else None
            _ev = []

            def _mark() -> None:
                if _sm is None or len(_sm) >= 4096:
                    return
                try:
                    e = torch.cuda.Event(enable_timing=True)
                    e.record(stream if stream is not None else torch.cuda.current_stream(self.inbox.device))
                    _ev.append(e)
                except Exception:  # noqa: BLE001 -- an instrument
                    pass

            _mark()
            with ctx:   # Fix A: framed payload (one kernel on the card), then the read-back fence on the same stream, THEN the arrive word
                rl = getattr(self, "relay", None)
                if rl is not None:
                    # formhp-pf2b-v100relay-1128 (301): into a V100 through the edge's block of pinned host memory -- framed on THIS card, one
                    # copy into the block (Z1D75 28.11.: the 3080a's puts into v100a's mapped window 27 ms a 40 MiB block, and that card is
                    # the chain's pace). The arrive word below is unchanged; the V100 copies the frame into its own slot and verifies it.
                    _fr.relay_send(rl[L.slot(k): L.slot(k) + L.slot_bytes], _framed_payload(L, arg, hc, ids).to(self.inbox.device),
                                   _fr.frame_round(self.episode, seq), self.frame_salt)
                    self.n_relay = int(getattr(self, "n_relay", 0)) + 1
                else:
                    snd = _fr.device_send if self.inbox.is_cuda else _fr.send
                    snd(self.inbox[L.slot(k): L.slot(k) + L.slot_bytes], _framed_payload(L, arg, hc, ids).to(self.inbox.device),
                        _fr.frame_round(self.episode, seq), self.frame_salt, stats=self.frame_stats, fence_word=self._fence,
                        **({"local": self.local} if self.inbox.is_cuda and getattr(self, "local", None) is not None else {}))
            _mark()
            aw = DO.Word.of(self.inbox, L.arrive_flag(k))
            if _pf.stream_write_u32(aw.addr, u, sid, device=aw.device, kind=_kind(self.inbox)) is None:
                raise RuntimeError("PF2B-LINK: the stream ops refused the arrive write")
            _mark()
            if _sm is not None and len(_ev) == 3:
                _sm.append(tuple(_ev))
            return
        with ctx:
            a = self.inbox[L.arg_off(k): L.arg_off(k) + ARG_BYTES]
            if arg:
                a[: len(arg)].copy_(torch.frombuffer(bytearray(arg), dtype=torch.uint8).to(a.device), non_blocking=True)
            self.inbox[L.hc_off(k): L.hc_off(k) + hb.numel()].copy_(hb, non_blocking=True)
            if ids is not None and L.ids_row_bytes:
                ib = ids.to(torch.int32).contiguous().view(torch.uint8).reshape(-1)
                if ib.numel() > L.width * L.ids_row_bytes:
                    raise ValueError(f"{ib.numel()} B of token ids exceed the slot ({L.width} x {L.ids_row_bytes} B)")
                self.inbox[L.ids_off(k): L.ids_off(k) + ib.numel()].copy_(ib.to(self.inbox.device), non_blocking=True)
        aw = DO.Word.of(self.inbox, L.arrive_flag(k))
        if _pf.stream_write_u32(aw.addr, u, sid, device=aw.device, kind=_kind(self.inbox)) is None:
            raise RuntimeError("PF2B-LINK: the stream ops refused the arrive write")


class FlagHandoffReceiver:
    def __init__(self, layout: HandoffLayout, inbox: torch.Tensor, sender_credit: torch.Tensor, chain: DO.DevOrderChain, *,
                 frame_salt: int = 0, frame_stats: Any = None, frame_deadline_s: float = 2.0, episode: int = 0):
        """``inbox`` = this stage's own inbox window (uint8), ``sender_credit`` = the sender's credit window as this process maps it;
        ``episode`` = the episode the framed rounds must carry (formhp_pf2b_frame.frame_round, review H2)."""
        self.L, self.inbox, self.credit, self.chain = layout, inbox, sender_credit, chain
        self.episode = int(episode)
        self.frame_salt, self.frame_stats, self.frame_deadline_s = int(frame_salt), frame_stats, float(frame_deadline_s)
        #: (300) the edge's relay block as seen through this link's route (formhp_pf2b_boot.BootWindows.relay_view), None = the mapped slot
        self.relay: Optional[torch.Tensor] = None
        self.n_relay = 0

    def release_frame(self) -> Any:
        """formhp-pf2b-framerelease-1124 (167): the episode ENDED -- write the failed status into a framed receiver's status word (device memory
        of the receiving card) so its receive kernel, queued behind an arrival the release satisfied, does not re-read a frame that is never sent.

        Z1C73 (4f3814cac5), a test abort before the pass's second piece, stages 5090 -> 3080b -> 3080a; (165) in the image
        (the END went out, both cards ran PASS-ABORT). 3080a, 10 s later: "the stage threads' waits were released 183 more time(s) until they
        ended (alive now: 1)", "STUCK-WAITS ... hand/2/r frame tiles=0 trailer_bad=22848 reread=22848 final_bad=19584 status=3 handoffs=1 ...
        hand k0 u1: wants 1 word=2147483632 released=1", "STOP ... stuck=1 stop=withheld". The wait had ended (the released word) -- and the
        kernel behind it found no frame of its round in the slot: 22 848 tiles, one warp each, every one re-read until ``CAP_CYCLES`` (~2 s), a
        few thousand warps at a time: 19 584 had given up after 10 s. The host waited 10 s for the STOP, the 3080 <-> 3080 way back then raised
        "table record 2174 not acked by every peer 10.0 s", the partner cards "did not take their lent layers back within 20.0 s", the server
        was gone -- as in Z1C59 / Z1C64 / Z1C66 / Z1C68.

        The kernel now reads this word: a tile whose trailer does not match begins no re-read when it is set, and a tile that re-reads leaves at
        frRecvTile's abort word (barlink's own hook, sampled every 1024 probes) -- also when the FIRST tile of a frame ran out its deadline (the
        frame has failed then, the other tiles need not wait their 2 s each). -> the copy's event (None: an unframed link / a host frame without a device status word)."""
        st = getattr(self.frame_stats, "status", None)
        if st is None or not getattr(st, "is_cuda", False):
            return None
        from flliper.srt import formhp_pf2b_frame as _fr

        return _pf.release_u32(st.view(torch.int32)[:1], int(_fr.FR_STATUS_VALUE), stream=DO.release_stream(st.device), wait=False)

    def release_credits(self, value: int = 0x7FFFFFF0) -> list:
        """formhp-pf2b-passfail-1125 (166d): this receiver will take nothing more (its stage's pass FAILED) -- write ``value`` into every
        CREDIT word it owes its sender, so the card in front does not stand in a credit wait for a take that never comes. The mirror of
        :meth:`FlagHandoffSender.release_arrivals` (words only rise; a fresh episode's regions start on zeros); the sender's later puts land
        in slots nobody reads -- the pass is lost and ends by the host's abort. Z1C79: 3080a (the last stage) failed, 3080b in
        front of it waited for its credits and never sent its state home, the host hung in _state_home. Never waits; -> the events."""
        evs = []
        for k in range(int(self.L.depth)):
            cw = DO.Word.of(self.credit, self.L.consumed_flag(k))
            st = DO.release_stream(cw.view.device) if cw.view.is_cuda else None
            ev = _pf.release_u32(cw.view, int(value), stream=st, wait=False)
            if ev is not None:
                evs.append(ev)
        return evs

    def take(self, seq: int, rows: int, out_hc: torch.Tensor, out_arg: Optional[torch.Tensor] = None,
             out_ids: Optional[torch.Tensor] = None) -> Any:
        """Queue: WAIT arrive >= u -> copy the slot's HC rows (and argument block) into ``out_hc`` / ``out_arg`` -> CREDIT u."""
        L = self.L
        k, u = L.slot_of(seq), L.use_of(seq)
        nb = int(rows) * L.hc_row_bytes

        def land_framed() -> None:
            # Fix A: verify every tile, re-read the rejected ones until they match (V1: verified with torch on this card -- one host read
            # of the bad count per hand-off on the STAGE's process; the device kernel is barlink's frRecvTile), then split the payload
            from flliper.srt import formhp_pf2b_frame as _fr

            buf = torch.empty(-(-L.payload_bytes // 16) * 16, dtype=torch.uint8, device=self.inbox.device)
            win = self.inbox[L.slot(k): L.slot(k) + L.slot_bytes]
            rl = getattr(self, "relay", None)
            if rl is not None:
                # formhp-pf2b-v100relay-1128 (300): the sender (a V100) framed on its own card and copied the frame into the edge's block of
                # pinned host memory -- 140-147 ms a 40 MiB block go into the mapped slot from a V100, 4-12 ms into host memory. This copy
                # (same stream, behind the arrival wait) puts the frame where the sender's stores would have put it: this card's OWN slot. The
                # check below is unchanged and still the link's safety: a frame of another round or a torn tile is rejected and re-read.
                # Both ends hold the block or neither does (formhp_pf2b_relay.open_collective: the boot's vote).
                nfr = min(int(_fr.framed_bytes(L.payload_bytes)), int(L.slot_bytes))
                _rm = getattr(self.frame_stats, "relay_marks", None) if self.inbox.is_cuda else None
                _r0 = None
                if _rm is not None and len(_rm) < 4096:      # (303) the copy out of the block: its own two events, like (210)'s
                    try:
                        _r0 = torch.cuda.Event(enable_timing=True)
                        _r0.record(torch.cuda.current_stream(self.inbox.device))
                    except Exception:  # noqa: BLE001 -- an instrument
                        _r0 = None
                win[:nfr].copy_(rl[L.slot(k): L.slot(k) + nfr], non_blocking=True)
                if _r0 is not None:
                    try:
                        _r1 = torch.cuda.Event(enable_timing=True)
                        _r1.record(torch.cuda.current_stream(self.inbox.device))
                        _rm.append((_r0, _r1))
                    except Exception:  # noqa: BLE001
                        pass
                self.n_relay = int(getattr(self, "n_relay", 0)) + 1
            if self.inbox.is_cuda:
                # ON THE CARD: one kernel (barlink frRecvTile on the rejected tiles), counters + status in device memory -- no host read here;
                # the stage reads them once per pass (DeviceFrameStats.check) and ends the episode NAMED if a tile never matched
                # formhp-pf2b-framerecv-1125 (210): the receive kernel's own time on this stream, when the stage asked for it (``marks`` on
                # the stats object; two events a hand-off, read at the stage's end -- nothing waits here)
                marks = getattr(self.frame_stats, "marks", None)
                e0 = None
                if marks is not None:
                    try:
                        e0 = torch.cuda.Event(enable_timing=True)
                        e0.record(torch.cuda.current_stream(self.inbox.device))
                    except Exception:  # noqa: BLE001 -- an instrument
                        e0 = None
                _fr.device_receive(win, L.payload_bytes, _fr.frame_round(self.episode, seq), self.frame_salt, buf, self.frame_stats)
                if e0 is not None:
                    try:
                        e1 = torch.cuda.Event(enable_timing=True)
                        e1.record(torch.cuda.current_stream(self.inbox.device))
                        marks.append((e0, e1))
                    except Exception:  # noqa: BLE001
                        pass
            else:
                left = _fr.receive(win, L.payload_bytes, _fr.frame_round(self.episode, seq), self.frame_salt, buf, stats=self.frame_stats,
                                   deadline_s=self.frame_deadline_s)
                if left:
                    raise RuntimeError(f"PF2B-LINK: {left} tile(s) of hand-off {seq} still wrong after the re-reads (Fix A deadline)")
            if out_arg is not None:
                out_arg.copy_(buf[:ARG_BYTES])
            out_hc.view(torch.uint8).reshape(-1)[:nb].copy_(buf[ARG_BYTES: ARG_BYTES + nb])
            if out_ids is not None and L.ids_row_bytes:
                o = ARG_BYTES + L.width * L.hc_row_bytes
                ni = int(rows) * L.ids_row_bytes
                out_ids.view(torch.uint8).reshape(-1)[:ni].copy_(buf[o: o + ni])

        def land() -> None:
            out_hc.view(torch.uint8).reshape(-1)[:nb].copy_(self.inbox[L.hc_off(k): L.hc_off(k) + nb], non_blocking=True)
            if out_arg is not None:
                out_arg.copy_(self.inbox[L.arg_off(k): L.arg_off(k) + ARG_BYTES], non_blocking=True)
            if out_ids is not None and L.ids_row_bytes:
                ni = int(rows) * L.ids_row_bytes
                out_ids.view(torch.uint8).reshape(-1)[:ni].copy_(self.inbox[L.ids_off(k): L.ids_off(k) + ni], non_blocking=True)

        # formhp-pf2b-takeorder-1124 (108): the chain's stream writes ``out_hc`` / ``out_ids`` -- memory the CALLER allocated on ITS stream. Nothing told
        # the chain when the caller's stream is done with what lay in that memory BEFORE: the caller reads a landed buffer (apply_home, a stage's first
        # layer), drops it, and the allocator hands the same block to the next take's buffer -- on the caller's stream that is in order, on the chain's
        # stream the next land can run first and overwrite what the caller has not read yet. As long as the caller's thread waited for its card between
        # two takes (a pageable copy, a card read) at most one such buffer was in flight and the order held by accident. Z1C26 (88199adb6f),
        # the step that took those waits off the 5090's thread ("cache,h2d,arg", host side): the episode ran (tok_s 2430) and the request's next pass
        # on today's path found "[nan-guard] FIRST non-finite mlp_in at layer 31: some of 31784960 elements" -- the K/V the 3080b had sent home for
        # its first QSA layer, applied from a buffer the next block's land had already written into; the same in Z1C23. So: before the land is
        # queued, the chain's stream waits for everything the consuming stream has queued so far (DevOrderChain.depends_on: one wait_stream, no host
        # wait) -- the previous reader of whatever memory this take lands into is among it.
        try:
            if out_hc.is_cuda and getattr(self.chain, "cuda", False):
                self.chain.depends_on(torch.cuda.current_stream(out_hc.device))
        except Exception:  # noqa: BLE001 -- a CPU build / a foreign chain: the order of before
            pass
        ln = self.chain.link(DO.Word.of(self.inbox, L.arrive_flag(k)), u, land=land_framed if L.framed else land,
                             credit=(DO.Word.of(self.credit, L.consumed_flag(k)), u), label=f"hand k{k} u{u}")
        if ln is None:
            raise RuntimeError("PF2B-LINK: the stream ops refused the hand-off link")
        return ln


def _caller_stream(window: torch.Tensor) -> Any:
    """The caller's CURRENT stream on the device of ``window`` (None for a host window: the CPU build waits on the calling thread)."""
    return torch.cuda.current_stream(window.device) if window.is_cuda else None


def _stream_ctx(stream: Any) -> Any:
    return torch.cuda.stream(stream) if stream is not None else _Null()


class _Null:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


# ---------------------------------------------------------------------------------------------------------------------------------------------
# graphs per (segment, width)
# ---------------------------------------------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _Captured:
    replay: Callable[[], None]
    static_in: torch.Tensor
    static_out: Any


def cuda_capture(fn: Callable[[torch.Tensor], Any], static_in: torch.Tensor, warmup: int = 2) -> _Captured:
    """torch.cuda.CUDAGraph capture of ``fn(static_in)`` after ``warmup`` eager runs on a side stream."""
    s = torch.cuda.Stream(device=static_in.device)
    s.wait_stream(torch.cuda.current_stream(static_in.device))
    with torch.cuda.stream(s):
        for _ in range(int(warmup)):
            fn(static_in)
    torch.cuda.current_stream(static_in.device).wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn(static_in)
    return _Captured(replay=g.replay, static_in=static_in, static_out=out)


class StageGraphs:
    """One captured graph per (key, width): ``run(key, x, fn)`` replays when ``x`` has the planned width (first call: capture), else eager."""

    def __init__(self, width: int, *, capture: Optional[Callable[..., _Captured]] = None, enabled: bool = True):
        self.width = int(width)
        self.capture = capture or cuda_capture
        self.enabled = bool(enabled)
        self.graphs: Dict[Tuple[Hashable, int], _Captured] = {}
        self.stats = {"captured": 0, "replayed": 0, "eager": 0}

    def run(self, key: Hashable, x: torch.Tensor, fn: Callable[[torch.Tensor], Any], *, prime: Optional[Callable[[], None]] = None,
            refresh: Optional[Callable[[], None]] = None) -> Any:
        """``prime()`` before a capture points the static metadata at a SCRATCH slot (warm-up and capture execute the layers: a stateful layer --
        GDN state, KV cells -- must not write a real request's state then); ``refresh()`` after it points them back at the real block."""
        if not self.enabled or x.shape[0] != self.width or (not x.is_cuda and self.capture is cuda_capture):
            self.stats["eager"] += 1
            return fn(x)
        k = (key, self.width)
        g = self.graphs.get(k)
        if g is None:
            if prime is not None:
                prime()
            g = self.capture(fn, x.clone())
            self.graphs[k] = g
            self.stats["captured"] += 1
            if refresh is not None:
                refresh()
        g.static_in.copy_(x)
        g.replay()
        self.stats["replayed"] += 1
        return g.static_out
