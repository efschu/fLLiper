"""formhp-pf2b-runner-1108 S1g (part 6): an episode over SEVERAL SCHEDULER PASSES.

A long prefill reaches the model as a sequence of scheduler passes (chunks); the stage pipeline stays up across them: one episode = one place
swap, one set of mirrors, one set of links, the GDN state / episode KV cells of a stage's layers stay on its card from pass to pass. Every TP
rank runs the same scheduler batch per pass, so every rank derives the SAME argument blocks of the pass from its own batch (no rank reads another
rank's memory to learn what comes): ``EpisodePasses.pass_blocks`` numbers the micro-batches episode-wide (``seq`` -- the hand-off rings' use
counter source), the passes (``pass_no``), the requests (``ReqSeg.req`` = the request's ORDINAL in the episode = its state slot on a stage),
and marks the last micro-batch of the pass / of the episode. The argument block in a hand-off slot then serves the V100 stage (a peer process
without a scheduler) and as a check.

INPUT and OUTPUT. A first segment that is not on the host gets the embedded rows from the host over an INPUT link (the host is a stage with an
empty layer range); a last segment that is not on the host sends back only the LOGIT rows -- the last row of every request whose prefill
completes in this pass -- over an OUTPUT link (``logit_rows``); nothing else of an intermediate pass returns. A pass's host forward only QUEUES
its part and returns; only the episode's last pass waits (on the device) for the output rows, the state and KV write-back.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Any, Dict, List, Optional, Sequence, Tuple

from flliper.srt.formhp_pf2b_program import ARG_MAX_REQS, F_LAST_OF_EPISODE, F_LAST_OF_PASS, ArgBlock, ReqSeg, micro_batch_blocks


#: QSA compress ratio: every extend prefix on a multiple of it (qsa_check_prefix_grain, K11)
QSA_GRAIN = 4
#: pf2b-prefill-pf2b-1111 part 4c (U2 contract §3): pad the last micro-batch of every pass to the full width with a scratch segment (req = -1),
#: so the V100 stage only ever sees (W, n <= R+1) forms -- captured once and kept warm, never a new tail width per pass. The scratch rows compute
#: but write nothing home (every write-back skips req < 0). 0 = the old tail widths (a new V100 capture per unseen width).
PAD_LAST_ENV = "FLLIPER_FORMHP_PF2B_PAD_LAST"


def pad_last_on() -> bool:
    return str(os.environ.get(PAD_LAST_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _pad_block(b: ArgBlock, width: int) -> ArgBlock:
    """Append a scratch segment to fill the block to ``width`` (the scratch is LAST, so the real rows stay the prefix -- the peer's KV_OUT sends
    that prefix). No-op when already full or the segment table is full (ARG_MAX_REQS). The scratch pos0 = 0 keeps the QSA grain alignment."""
    pad = int(width) - int(b.rows)
    if pad <= 0 or len(b.segs) >= ARG_MAX_REQS:
        return b
    return dataclasses.replace(b, rows=int(width), segs=tuple(b.segs) + (ReqSeg(req=-1, start=int(b.rows), length=pad, prefix=0, pos0=0),))


class EpisodeFull(RuntimeError):
    """A pass names more requests than the episode's mirrors hold state slots for: the scheduler ends the episode before admitting more."""


@dataclasses.dataclass(frozen=True)
class PassReq:
    rid: str
    rows: int                 # rows of this request in this pass
    prefix: int               # tokens before this pass (cached + earlier passes)
    finishes: bool = False    # the request's prefill completes in this pass -> its last row is a logit row


@dataclasses.dataclass
class PassBlocks:
    pass_no: int
    blocks: List[ArgBlock]
    logit_rows: Dict[int, List[Tuple[int, int]]]   # seq -> [(request ordinal, row inside the micro-batch)]
    last: bool

    def out_select(self, blk: ArgBlock) -> List[int]:
        return [r for _o, r in self.logit_rows.get(blk.seq, [])]

    def in_rows(self, blk: ArgBlock) -> int:
        return len(self.logit_rows.get(blk.seq, []))


class EpisodePasses:
    def __init__(self, width: int, n_layers: int, *, episode: int = 0, max_reqs: int = ARG_MAX_REQS, grain: int = QSA_GRAIN):
        self.width, self.n_layers, self.episode, self.grain = int(width), int(n_layers), int(episode), int(grain)
        self.max_reqs = min(int(max_reqs), ARG_MAX_REQS)
        self.ordinal: Dict[str, int] = {}
        self.seq = 0
        self.pass_no = 0
        self.closed = False

    def _ord(self, rid: str) -> int:
        o = self.ordinal.get(rid)
        if o is None:
            if len(self.ordinal) >= self.max_reqs:
                raise EpisodeFull(f"PF2B: request {rid!r} would be the {len(self.ordinal) + 1}th of episode {self.episode} "
                                  f"(mirror state slots: {self.max_reqs})")
            o = len(self.ordinal)
            self.ordinal[rid] = o
        return o

    def pass_blocks(self, reqs: Sequence[PassReq], *, last: bool, cuts: Sequence[Tuple[Any, int]] = (),
                    cut_ordinals: Sequence[Tuple[int, int]] = ()) -> PassBlocks:
        """The micro-batches of the next pass (requests in row order). ``last`` = the episode ends with this pass.
        (227) ``cuts`` = (rid, position) / ``cut_ordinals`` = (request ordinal, position): a block ends at each and carries ``F_SNAP``
        (formhp_pf2b_program.micro_batch_blocks) -- the host names them by its batch's rids, a stage card by the ordinals of the host's
        manifest (formhp_pf2b_program.snap_cuts)."""
        if self.closed:
            raise RuntimeError(f"PF2B: episode {self.episode} already ended")
        reqs = [r for r in reqs if int(r.rows) > 0]
        if not reqs:
            raise ValueError("PF2B: a pass without rows")
        ords = [self._ord(r.rid) for r in reqs]
        cut_list = [(int(o), int(pos)) for o, pos in cut_ordinals] + [(int(self.ordinal[rid]), int(pos)) for rid, pos in cuts]
        raw = micro_batch_blocks([[(o, int(r.rows), int(r.prefix)) for o, r in zip(ords, reqs)]], self.width, 0, self.n_layers,
                                 episode=self.episode, grain=self.grain, pad_slot=pad_last_on(), cuts=[cut_list] if cut_list else None)
        blocks: List[ArgBlock] = []
        for b in raw:
            fl = b.flags & ~F_LAST_OF_EPISODE
            if last and (b.flags & F_LAST_OF_PASS):
                fl |= F_LAST_OF_EPISODE
            blocks.append(dataclasses.replace(b, seq=self.seq + b.seq, pass_no=self.pass_no, flags=fl))
        if blocks and pad_last_on():
            # part 4c: the pass's tail runs at the full width (scratch last), no new V100 form. Review C-dryrun: EVERY block narrower than the width is padded
            # (the tail, and the blocks micro_batch_blocks cut short to keep a segment place free for the scratch) -- an unpadded narrow block is a new form
            blocks = [_pad_block(b, self.width) for b in blocks]
        end_of = {o: int(r.prefix) + int(r.rows) for o, r in zip(ords, reqs) if r.finishes}
        logit: Dict[int, List[Tuple[int, int]]] = {}
        for b in blocks:
            for s in b.segs:
                if s.req in end_of and s.pos0 + s.length == end_of[s.req]:
                    logit.setdefault(b.seq, []).append((s.req, s.start + s.length - 1))
        pb = PassBlocks(pass_no=self.pass_no, blocks=blocks, logit_rows=logit, last=bool(last))
        self.seq += len(blocks)
        self.pass_no += 1
        if last:
            self.closed = True
        return pb


def pass_reqs_from_batch(forward_batch) -> List[PassReq]:
    """The pass's requests from a scheduler ForwardBatch -- ONE derivation for every rank (host: formhp_pf2b_exec, 3080: formhp_pf2b_stagesvc),
    so all ranks build the same argument blocks from their own batch. Row order = the batch's request order; ``rows`` / ``prefix`` = the CPU
    lists ``extend_seq_lens_cpu`` / ``extend_prefix_lens_cpu``; ``rid`` = ``rids[i]`` (else the request slot -- stable within a rank across
    passes); ``finishes`` = True for every request: an extend forward returns a logit row for EVERY request's last row (a chunked request's
    sample is discarded by the scheduler), so the stage pipeline returns one too."""
    lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
    pre = getattr(forward_batch, "extend_prefix_lens_cpu", None)
    if lens is None or pre is None:
        raise ValueError("PF2B: the batch carries no extend_seq_lens_cpu / extend_prefix_lens_cpu (no extend pass)")
    lens, pre = [int(x) for x in lens], [int(x) for x in pre]
    if len(lens) != len(pre):
        raise ValueError(f"PF2B: {len(lens)} extend lengths vs {len(pre)} prefix lengths")
    rids = getattr(forward_batch, "rids", None)
    if rids is None or len(rids) != len(lens):
        rpi = getattr(forward_batch, "req_pool_indices", None)
        rids = [f"slot{int(x)}" for x in (rpi.tolist() if rpi is not None else range(len(lens)))]
    return [PassReq(rid=str(r), rows=n, prefix=p, finishes=True) for r, n, p in zip(rids, lens, pre)]


def rank_stages(segments: Sequence[Tuple[str, int, int]], card: str, host: str) -> Dict[str, object]:
    """What one card runs in the chain [input] -> segments -> [output]: its segment indices, whether it feeds the input (host, when the first
    segment is elsewhere) and whether it collects the output (host, when the last segment is elsewhere). Several segments of one card run in
    the program's diagonal order (formhp_pf2b_program.compose)."""
    mine = [i for i, (c, _a, _b) in enumerate(segments) if c == card]
    return {"segments": mine, "feeds_input": card == host and segments[0][0] != host,
            "collects_output": card == host and segments[-1][0] != host}
