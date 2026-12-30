# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-GDN-ASIDE): the accepted rows of a decode round go into the GDN states BESIDE the draft of the next round, not in front of it.

WHY. FORMHP-TAILCLOCK, Start 11 (23.12.2026): ``states_us`` 157 with one session, 813 with five, 1285 with eight -- 160 us a session and round, in which the card copies 108 MiB of states, and 4.35 ms
in a round that also leaves a state for the cache (its slot lies in the host's memory). Everything behind it waits: the new lengths, the drafter's K/V, the draft (1.9 - 2.4 ms). None of that reads
a GDN state.

WHAT. The commit (``formhp_commit_graph.commit_body``) in two parts:
  * ``fold_body``: the ring's cursors move, the states of all layers (and the state behind a cache boundary) are written, the cursors are put back. Alone on a stream of its own, by a few blocks
    (jit_kernel/gdn_state_fold) that leave the card to the draft: a grid of the Triton kernel's 4608 blocks a session would keep every other kernel out until its last block is handed out.
  * ``rest_body``: the conv windows and the PLE side states, a few us, on the round's stream as before: the PLE stage of the next round reads them at once.
The C++ round engine launches the first beside the second (formhp_round_loop.h, FormhpRlAside) and the program waits for it at its end, in front of the ring copies and the sequence word
(``formhp_round_record.Recorder.join``). So a round the host sees as done has its states written, the next check pass finds them whole, and the WAR barrier's read-done event is recorded once more
behind the wait. Rejected rows never touch a state: the check pass leaves its rows in the ring, the fold takes the accepted ones (``last`` + 1), the next pass starts the ring anew.
A round Python runs (warm-up, a cache boundary) does both parts one after the other on its stream: the same numbers, so the tail's self-test compares like with like.

NOBODY READS A HALF: between the two waits the fold is the only one that touches the states of the round's slots, the ring and its cursors, and it allocates nothing -- a tensor of the shared capture
pool may lie where the draft's graph keeps its own (``accept_lens`` of the old body did). test_formhp_qwen_gdn_aside_1223.py holds both, and the order, on the real objects.

THE BOOT'S VERDICT (``ready``): on a small pool of the live one's strides, three sessions, one with a state for the cache, both ways against the same sum in FP64: the new one's error must be what FP32
leaves (:func:`allowed`), the old one's stands beside it in the line; cursors, conv windows and every other slot equal; then the card time of both. A refusal is said once by name, and the whole commit stays in front of the draft.

SWITCHES: ``FLLIPER_FORMHP_GDN_ASIDE`` (default 1; also in the switch file, between two rounds: 0 = the whole commit with the old kernel on the round's stream), ``FLLIPER_FORMHP_GDN_FOLD_BLOCKS``
(at the boot; 0 = sixteen a session, 32 at the least). LINES: ``FORMHP-GDN-ASIDE self-test``, ``.. ON``, ``.. SET``; the fold's time and how long the round waited for it stand in FORMHP-TAILCLOCK.

Fremdprojekte: Basalt v0.10.0 (MIT) src/models/qwen4exp/decode/verify/commit.cpp:234-300 and kernels/verify_kernels_gdn.cuh:180-360 -- the commit on its own stream beside the drafter, from 32
blocks; not taken over: the finisher in the next check pass, the lazy layers. CUDA Programming Guide 13, asynchronous concurrent execution; Gilman et al. 2020 (the block scheduler)."""
from __future__ import annotations

import logging
import os
import weakref
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

import torch

from flliper.jit_kernel import gdn_state_fold as K

logger = logging.getLogger(__name__)

MARK = "FORMHP-GDN-ASIDE"
ENV, BLOCKS_ENV = "FLLIPER_FORMHP_GDN_ASIDE", "FLLIPER_FORMHP_GDN_FOLD_BLOCKS"
#: blocks a session, and at the least. Card probe 23.12.2026 (RTX 5090, 36 layers, the draft's stand-in alone 1663 us), us of commit and draft together -- 1 session: whole commit in front 1814,
#: beside it 8 / 16 / 32 blocks 2272 / 1795 / 1762; 5: 2432, 40 / 80 / 160 blocks 2555 / 2121 / 2397; 8: 2902, 64 / 128 / 256 blocks 2747 / 2556 / 2849. Fewer do not get done beside one draft, more take
#: the draft's place (the states of a session are 216 MiB to read and write: memory time that both share)
BLOCKS_A_SESSION, BLOCKS_LEAST = 16, 32
ULP = 2.0 ** -24                          # half a unit in the last place of FP32


def allowed(rows: int) -> Tuple[float, float]:
    """(root mean square, largest) error FP32 leaves a fold of ``rows`` rows, relative to the states' own root mean square. A value is a decay (a product, two rounded exponents) and ``rows`` fused
    multiply-adds: ``rows`` + 3 roundings, each spread over +- ULP of what the sum is worth by then. Together 0.58 sqrt(rows + 3) ULP, 1.9 for eight rows: twice that; and for the largest of
    millions, all of them one way on a value six times the mean. Nothing here is measured against another kernel: one that is wrong would lend its error to this one."""
    return 2 * 0.58 * (rows + 3) ** 0.5 * ULP, 6 * (rows + 3) * ULP


def _env(name: str, default: str) -> str:
    try:
        from flliper.srt.environ import envs

        return str(getattr(envs, name).get()).strip().lower()
    except Exception:  # noqa: BLE001 -- a bare unit context
        return str(os.environ.get(name, default)).strip().lower()


def on() -> bool:
    """Read at every use: the switch file sets it while the server runs."""
    return _env(ENV, "1") not in ("0", "off", "false", "no")


def blocks(sessions: int) -> int:
    try:
        n = int(float(_env(BLOCKS_ENV, "0") or 0))
    except ValueError:
        n = 0
    return n if n > 0 else max(BLOCKS_LEAST, BLOCKS_A_SESSION * int(sessions))


def unfit(b: Any, sessions: int) -> Optional[str]:
    """Why this pool's commit stays in one piece (None = it can be taken apart)."""
    if not b.replay:
        return "the pool keeps a state for every drafted row, no ring"
    return K.unfit(b.ssm, b.d, b.k, b.g, b.rawv, b.rawk, sessions)


# ---- the two parts ---------------------------------------------------------------------------------------------------------------------------------------------------------------------
def fold_body(b: Any, slots: torch.Tensor, rows: torch.Tensor, last: torch.Tensor, snaps: Optional[torch.Tensor], steps: Optional[torch.Tensor], kept: torch.Tensor, grid: int) -> None:
    """The states of all layers behind the accepted rows. ``kept`` (int64 [sessions]) is this body's own buffer: nothing here may come out of a capture pool."""
    from flliper.srt import formhp_tailclock as clock
    from flliper.srt.layers.attention.fla import gdn_replayssm_spec_decode as spec

    clock.beside("fold_begin")
    torch.add(last, 1, out=kept)
    spec.commit_gdn_replayssm_spec(write_pos=b.write_pos, cache_base=b.cache_base, is_flush=b.is_flush, num_accepted=kept, replay_indices=rows, max_cache_len=b.max_cache_len,
                                   max_spec_len=b.max_spec_len, fold_every_commit=True, null_block_id=0)
    K.fold(b.ssm, b.d, b.k, b.g, b.rawv, b.rawk, b.write_pos, b.cache_base, b.is_flush, slots, rows, kept, snaps, steps, grid)
    spec.finish_gdn_replayssm_fold(write_pos=b.write_pos, cache_base=b.cache_base, is_flush=b.is_flush, state_batch_indices=slots, replay_indices=rows, max_cache_len=b.max_cache_len, null_block_id=-1)
    clock.beside("fold_end")


def rest_body(b: Any, slots: torch.Tensor, last: torch.Tensor, snaps: Optional[torch.Tensor], steps: Optional[torch.Tensor]) -> None:
    """What the next round's first steps read at once: the conv windows and the PLE side states."""
    from flliper.srt.layers.attention.formhp_commit_graph import side_states_body

    side_states_body(b, slots, last, snaps, steps)


# ---- the stream beside the round's ---------------------------------------------------------------------------------------------------------------------------------------------------------
class Beside:
    """One stream, its two events and the argument blocks of every recorded program: their ``stream`` word is the live switch."""

    def __init__(self, device: torch.device, driver: Optional[Tuple[int, int, int]] = None):
        from flliper.srt.layers.attention.formhp_commit_graph import private_capture_stream
        from flliper.srt.speculative import formhp_round_record as rr

        self.stream = private_capture_stream(device)
        self.handle = int(self.stream.cuda_stream)
        rr.note_replay_stream(self.stream, rr.BESIDE)          # retired buffers and the self-test's quiesce wait here too
        self.go, self._go = rr.fresh_event(device)
        self.done, self._done = rr.fresh_event(device)
        self._driver = driver if driver is not None else _driver()
        self._refs: List[Any] = []                              # (a ctypes structure has no hash: a list of weak references)
        self.live = on()

    def args(self, fold: int, rest: int, whole: int) -> Any:
        """The argument block of one program (graph execs); kept by the program."""
        from flliper.srt.speculative import formhp_round_loop as rl

        a = rl.AsideC()
        a.graph_launch, a.event_record, a.stream_wait = self._driver
        a.go, a.done, a.beside, a.here, a.whole = self._go, self._done, int(fold), int(rest), int(whole)
        a.stream = self.handle if self.live else 0
        self._refs = [r for r in self._refs if r() is not None] + [weakref.ref(a)]
        return a

    def _alive(self) -> List[Any]:
        return [a for a in (r() for r in list(self._refs)) if a is not None]

    def set(self, live: bool) -> None:
        self.live = bool(live)
        for a in self._alive():
            a.stream = self.handle if live else 0

    def counts(self) -> Tuple[int, int, int]:
        a = self._alive()
        return sum(int(x.rounds_beside) for x in a), sum(int(x.rounds_whole) for x in a), sum(int(x.refused) for x in a)


def _driver() -> Tuple[int, int, int]:
    import ctypes

    cu = ctypes.CDLL("libcuda.so.1")
    return tuple(int(ctypes.cast(getattr(cu, n), ctypes.c_void_p).value) for n in ("cuGraphLaunch", "cuEventRecord", "cuStreamWaitEvent"))


_BESIDE: Dict[int, Beside] = {}


def beside(device: torch.device) -> Beside:
    key = int(device.index if device.index is not None else torch.cuda.current_device())
    if key not in _BESIDE:
        _BESIDE[key] = Beside(device)
        logger.info("%s ON: the GDN states are written on a stream of their own beside the draft, %s blocks (%s=0 = in front of it, as before; also in the switch file)", MARK,
                    f"{BLOCKS_A_SESSION} a session and at least {BLOCKS_LEAST}" if _env(BLOCKS_ENV, "0") in ("", "0") else str(blocks(1)), ENV)
    return _BESIDE[key]


def refresh() -> bool:
    """The switch as it stands, into the running programs (between two rounds is the engine's affair: it reads the word once a round). -> live"""
    live = on()
    for b in _BESIDE.values():
        if b.live != live:
            n = b.counts()
            b.set(live)
            logger.info("%s SET %s -> %d (so far %d rounds beside the draft, %d in front of it, %d refused)", MARK, ENV, int(live), *n)
    return live


# ---- the boot's verdict ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
class Err(NamedTuple):
    """An error against the exact state, both relative to the exact states' root mean square."""

    rms: float
    far: float

    def line(self) -> str:
        return f"rms {self.rms:.1e} largest {self.far:.1e}"


def exact(b: Any, layer: int, slot: int, row: int, first: int, rows: int) -> torch.Tensor:
    """S e^(sum g) + sum_t k_t u_t e^(the g behind t) in FP64, [heads, V, K]: ``rows`` rows of ring row ``row`` from cell ``first`` on."""
    ring = int(b.max_cache_len)
    cells = [(int(first) + t) % ring for t in range(int(rows))]
    s = b.ssm[layer, slot].to(torch.float64)
    if not cells:
        return s
    heads, keys = int(b.d.shape[2]), int(b.k.shape[2])
    pair = lambda hi, lo: hi[layer, row].to(torch.float64) + (0.0 if lo is None else lo[layer, row].to(torch.float64))  # noqa: E731
    u, k, g = pair(b.d, b.rawv)[:, cells], pair(b.k, b.rawk)[:, cells].repeat_interleave(heads // keys, 0), b.g[layer, row].to(torch.float64)[:, cells]
    behind = torch.exp(g.sum(1, keepdim=True) - g.cumsum(1))
    return s * torch.exp(g.sum(1))[:, None, None] + torch.einsum("htv,htk,ht->hvk", u, k, behind)


def _case(b: Any, gen: torch.Generator, snapshots: bool) -> Tuple[Any, List[torch.Tensor], Dict[str, Any], Dict[str, Optional[torch.Tensor]]]:
    """A pool of one layer with the live strides and the values a decode has (decays below one, updates and keys of the size the ring holds, low parts below them) and the commit of up to three
    sessions: some rows with a state left for the cache on the way, all rows, one row that is left there itself; rings that wrap."""
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    live = cg.geometry(b)
    n = min(3, live["batch"], live["rows"] - 1, (live["slots"] - 1) // 2)      # (a server of one or two seats: the first cases)
    if n < 1:
        raise RuntimeError(f"a pool of {live} holds no commit")
    syn, bufs, kw = cg._synthetic(b, n, gen)
    dev, ring, top = syn.ssm.device, int(b.max_cache_len), min(int(b.inter_conv.shape[2]), int(b.max_cache_len))
    draw = lambda t, size: t.copy_((torch.randn(t.shape, generator=gen) * size).to(t.dtype))  # noqa: E731
    draw(syn.ssm, 0.5), draw(syn.d, 0.2), draw(syn.k, 0.09)
    syn.g.copy_((-torch.rand(syn.g.shape, generator=gen) * 0.3).to(syn.g.dtype))
    for hi, lo in ((syn.d, syn.rawv), (syn.k, syn.rawk)):
        if lo is not None:
            lo.copy_((hi.float() * ((torch.rand(hi.shape, generator=gen) - 0.5) * 2.0 ** -8).to(dev)).to(lo.dtype))
    syn.write_pos.zero_(), syn.is_flush.zero_()
    syn.cache_base.copy_(torch.randint(0, ring, syn.cache_base.shape, generator=gen).to(syn.cache_base.dtype))
    geo = cg.geometry(syn)
    order = torch.randperm(geo["slots"] - 1, generator=gen) + 1
    last = torch.tensor([max(2, top * 5 // 8) - 1, top - 1, 0], dtype=torch.int64)[:n]
    x = dict(state_idx=order[:n].clone(), rows=torch.randperm(geo["rows"] - 1, generator=gen)[:n] + 1, last=last, track_idx=order[n:2 * n].clone() if snapshots else None,
             track_steps=torch.tensor([int(last[0]) // 2, -1, 0], dtype=torch.int64)[:n] if snapshots else None)
    cg.check_bounds(syn, *(x[k] for k in ("state_idx", "rows", "last", "track_idx", "track_steps")))
    return syn, bufs, kw, x


def judge(b: Any, dtypes: Dict[str, Optional[torch.dtype]], snapshots: bool, seed: int = 1223) -> Tuple[bool, str]:
    """Both commits on the same pool, against FP64. -> (is the fold right, what to say)"""
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    gen = torch.Generator(device="cpu").manual_seed(seed)
    old, bufs, kw, host = _case(b, gen, snapshots)
    new, _bufs = cg._clone_synthetic(kw, bufs)
    dev = old.ssm.device
    x = cg._to(host, {**cg._DEFAULT_DTYPES, **{k: v for k, v in dtypes.items() if v is not None}}, dev)
    before, first = old.ssm.clone(), old.cache_base.tolist()
    n = int(host["last"].shape[0])
    want: Dict[int, torch.Tensor] = {}
    for i in range(n):
        slot, row, rows = int(host["state_idx"][i]), int(host["rows"][i]), int(host["last"][i]) + 1
        want[slot] = exact(old, 0, slot, row, first[row], rows)
        if snapshots and int(host["track_steps"][i]) >= 0:
            want[int(host["track_idx"][i])] = exact(old, 0, slot, row, first[row], int(host["track_steps"][i]) + 1)
    cg.commit_body(old, x["state_idx"], x["rows"], x["last"], x["track_idx"], x["track_steps"])
    fold_body(new, x["state_idx"], x["rows"], x["last"], x["track_idx"], x["track_steps"], torch.empty(n, dtype=torch.int64, device=dev), blocks(n))
    rest_body(new, x["state_idx"], x["last"], x["track_idx"], x["track_steps"])
    size = torch.stack([w.square().mean() for w in want.values()]).mean().sqrt()

    def error(pool: Any) -> Err:
        e = torch.stack([(pool.ssm[0, s].to(torch.float64) - w) / size for s, w in want.items()])
        return Err(float(e.square().mean().sqrt()), float(e.abs().max()))

    was, now = error(old), error(new)
    for s in range(int(new.ssm.shape[1])):
        if s not in want and not torch.equal(new.ssm[0, s], before[0, s]):
            return False, f"state slot {s} belongs to no session of the commit and was written"
    for name in ("write_pos", "cache_base", "is_flush", "conv"):
        if not torch.equal(getattr(new, name), getattr(old, name)):
            return False, f"{name} is not what the whole commit leaves"
    if any(not torch.equal(p, q) for (p, _), (q, _) in zip(new.ple_pairs, old.ple_pairs)):
        return False, "a PLE side state is not what the whole commit leaves"
    rms, far = allowed(int(host["last"].max()) + 1)
    good = now.rms <= rms and now.far <= far                                                       # (a NaN is not smaller than anything)
    return good, f"error against FP64 over {len(want)} states: {now.line()} (FP32 leaves {rms:.1e} / {far:.1e}); the Triton kernel on the same pool: {was.line()}"


def card_time(b: Any, dtypes: Dict[str, Optional[torch.dtype]]) -> str:
    """One layer, up to three sessions, on an empty card: the Triton commit with all its blocks, the fold with its few. (All layers and the draft beside it: FORMHP-TAILCLOCK.)"""
    from flliper.srt.layers.attention import formhp_commit_graph as cg

    syn, _bufs, _kw, host = _case(b, torch.Generator(device="cpu").manual_seed(7), False)
    x = cg._to(host, {**cg._DEFAULT_DTYPES, **{k: v for k, v in dtypes.items() if v is not None}}, syn.ssm.device)
    n = int(host["last"].shape[0])
    kept, grid = torch.empty(n, dtype=torch.int64, device=syn.ssm.device), blocks(n)
    ways = {"Triton": lambda: cg.commit_body(syn, x["state_idx"], x["rows"], x["last"], None, None),
            f"{grid} blocks": lambda: (fold_body(syn, x["state_idx"], x["rows"], x["last"], None, None, kept, grid), rest_body(syn, x["state_idx"], x["last"], None, None))}
    out = []
    for name, run in ways.items():
        times = []
        for _ in range(6):
            a, z = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(), run(), z.record()
            z.synchronize()
            times.append(a.elapsed_time(z) * 1e3)
        out.append(f"{name} {sorted(times[1:])[2]:.0f} us")
    return f"one layer of {n} sessions, commit whole: " + ", ".join(out)


_READY: Dict[Tuple[Any, ...], bool] = {}


def ready(b: Any, sessions: int, dtypes: Dict[str, Optional[torch.dtype]], snapshots: bool) -> bool:
    """Whether this pool's commit may be taken apart; the look at the card is taken once a kind of pool, eagerly, before a graph is captured. Never raises."""
    why = unfit(b, sessions)
    key = (tuple(b.ssm.shape[2:]), tuple(b.d.shape[2:]) if b.d is not None else None, b.rawv is not None, tuple(sorted((k, str(v)) for k, v in dtypes.items())), bool(snapshots), why)
    if key in _READY:
        return _READY[key]
    good, said = False, why or ""
    if why is None:
        try:
            K.load(b.ssm, b.d)
            good, said = judge(b, dtypes, snapshots)
        except Exception as exc:  # noqa: BLE001 -- a verdict that cannot be had is none
            good, said = False, f"{type(exc).__name__}: {str(exc)[:300]}"
    _READY[key] = good
    if not good:
        logger.warning("%s OFF (%s): %s -- the whole commit stays in front of the draft", MARK, "self-test" if why is None else "this pool", said)
        return False
    try:
        took = card_time(b, dtypes)
    except Exception as exc:  # noqa: BLE001 -- the verdict stands without it
        took = f"card time not taken ({type(exc).__name__}: {str(exc)[:120]})"
    logger.info("%s self-test PASSED (snapshots %s): %s; %s", MARK, "yes" if snapshots else "no", said, took)
    return True


def reset_for_tests() -> None:
    _READY.clear()
    _BESIDE.clear()
