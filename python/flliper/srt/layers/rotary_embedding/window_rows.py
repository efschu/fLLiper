# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223 (FORMHP-ROPE-ROWS): a forward fetches the rows of the cos/sin table that its tokens need ONCE, into this card's memory, and every layer reads them there.

THE METAL (Qwen, 23.12.2026, three runs, FORMHP-DENSECLOCK-FINE attn_block.qkv_us, medians; the segment is the q/k/v projection and the fused q/k norm + RoPE kernel):
    8 rows    34 us an attention layer in the first minutes, 80 from some prefill on until the restart (context and request the same)
    64 rows   42 us, then 190
and dense_ms, the sum over all 48 layers, rises with it: 7.6 -> 8.2 ms at one session, 11.9 -> 14.1 at eight.

The table is CUDA managed memory (lazy_cos_sin_cache). NVIDIA: managed pages "may be evicted from device memory to host memory at any time"; with the ACCESSED_BY advice the mapping follows the page and
nothing brings it back. A prefill that fills the card pushes the first 65536 rows out, and from then on the card reads them over PCIe; the rows behind them are preferred on the host from the start,
so a session past position 65536 always read them there. And every head reads for itself: 26 programs a token, 256 B each, in every one of the 12 attention layers -- 1664 small reads across the bus a
layer at 64 rows, for 16 KB of values.

Here: one small kernel copies the T rows [T, rotary_dim] into a buffer of the forward (a captured graph: a node of that graph, a buffer of its pool), and the layers get (that buffer, 0 .. T - 1) in the
place of (the table, the positions). The values are the table's own bytes; a position outside the table is counted and read as row 0, as the fused kernel does (FORMHP-ROPE-BOUND).

WHO DECIDES WHAT IS VALID: ``scope`` -- opened around ONE layer loop, closed with it. A capture runs the same batch object several times (two warm-ups, then the recording), so nothing may be kept
on the batch. A layer gets the rows for the ``positions`` tensor they were fetched for, or its first n (the indexer cuts the padded tail off): the scope holds that tensor, so nothing else can lie at
its address while the scope is open. Any other caller reads the table as before.

Boot: the first eager loop compares fetched rows with the table's (a copy: byte for byte), an out-of-range position included; failed = an ERROR line and the table as before. No timing decides here: at the
boot the table still lies on the card and both ways are equally fast. ``FLLIPER_FORMHP_ROPE_ROWS`` = 1 (default) | 0; a captured graph keeps what it was captured with.
A prompt's passes have a switch of their own, ``FLLIPER_FORMHP_ROPE_ROWS_PROMPT`` = 1 | 0, also in the switch file: a pass of 14336 rows has its heads read 95 MB a layer out of the table, 1.1 GB in
all, for 3.7 MB of values. The small passes run as captured bodies (FORMHP-PFGRAPH, 96 .. 512 rows): there the fetch is a node of the recording, or it is not made.

THE TABLE GOES TO THE HOST (``FLLIPER_FORMHP_ROPE_HOST`` = 1 | 0) once its loops fetch their rows and the self-test has passed: 16 MiB of the target and 32 of the draft lay on the 5090 in
no plan and no ledger, and the driver took them away when it liked. Per module, at its first eager loop -- a model whose loops open no scope keeps its table where it is. The host's account gets the
post ``rope_tables``. One line gives the price, card time: 26 readers a token at 8 and 64 rows out of the table on the host, out of fetched rows, and the one fetch -- the step of the clocks above.

``look`` says where the tables lie: the card reads their filled rows in blocks of 2 MiB, what the driver moves at once, between two
stamps of its own clock -- about 2 us a block out of its memory, about 85 across PCIe 4.0 x16. Asked at an eager extend pass, before it and, behind a large one, after it; one line when the answer changes.
A table WE sent to the host and the card has seen there is asked about every HOMED_EVERY_S only (qwen-1224): start 15c read 272 blocks behind every wide pass of a prompt, 23 ms of the card and 15 of the
scheduler's thread, to learn what it had said once -- both stood between that pass and the next one.
"""
from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import time
from typing import Any, Callable, Dict, Iterator, List, NamedTuple, Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

TAG = "FORMHP-ROPE-ROWS"
ENV = "FLLIPER_FORMHP_ROPE_ROWS"
PROMPT_ENV = "FLLIPER_FORMHP_ROPE_ROWS_PROMPT"
HOST_ENV = "FLLIPER_FORMHP_ROPE_HOST"
#: the readers a token has in one attention layer of the target: 24 query heads and 2 K/V heads
READERS = 26
PRICE_ROWS = (8, 64)
#: the indices 0 .. n - 1 the layers read the fetched rows by, made before a capture needs them
LOCAL_ROWS = 1024
#: ``look``: the driver's managed block, the card time of reading one that tells the card's memory (~2 us) from the host's (~85), the least time between two looks, a pass that is followed by one
BLOCK_BYTES = 2 << 20
ON_CARD_US = 25.0
LOOK_EVERY_S = 10.0
LARGE_ROWS = 4096
#: .. and the least time between two looks at a table that was sent to the host and seen there
HOMED_EVERY_S = 600.0


@triton.jit
def _rope_rows_kernel(table_ptr, positions_ptr, out_ptr, bad_pos_ptr, stride_table, table_rows, COLS: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    pos = tl.load(positions_ptr + token).to(tl.int64)
    bad = (pos < 0) | (pos >= table_rows)
    tl.atomic_add(bad_pos_ptr, 1, mask=bad)
    pos = tl.where(bad, 0, pos)
    offs = tl.arange(0, BLOCK)
    mask = offs < COLS
    row = tl.load(table_ptr + pos * stride_table + offs, mask=mask, other=0.0)
    tl.store(out_ptr + token * COLS + offs, row, mask=mask)


class Rows(NamedTuple):
    positions: torch.Tensor     # the tensor object they were fetched for
    source: int                 # the table's address
    table: torch.Tensor         # [T, rotary_dim], this card's memory
    local: torch.Tensor         # 0 .. T - 1, the positions' dtype


#: what the scopes around the caller hold. A context variable: the prefill's token ranges, greenlets or threads, start with a copy of their caller's context; a thread of its own starts with none
_HELD: "contextvars.ContextVar[Tuple[Rows, ...]]" = contextvars.ContextVar("formhp_rope_rows", default=())
_LOCAL: Dict[Tuple[str, Optional[int], torch.dtype], torch.Tensor] = {}
#: None = not looked at yet; one verdict a process
_OK: Dict[str, Optional[bool]] = {"ok": None}


def _switch(env: str) -> bool:
    try:
        from flliper.srt.environ import envs

        v = str(getattr(envs, env).get())
    except Exception:  # noqa: BLE001 -- a bare unit context
        v = os.environ.get(env, "1")
    return v.strip().lower() not in ("0", "off", "false", "no")


def on() -> bool:
    return _switch(ENV)


def for_loop(prompt: bool, body: bool, positions) -> bool:
    """``scope``'s ``use`` for a layer loop: a decode window always, a prompt's pass by its own switch -- and in a captured prefill ``body`` only while the recording runs: the fetch must be a node of it,
    or every replay would turn its tokens by the rows of the pass that was recorded."""
    if not prompt:
        return True
    return _switch(PROMPT_ENV) and (not body or isinstance(positions, torch.Tensor) and _capturing(positions.device))


def _capturing(device: torch.device) -> bool:
    return device.type == "cuda" and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _local(rows: int, device: torch.device, dtype: torch.dtype) -> Optional[torch.Tensor]:
    """0 .. rows - 1, one tensor a card and dtype whose address never changes; None inside a capture that comes before it was made."""
    if rows > LOCAL_ROWS:
        return None if _capturing(device) else torch.arange(rows, device=device, dtype=dtype)
    key = (device.type, device.index, dtype)
    t = _LOCAL.get(key)
    if t is None:
        if _capturing(device):
            return None
        t = _LOCAL[key] = torch.arange(LOCAL_ROWS, device=device, dtype=dtype)
    return t[:rows]


def fetch(table: torch.Tensor, positions: torch.Tensor, bad: torch.Tensor) -> torch.Tensor:
    """The rows of ``table`` at ``positions`` [T], in a buffer of their own; a position outside counts into ``bad`` and reads row 0."""
    rows, cols = int(positions.shape[0]), int(table.shape[1])
    out = torch.empty((rows, cols), dtype=table.dtype, device=table.device)
    _rope_rows_kernel[(rows,)](table, positions, out, bad, table.stride(0), int(table.shape[0]), COLS=cols, BLOCK=triton.next_power_of_2(cols))
    return out


def _on_card(t: torch.Tensor) -> bool:
    return t.is_cuda


def _fits(table, positions) -> bool:
    return (isinstance(table, torch.Tensor) and isinstance(positions, torch.Tensor) and _on_card(table) and _on_card(positions) and table.dim() == 2 and table.stride(1) == 1
            and table.dtype == torch.float32 and positions.dim() == 1 and positions.stride(0) == 1 and positions.dtype in (torch.int64, torch.int32) and int(positions.shape[0]) > 0
            and int(table.shape[0]) > int(positions.shape[0]))


def _filled(rotary_emb, table: torch.Tensor) -> int:
    from flliper.srt.layers.rotary_embedding.lazy_cos_sin_cache import written_rows

    return max(1, min(int(written_rows(rotary_emb) or 0), int(table.shape[0])))


def selftest(rotary_emb, positions: torch.Tensor) -> Tuple[bool, str]:
    """Fetched rows are the table's, byte for byte, and a position outside is row 0, counted."""
    table, n = rotary_emb.cos_sin_cache, _filled(rotary_emb, rotary_emb.cos_sin_cache)
    gen = torch.Generator().manual_seed(1223)
    at = torch.cat([torch.tensor([0, n - 1, n // 2]), torch.randint(0, n, (61,), generator=gen)]).to(device=table.device, dtype=positions.dtype)
    bits = lambda t: t.contiguous().view(torch.int32)  # noqa: E731
    bad = torch.zeros(1, dtype=torch.int32, device=table.device)
    if not torch.equal(bits(fetch(table, at, bad)), bits(table.index_select(0, at))) or int(bad):
        return False, "the fetched rows are not the table's"
    out = at.clone()
    out[1], out[2] = -1, int(table.shape[0])
    got = fetch(table, out, bad)
    if int(bad) != 2 or not torch.equal(bits(got[1:3]), bits(table[:1].expand(2, -1))):
        return False, f"a position outside the table: counted {int(bad)} of 2, or not read as row 0"
    return True, f"64 rows of {n} filled are the table's, 2 positions outside it counted and read as row 0"


def _ready(rotary_emb, positions: torch.Tensor) -> bool:
    if _OK["ok"] is None:
        if _capturing(positions.device):
            return False
        try:
            ok, why = selftest(rotary_emb, positions)
        except Exception as exc:  # noqa: BLE001 -- the table is always there
            ok, why = False, f"{type(exc).__name__}: {exc}"
        _OK["ok"] = bool(ok)
        (logger.info if ok else logger.error)("%s SELFTEST %s: %s -- %s", TAG, "OK" if ok else "FAILED", why,
                                              f"a forward fetches its rows of the RoPE table once and every layer reads them on the card ({ENV}=0 at the boot = every head reads the table itself)" if ok
                                              else "every head reads the table itself, as before")
    return bool(_OK["ok"])


def price(rotary_emb, positions: torch.Tensor, card: Any = None) -> str:
    """What the readers of one attention layer pay, card time: out of the table where it lies now, out of fetched rows, and for the fetch."""
    from flliper.srt.layers.formhp_card_timer import TorchCard, launch_us

    table, n = rotary_emb.cos_sin_cache, _filled(rotary_emb, rotary_emb.cos_sin_cache)
    card = TorchCard(table.device) if card is None else card
    bad, said = torch.zeros(1, dtype=torch.int32, device=table.device), []
    us = lambda t, p: launch_us(lambda: fetch(t, p, bad), card)  # noqa: E731
    f = lambda v: "?" if v is None else f"{v:.1f}"  # noqa: E731
    for rows in PRICE_ROWS:
        at = (torch.arange(rows, device=table.device, dtype=positions.dtype) * 997) % n
        kept = fetch(table, at, bad)
        many = torch.arange(rows, device=table.device, dtype=positions.dtype).repeat_interleave(READERS)
        said.append(f"rows={rows} {READERS} readers a token: the table {f(us(table, at[many]))} us, fetched rows {f(us(kept, many))} us, the one fetch {f(us(table, at))} us")
    return "; ".join(said)


def _account() -> None:
    """The host's account carries what the tables hold there (they grow with the deepest position)."""
    from flliper.srt import formhp_host_konto as hk
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lz

    total = 0
    for m in list(lz._LAZY_MODULES):
        if getattr(getattr(m, "_lazy_cos_sin", None), "homed", False):
            total += _filled(m, m.cos_sin_cache) * int(m.cos_sin_cache.shape[1]) * 4
    if total:
        hk.note_shared("rope_tables", total, "RoPE tables whose readers fetch their rows (FORMHP-ROPE-ROWS)")


def _home(rotary_emb, positions: torch.Tensor) -> None:
    """Once a reservation: its managed table to the host, its post, its price. Outside a capture only; a failure leaves the table where it is and says so."""
    state = getattr(rotary_emb, "_lazy_cos_sin", None)
    if state is None or not state.managed or getattr(state, "homed", None) is not None or _capturing(positions.device):
        return
    state.homed = False
    table = rotary_emb.cos_sin_cache
    if int(table.data_ptr()) != int(state.ptr):
        return
    name, used = type(rotary_emb).__name__, _filled(rotary_emb, table) * int(table.shape[1]) * 4
    if not _switch(HOST_ENV):
        logger.warning("%s table %s stays where the driver puts it (%s=0): %.0f MiB of the card in no plan", TAG, name, HOST_ENV, used / 2 ** 20)
        return
    try:
        why = state.backing.to_host(used, int(getattr(torch.cuda.current_stream(table.device), "cuda_stream", 0) or 0) if table.is_cuda else 0)
    except Exception as exc:  # noqa: BLE001 -- a driver without the symbol
        why = f"{type(exc).__name__}: {exc}"
    if why is not None:
        logger.error("%s table %s could not go to the host (%s): %.0f MiB of the card in no plan, the driver may take them away", TAG, name, why, used / 2 ** 20)
        return
    state.homed = True
    logger.info("%s table %s: its %.0f MiB of written rows go to the host, a loop fetches the rows it needs (%s=0 at the boot = the driver decides)", TAG, name, used / 2 ** 20, HOST_ENV)
    _account()
    try:
        logger.info("%s table %s, card time: %s", TAG, name, price(rotary_emb, positions))
    except Exception as exc:  # noqa: BLE001 -- a figure, no verdict
        logger.warning("%s table %s: no price (%s: %s)", TAG, name, type(exc).__name__, exc)


@contextlib.contextmanager
def scope(rotary_emb, *positions, use: bool = True) -> Iterator[Tuple[Rows, ...]]:
    """Around ONE layer loop over ``positions`` (several: a loop that takes its token ranges in turns). ``use`` False, no table, a switch at 0 or anything that does not fit: nothing is held for that
    range and its layers read the table as before."""
    held: Tuple[Rows, ...] = ()
    try:
        table = getattr(rotary_emb, "cos_sin_cache", None)
        for p in positions if use and on() else ():
            if _fits(table, p) and _ready(rotary_emb, p):
                _home(rotary_emb, p)
                local = _local(int(p.shape[0]), p.device, p.dtype)
                if local is not None:
                    from flliper.srt.layers.fused_qk_rmsnorm_rope_gate import _bad_pos_flag

                    held += (Rows(p, int(table.data_ptr()), fetch(table, p, _bad_pos_flag(table.device)), local),)
    except Exception as exc:  # noqa: BLE001 -- never into a round
        held, _OK["ok"] = (), False
        logger.error("%s raised (%s: %s) -> every head reads the table itself from here on", TAG, type(exc).__name__, exc)
    token = _HELD.set(held)
    try:
        yield held
    finally:
        _HELD.reset(token)


def _first_of(positions, held: torch.Tensor) -> int:
    """How many of ``held``'s first positions ``positions`` is (0: something else)."""
    if positions is held:
        return int(held.shape[0])
    if not isinstance(positions, torch.Tensor) or positions.dim() != 1 or positions.dtype != held.dtype or positions.device != held.device:
        return 0
    n = int(positions.shape[0])
    return n if 0 < n <= int(held.shape[0]) and positions.data_ptr() == held.data_ptr() and (n == 1 or positions.stride(0) == 1) else 0


def of(rotary_emb, positions) -> Tuple[torch.Tensor, torch.Tensor, bool]:
    """(table, positions, False) for a kernel that turns ``positions``' tokens -- or, inside the scope that fetched them, (the T rows, 0 .. T - 1, True)."""
    table = rotary_emb.cos_sin_cache
    for h in _HELD.get():
        if h.source == int(table.data_ptr()):
            n = _first_of(positions, h.positions)
            if n:
                return h.table[:n], h.local[:n], True
    return table, positions, False


def rotary_of(layers) -> Optional[object]:
    """The rotary module of the first layer that has one (the target's layers share it)."""
    for layer in layers:
        r = getattr(layer, "rotary_emb", None)
        if r is not None:
            return r
    return None


# ------------------------------------------------------------------------------------------------------------------------------------------ where the tables lie
class _Look:
    pending: Optional[Tuple[str, List[Tuple[str, List[Any]]]]] = None      # the clock when it was asked, [(the table's name, the stamps around its blocks)]
    asked_at: float = float("-inf")
    said: Dict[str, Tuple[int, int]] = {}                                   # name -> (blocks on the card, blocks) as last said
    homed_at: Dict[str, float] = {}                                         # name -> when a table of ours on the host was last asked about


def _homed() -> Tuple[str, ...]:
    """The names of the tables this module sent to the host."""
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lz

    return tuple(type(m).__name__ for m in list(lz._LAZY_MODULES) if getattr(getattr(m, "_lazy_cos_sin", None), "homed", False))


def _tables() -> List[Tuple[str, torch.Tensor]]:
    """The installed managed tables' filled rows, flat."""
    from flliper.srt.layers.rotary_embedding import lazy_cos_sin_cache as lz

    out = []
    for module in list(lz._LAZY_MODULES):
        state, table = getattr(module, "_lazy_cos_sin", None), getattr(module, "cos_sin_cache", None)
        if state is not None and state.managed and isinstance(table, torch.Tensor):
            n = _filled(module, table)
            out.append((f"{type(module).__name__} rows 0..{n - 1} of {int(table.shape[0])} ({n * int(table.shape[1]) * 4 / 2 ** 20:.0f} MiB)", table[:n].reshape(-1)))
    return sorted(out, key=lambda t: t[0])


def _stamp() -> Any:
    ev = torch.cuda.Event(enable_timing=True)
    ev.record()
    return ev


def look(rows: int = 0, *, after: bool = False, stamp: Callable[[], Any] = _stamp, clock: Callable[[], float] = time.monotonic) -> Optional[str]:
    """At an eager extend pass of ``rows`` rows (``after``: behind it): says the last look's answer if the card has it and it changed, and asks again when it is time. Never waits, never raises."""
    said = None
    try:
        if _capturing(torch.device("cuda")):
            return None
        if _Look.pending is not None:
            at, asked = _Look.pending
            if not all(ev.query() for _name, evs in asked for ev in evs):
                return None
            _Look.pending = None
            for name, evs in asked:
                us = [evs[i].elapsed_time(evs[i + 1]) * 1e3 for i in range(len(evs) - 1)]
                here = sum(u < ON_CARD_US for u in us)
                key, was = name.split(" ", 1)[0], _Look.said.get(name.split(" ", 1)[0])
                if was != (here, len(us)):
                    _Look.said[key] = (here, len(us))
                    said = (f"{TAG} table {name}: {here} of {len(us)} blocks of 2 MiB lie on the card, {len(us) - here} on the host (read by the card in {min(us):.0f} .. {max(us):.0f} us each; "
                            f"looked at {at}{f'; before: {was[0]} of {was[1]} on the card' if was else ''})")
                    logger.info("%s", said)
        _account()
        now = clock()
        if now - _Look.asked_at < LOOK_EVERY_S and not (after and rows >= LARGE_ROWS):
            return said
        asked, homed = [], _homed()
        for name, flat in _tables():
            key = name.split(" ", 1)[0]
            if key in homed:
                if _Look.said.get(key, (1, 1))[0] == 0 and now - _Look.homed_at.get(key, float("-inf")) < HOMED_EVERY_S:
                    continue                                                   # it lies where we put it, the card said so
                _Look.homed_at[key] = now
            n, evs = BLOCK_BYTES // 4, [stamp()]
            for i in range(0, int(flat.numel()), n):
                if i and int(flat.numel()) - i < n // 2:
                    break                                                      # a rest of a few rows is read in 6 us wherever it lies: start 16 took it for a block on the card and asked behind every pass on
                flat[i:i + n].sum()
                evs.append(stamp())
            asked.append((name, evs))
        if asked:
            _Look.pending, _Look.asked_at = (time.strftime("%H:%M:%SZ", time.gmtime()) + (f" behind a pass of {rows} rows" if after else ""), asked), now
    except Exception as exc:  # noqa: BLE001 -- an instrument
        _Look.pending, _Look.asked_at = None, float("inf")
        logger.warning("%s: no word on where the table lies any more (%s: %s)", TAG, type(exc).__name__, exc)
    return said
