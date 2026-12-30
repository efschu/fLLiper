# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): where a short prefill pass spends its host time -- the scheduler loop's iteration
that launches it and the one that takes its result, function by function.

``FLLIPER_FORMHP_PASS_PROFILE=<passes>:<fewest rows>-<most rows>[:<seconds>]`` in the runtime switch file (``3:33-2048``): the next 3 passes of 33 to 2048 rows are
taken. It ends by itself: after the passes (at most MAX_PASSES), after the seconds (default DEFAULT_S, at most MAX_S), when the name leaves the file or gets another
value -- whichever comes first, at the loop's next look. One line when it begins, one when it ends and why, one every STILL_S while it is on; the decode's own line
(DECODE-HOST-SPLIT) and the minute's (FORMHP-REPREFILL-MIN) say so too when it was on in the time they sum up (another line of work had read the slow
requests of a forgotten profile as a regression of its own change).

WHAT IS TIMED: the functions of SEAMS (and more by name: ``3:33-2048+managers.scheduler:Scheduler.abort_request``), on the scheduler's thread only, by
``sys.monitoring`` events on exactly these functions' code (Python 3.12). Nothing else is touched: a call of a timed function costs about a microsecond more, every
other function and every other thread runs as ever, so the times are the operation's.

It replaces cProfile (0ac9be4787), which did harm on the serving host on 22.12.: Python 3.12's cProfile records EVERY thread of the process into one
stack -- its inclusive times mixed the heat file's writer into the pass --, it slowed every call while it waited for a pass in range, and the switch taken out between
the top and the bottom of an iteration left it running (one-row passes 99 instead of 70 ms, decode about 85 instead of 104 rounds a second).

At rest the loop reads one list element an iteration. One text file a pass beside the switch file: names of code and times, no request text.

Looked at first: py-spy (MIT; samples from outside, but only where Python lets go of its lock are its samples unbiased here, and it needs a shell in the serving
container), torch.profiler (kernels with their launches; 10x the size and a CUPTI session in a serving process), yappi (MIT; per thread, not in the image)."""
from __future__ import annotations

import logging
import os
import re
import sys
import threading
import time
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

logger = logging.getLogger(__name__)

ENV = "FLLIPER_FORMHP_PASS_PROFILE"
MARK = "FORMHP-PASS-PROFILE"
MAX_PASSES, DEFAULT_S, MAX_S, STILL_S = 20, 60.0, 300.0, 20.0
TOOL = "formhp-pass-profile"

#: the scheduler loop reads LIVE[0] and nothing else while it is 0; 1 = an order waits, a measurement is on, or one has to be ended
LIVE: List[int] = [0]

#: <module under flliper.srt>:<name in it> -- the way of a pass from the loop's top to its first token, from the outside in
SEAMS = (
    "managers.scheduler_components.request_receiver:SchedulerRequestReceiver.recv_requests",
    "managers.scheduler:Scheduler.process_input_requests",
    "managers.scheduler:Scheduler.handle_generate_request",
    "managers.scheduler:Scheduler._add_request_to_queue",
    "managers.scheduler:Scheduler.get_next_batch_to_run",
    "managers.scheduler:Scheduler._get_new_batch_prefill_raw",
    "formhp_l3d:L3D.service",
    "formhp_scheduler_hooks:round_tick",
    "formhp_scheduler_hooks:chunk_fit_width",
    "formhp_chunk_fit:ChunkFit.decide",
    "managers.scheduler:Scheduler.run_batch",
    "speculative.eagle_worker_v2:EAGLEWorkerV2.forward_batch_generation",
    "speculative.eagle_worker_v2:EAGLEWorkerV2._extend_draft_phase",
    "speculative.eagle_worker_v2:EagleDraftWorker._draft_extend_for_prefill",
    "managers.tp_worker:TpModelWorker.forward_batch_generation",
    "model_executor.forward_batch_info:ForwardBatch.init_new",
    "model_executor.model_runner:ModelRunner.forward",
    "model_executor.model_runner:ModelRunner._forward_raw",
    "model_executor.model_runner:ModelRunner.sample",
    "models.mistral_large_5:MistralLarge5TextModel.pool_body",
    "models.mistral_large_5:_mqa_pool_attend",
    "models.mistral_large_5:GDPMixer.extend_pool",
    "formhp_worker_forward:FormhpHostRuntime._window",
    "formhp_worker_forward:FormhpHostRuntime._flush_prefill_round",
    "formhp_chunk_fit:note_prefill_round",
    "formhp_layerpf:note_round",
    "model_executor.vram_family_census:maybe_log_vram_peak",
    "formhp_boot_measure:on_chunk",
    "managers.scheduler:Scheduler.process_batch_result",
    "managers.scheduler_components.batch_result_processor:SchedulerBatchResultProcessor.process_batch_result_prefill",
    "formhp_reprefill:note_prefill_end",
    "mem_cache.common:maybe_cache_unfinished_req",
    "mem_cache.common:release_kv_cache",
    "mem_cache.unified_radix_cache:UnifiedRadixCache.cache_unfinished_req",
    "mem_cache.unified_radix_cache:UnifiedRadixCache._pdflip_turn_insert",
    "mem_cache.unified_radix_cache:UnifiedRadixCache.insert",
    "mem_cache.unified_radix_cache:UnifiedRadixCache.match_prefix",
    "formhp_l3d:L3D.on_unfinished",
    "managers.scheduler_components.output_streamer:SchedulerOutputStreamer.stream_output",
    "layers.moe.formhp_bufswap_exec:BufSwapHost.exchange_now",
)


class Order(NamedTuple):
    passes: int
    lo: int
    hi: int
    seconds: float
    more: Tuple[str, ...]


#: want = the switch file's order (another thread writes it, a whole object at once); the rest belongs to the scheduler loop
_ST: Dict[str, Any] = {"want": None, "have": None, "tool": None, "codes": {}, "until": 0.0, "t_on": 0.0, "still": 0.0, "taken": 0, "ev": [], "t0": None, "launch": None, "n": 0, "ended": None}


def parse(v: Optional[str]) -> Optional[Order]:
    """The order, or None = off / not understood."""
    m = re.fullmatch(r"\s*(\d+):(\d+)-(\d+)(?::(\d+(?:\.\d+)?))?((?:\+[\w.]+:[\w.]+)*)\s*", str(v or ""))
    if m is None:
        return None
    n, lo, hi = int(m[1]), int(m[2]), int(m[3])
    if not n or lo > hi:
        return None
    return Order(min(n, MAX_PASSES), lo, hi, min(float(m[4] or DEFAULT_S), MAX_S), tuple(x for x in m[5].split("+") if x))


def on_switches(changed: dict) -> None:
    """The switch file's poll thread: the switch got a NEW value, or none. The loop acts on it at its next look."""
    if ENV not in changed:
        return
    want = parse(changed[ENV])
    if want is None and changed[ENV] not in (None, "", "0"):
        logger.warning("%s off: %s=%r is not <passes>:<fewest rows>-<most rows>[:<seconds>]", MARK, ENV, changed[ENV])
    _ST["want"] = want
    LIVE[0] = 1


def mark(within_s: float = 0.0) -> str:
    """For a line whose numbers others compare: a remark while a measurement is on, or was on in the ``within_s`` seconds the line sums up, else ""."""
    have, ended = _ST["have"], _ST["ended"]
    if have is not None:
        return f" | {MARK} is on ({_ST['taken']} of {have.passes} passes taken)"
    ago = None if ended is None else time.monotonic() - ended
    return "" if ago is None or ago > within_s else f" | {MARK} was on until {ago:.0f} s ago"


def folder() -> str:
    from flliper.srt import formhp_pf2b_switches as sw

    return os.path.dirname(sw.path() or "") or "/tmp"


# ---------------------------------------------------------------------------------------------------- the functions and their events
def find(name: str) -> Optional[Any]:
    """The code object behind ``<module>:<name>`` of a module this process has loaded already, None = not there / not a plain function. A function inside a function by its path (qwen-1224:
    ``FormhpHostRuntime._window_body.host_tier``): its code object is a constant of the outer one's."""
    import inspect

    mod, _, qual = name.partition(":")
    obj: Any = sys.modules.get(f"flliper.srt.{mod}") or (sys.modules.get(mod) if mod.startswith("flliper.") else None)
    parts = qual.split(".")
    for i, part in enumerate(parts) if obj is not None else ():
        code = getattr(inspect.unwrap(obj), "__code__", None) if callable(obj) and not isinstance(obj, type) else None
        if code is not None:                                        # inside a function: the rest of the path is nested code
            for q in parts[i:]:
                code = next((c for c in code.co_consts if isinstance(c, type(find.__code__)) and c.co_name == q), None)
                if code is None:
                    return None
            return code
        obj = inspect.getattr_static(obj, part, None)
        obj = getattr(obj, "__func__", obj)                         # a classmethod / staticmethod
    obj = inspect.unwrap(obj) if callable(obj) else None
    code = getattr(obj, "__code__", None)
    return None if code is None or inspect.isgeneratorfunction(obj) or inspect.iscoroutinefunction(obj) else code


def _begin(want: Order) -> bool:
    mon = getattr(sys, "monitoring", None)
    tool = next((i for i in (3, 4) if mon is not None and mon.get_tool(i) is None), None)
    if tool is None:
        logger.warning("%s off: %s", MARK, "this Python has no sys.monitoring" if mon is None else "no free monitoring slot")
        return False
    names = tuple(dict.fromkeys(SEAMS + want.more))
    codes = {c: n.split(":", 1)[1] for n, c in ((n, find(n)) for n in names) if c is not None}
    ev, me, clock, ident = _ST["ev"], threading.get_ident(), time.perf_counter_ns, threading.get_ident
    ev.clear()

    def on_start(code: Any, _at: int) -> None:
        if ident() == me:
            ev.append((clock(), code, 1))

    def on_return(code: Any, _at: int, _value: Any) -> None:
        if ident() == me:
            ev.append((clock(), code, 0))

    mon.use_tool_id(tool, TOOL)
    now = time.monotonic()
    _ST.update(have=want, tool=tool, codes=codes, until=now + want.seconds, t_on=now, still=now, taken=0, t0=None, launch=None)   # from here on _finish undoes it
    mon.register_callback(tool, mon.events.PY_START, on_start)
    mon.register_callback(tool, mon.events.PY_RETURN, on_return)
    for c in codes:
        mon.set_local_events(tool, c, mon.events.PY_START | mon.events.PY_RETURN)
    logger.info("%s begins: the next %d prefill pass(es) of %d to %d rows, at most %.0f s; %d of %d named functions timed on this thread, nothing else is slowed",
                MARK, want.passes, want.lo, want.hi, want.seconds, len(codes), len(names))
    return True


def _finish(why: str) -> None:
    """Every event off, the slot free: nothing of a measurement outlives this."""
    have, tool = _ST["have"], _ST["tool"]
    mon = getattr(sys, "monitoring", None)
    if tool is not None and mon is not None and mon.get_tool(tool) == TOOL:
        for c in _ST["codes"]:
            mon.set_local_events(tool, c, 0)
        mon.register_callback(tool, mon.events.PY_START, None)
        mon.register_callback(tool, mon.events.PY_RETURN, None)
        mon.free_tool_id(tool)
    taken, t_on = _ST["taken"], _ST["t_on"]
    _ST.update(have=None, tool=None, codes={}, t0=None, launch=None)
    _ST["ev"].clear()
    if have is not None:
        _ST["ended"] = time.monotonic()
        logger.info("%s ends after %.1f s: %s, %d of %d pass(es) taken", MARK, time.monotonic() - t_on, why, taken, have.passes)


def top() -> None:
    """The loop's top, while LIVE[0]: follows the switch, keeps the limits, starts an iteration."""
    try:
        want, have = _ST["want"], _ST["have"]
        if want is None or want is not have:
            if have is not None:
                _finish("another order" if want is not None else "switched off")
            if want is None or not _begin(want):
                _rest(want)
                return
        now = time.monotonic()
        if now > _ST["until"]:
            _finish("its time is up")
            _rest(want)
            return
        if now - _ST["still"] >= STILL_S:
            _ST["still"] = now
            logger.info("%s still on after %.0f s: %d of %d pass(es) taken", MARK, now - _ST["t_on"], _ST["taken"], _ST["have"].passes)
        _ST["ev"].clear()
        _ST["t0"] = time.perf_counter_ns()
    except Exception as e:  # noqa: BLE001 -- a measuring aid never stops the loop
        _give_up(e)


def bottom(batch: Any) -> Optional[str]:
    """The loop's bottom, while LIVE[0]: the iteration is kept when it launched a pass in range, and the next one with it."""
    try:
        have, t0 = _ST["have"], _ST["t0"]
        if have is None or t0 is None:                              # nothing on, or an order that came inside this iteration
            return None
        t1, ev, was = time.perf_counter_ns(), list(_ST["ev"]), _ST["launch"]
        _ST["t0"] = _ST["launch"] = None
        rows = _rows(batch)
        if was is None:
            if have.lo <= rows <= have.hi:
                _ST["launch"] = (rows, t0, t1, ev)
            return None
        _ST["taken"] += 1
        path = _write(was, (t0, t1, ev))
        if _ST["taken"] >= have.passes:
            _finish("all taken")
            _rest(have)
        return path
    except Exception as e:  # noqa: BLE001
        _give_up(e)
        return None


def _rest(done: Optional[Order]) -> None:
    """Back to one list read an iteration, unless the switch thread brought another order meanwhile."""
    if _ST["want"] is done:
        _ST["want"] = None
    LIVE[0] = 0
    if _ST["want"] is not None:
        LIVE[0] = 1


def _give_up(e: BaseException) -> None:
    logger.warning("%s off: %s: %s", MARK, type(e).__name__, e)
    try:
        _finish("an error")
    except Exception:  # noqa: BLE001
        logger.warning("%s: its events could not be taken off", MARK, exc_info=True)
    finally:
        _ST.update(have=None, want=None)
        LIVE[0] = 0


# ---------------------------------------------------------------------------------------------------- what comes out
def _rows(batch: Any) -> int:
    mode = getattr(batch, "forward_mode", None)
    if batch is None or mode is None or not mode.is_extend():
        return 0
    return int(sum(getattr(batch, "extend_lens", None) or ()))


def tree(ev: List[Tuple[int, Any, int]], t1: int, names: Dict[Any, str]) -> List[Tuple[Tuple[str, ...], int, float, float]]:
    """(the way to it, calls, ms inside, ms of its own) in order of first appearance. A call that left by an exception has no end of its own: it ends with the iteration.
    Calls that overlap instead of nesting (the wide pass's two halves take turns on one thread) keep their own start and end each."""
    out: Dict[Tuple[str, ...], List[float]] = {}
    stack: List[List[Any]] = []                                    # [code, start, way, ns of the timed calls inside]

    def leave(i: int, at: int) -> None:
        c = stack.pop(i)
        o = out[c[2]]
        o[1] += at - c[1]
        o[2] += at - c[1] - c[3]
        if i:
            stack[i - 1][3] += at - c[1]

    for t, code, start in ev:
        if start:
            way = (stack[-1][2] if stack else ()) + (names.get(code, "?"),)
            out.setdefault(way, [0, 0.0, 0.0])[0] += 1
            stack.append([code, t, way, 0])
        else:
            i = next((k for k in range(len(stack) - 1, -1, -1) if stack[k][0] is code), None)
            if i is not None:                                       # else: it was entered before the iteration began
                leave(i, t)
    while stack:
        leave(len(stack) - 1, t1)
    return [(w, int(n), a / 1e6, b / 1e6) for w, (n, a, b) in out.items()]


def text(ev: List[Tuple[int, Any, int]], t0: int, t1: int, names: Dict[Any, str]) -> str:
    rows = tree(ev, t1, names)
    inside = sum(a for w, _n, a, _b in rows if len(w) == 1)
    lines = ["      ms    own ms  calls"]
    lines += [f"{a:9.2f} {b:9.2f} {n:6d}  {'  ' * (len(w) - 1)}{w[-1]}" for w, n, a, b in rows]
    return "\n".join(lines + [f"{(t1 - t0) / 1e6 - inside:9.2f}                   in none of the named functions"])


def short(ev: List[Tuple[int, Any, int]], t1: int, names: Dict[Any, str], top_n: int = 6) -> str:
    own: Dict[str, float] = {}
    for w, _n, _a, b in tree(ev, t1, names):
        k = w[-1].rsplit(".", 1)[-1]
        own[k] = own.get(k, 0.0) + b
    return ", ".join(f"{k} {v:.1f}" for k, v in sorted(own.items(), key=lambda x: -x[1])[:top_n])


def _write(launch: Tuple[int, int, int, list], result: Tuple[int, int, list]) -> str:
    rows, a0, a1, aev = launch
    b0, b1, bev = result
    names = _ST["codes"]
    _ST["n"] += 1
    path = os.path.join(folder(), f"pass-profile-{time.strftime('%m%d_%H%M%S', time.gmtime())}-{_ST['n']}-{rows}rows.txt")
    try:
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            f.write(f"prefill pass of {rows} rows; wall ms on the scheduler's thread, only the named functions are timed\n\n==== the iteration that launched it: {(a1 - a0) / 1e6:.1f} ms\n"
                    f"{text(aev, a0, a1, names)}\n\n==== the next iteration (its result): {(b1 - b0) / 1e6:.1f} ms\n{text(bev, b0, b1, names)}\n")
        os.replace(path + ".tmp", path)
    except OSError as e:
        logger.warning("%s file not written: %s: %s", MARK, type(e).__name__, e)
    logger.info("%s %d rows: launch iteration %.1f ms (own ms: %s) | next %.1f ms (%s) -> %s; %d of %d", MARK, rows, (a1 - a0) / 1e6, short(aev, a1, names), (b1 - b0) / 1e6,
                short(bev, b1, names), path, _ST["taken"], _ST["have"].passes)
    return path


def reset_for_tests() -> None:
    _finish("test")
    _ST.update(want=None, have=None, n=0, taken=0, ended=None)
    LIVE[0] = 0
