# SPDX-License-Identifier: Apache-2.0
"""qwen-v100-1223: a card that is host memory -- so a test can send the REAL start-up code of the exchange (CudaGraphBackend.bind_window, attach_peer_graph) down its ``cuda`` path without a GPU.

  * ``card(monkeypatch)``: what is made on / moved to ``cuda`` is a CPU tensor that says it is on ``cuda:0``; streams, events and synchronize do nothing. The code under test is not touched.
  * ``CardLib(sim)``: the launchers under their REAL names, each running the same kernel body in the host simulation (formhp_xchg_sim.cpp); every other name is the simulation library's own.
    ``log`` holds the launches in order.

Why it exists: on 23.12. a boot died in code every test had only seen with a stand-in class."""
from __future__ import annotations

import contextlib
import ctypes
from typing import Any, List, Tuple

import torch
from torch.overrides import TorchFunctionMode

CARD = torch.device("cuda", 0)
vp, i32, u32 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32
_DEVICE, _IS_CUDA = torch.Tensor.device, torch.Tensor.is_cuda                                     # the getters: asked for with func.__self__


def _on_card(d: Any) -> bool:
    return isinstance(d, (str, torch.device)) and str(d).startswith("cuda")


def mark(t: torch.Tensor) -> torch.Tensor:
    t._on_card = True
    return t


def marked(t: Any) -> bool:
    return isinstance(t, torch.Tensor) and bool(t.__dict__.get("_on_card", False))


class CardMode(TorchFunctionMode):
    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = dict(kwargs or {})
        name, getter = getattr(func, "__name__", ""), getattr(func, "__self__", None)
        if name == "__get__" and (getter is _DEVICE or getter is _IS_CUDA):
            return (CARD if getter is _DEVICE else True) if marked(args[0]) else func(*args, **kwargs)
        if name == "pin_memory":
            return args[0]
        if name == "cpu":
            return args[0].clone()                                                      # leaving the card is a copy, always
        asked = kwargs.get("device")
        to_card, to_host = _on_card(asked), asked is not None and not _on_card(asked)
        if to_card:
            kwargs["device"] = "cpu"
        if kwargs.get("pin_memory"):
            kwargs["pin_memory"] = False
        if name == "to":
            to_card = to_card or any(_on_card(a) for a in args[1:])
            to_host = to_host or any(isinstance(a, (str, torch.device)) and not _on_card(a) for a in args[1:])
            args = tuple("cpu" if _on_card(a) else a for a in args)
        out = func(*args, **kwargs)
        if not isinstance(out, torch.Tensor) or (args and out is args[0] and not (to_card or to_host)):
            return out                                                                  # in place: the tensor stays where it is
        if name == "to" and out is args[0] and to_card != marked(out):
            out = out.clone()
        if to_card or (not to_host and any(marked(a) for a in args)):
            mark(out)
        return out


class _Stream:
    cuda_stream = 0

    def __init__(self, *a: Any, **kw: Any):
        pass

    def synchronize(self) -> None:
        pass

    def wait_event(self, ev: Any) -> None:
        pass

    def wait_stream(self, s: Any) -> None:
        pass


class _Event:
    cuda_event = 0

    def __init__(self, *a: Any, **kw: Any):
        pass

    def record(self, stream: Any = None) -> None:
        pass

    def query(self) -> bool:
        return True

    def synchronize(self) -> None:
        pass

    def wait(self, stream: Any = None) -> None:
        pass


@contextlib.contextmanager
def card(monkeypatch: Any):
    from flliper.srt.layers.moe import formhp_graph_ops, formhp_peer_order, formhp_prefill_compact as compact

    monkeypatch.setattr(formhp_peer_order, "writes_ordering", lambda ordinal: 100)                    # a 5090's word
    monkeypatch.setattr(formhp_graph_ops, "tail_quick_race", lambda way, **kw: [(8, 12.0, 4.0)])      # there is no clock here: the boot's race of the two tails ends as it should on a card
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a, **kw: None)
    monkeypatch.setattr(torch.cuda, "Stream", _Stream)
    monkeypatch.setattr(torch.cuda, "Event", _Event)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a: _Stream())
    monkeypatch.setattr(compact, "device_window", lambda ptr, n, device: mark(torch.frombuffer((ctypes.c_ubyte * n).from_address(ptr), dtype=torch.uint8)))
    with CardMode():
        yield CARD


def _arr(ptr: int, ct: Any, n: int) -> Any:
    return (ct * n).from_address(ptr)


class CardLib:
    """See the module text. ``partners`` = 2 (the reference pair's kernels) or more (the N-partner twins); ``threads`` = the simulated block; ``fail`` = {launcher name: return code} (a launch the
    driver refuses)."""

    def __init__(self, sim: Any, *, partners: int = 4, threads: int = 64, fail: Any = None):
        from flliper.srt import formhp_peer_graph as pg
        from flliper.srt.layers.moe import formhp_graph_ops as ops

        self._sim, self.log, self.fail = sim, [], dict(fail or {})
        X, D, P, X2 = ops.XchgEndpointNC, ops.DoorEndpointC, pg.PeerEndpointC, ops.XchgEndpointC
        types = {
            "formhp_sim_count_selftest": [vp, u32, vp, u32, vp, i32], "formhp_sim_put_skip": [X2, vp, vp, vp, i32, i32, vp, u32, vp, i32], "formhp_sim_wait_add_skip": [X2, vp, i32, i32, i32, vp, i32],
            "formhp_sim_putdoor_skip": [X2, D, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, i32, i32],
            "formhp_sim_putgrid": [X2, D, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32],
            "formhp_sim_tail": [X2, D, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32], "formhp_sim_peer_arm_wait": [P, vp, vp, vp, i32, i32, vp, vp, i32],
            "formhp_sim_peer_classify": [pg.PeerClassifyC, vp, vp, i32, i32, i32],
            "formhp_simn_count_selftest": [vp, u32, vp, u32, vp, i32, i32], "formhp_simn_put": [X, vp, vp, vp, i32, i32, i32], "formhp_simn_wait_add": [X, vp, i32, i32, i32, i32],
            "formhp_simn_put_skip": [X, vp, vp, vp, i32, i32, vp, u32, vp, i32], "formhp_simn_wait_add_skip": [X, vp, i32, i32, i32, vp, i32],
            "formhp_simn_putdoor_skip": [X, D, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, i32, i32],
            "formhp_simn_putgrid": [X, D, vp, vp, vp, i32, i32, vp, u32, vp, vp, vp, vp, vp, i32, i32, i32, i32, i32],
            "formhp_simn_tail": [X, D, vp, vp, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32], "formhp_sim_door_store_credit": [D, vp, vp, vp, i32, i32, vp, i32],
            "formhp_simn_tailx": [X, D, vp, vp, vp, i32, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32],
            "formhp_sim_tailx": [X2, D, vp, vp, vp, i32, vp, i32, i32, i32, i32, vp, vp, vp, vp, i32, i32, i32],
            "formhp_sim_door_wait_add_rows_x": [D, i32, i32, vp, vp, vp, i32, i32, i32, vp, vp, i32], "formhp_sim_peer_wait": [P, vp, vp, vp, i32, i32, i32],
            "formhp_sim_peer_put": [P, vp, i32, i32, i32], "formhp_sim_peer_wait_cls": [P, pg.PeerClassifyC, vp, vp, vp, i32, i32, i32],
        }
        for k, v in types.items():
            getattr(sim, k).argtypes = v
        t = int(threads)
        n = {
            "formhp_xchgn_launch_count_selftest": lambda ids, k, tier, e, out, th, np, st: sim.formhp_simn_count_selftest(ids, k, tier, e, out, th, np),
            "formhp_xchgn_launch_put": lambda x, h, ids, w, r, l, st: sim.formhp_simn_put(x, h, ids, w, r, l, t),
            "formhp_xchgn_launch_wait_add": lambda x, tot, r, l, u, st: sim.formhp_simn_wait_add(x, tot, r, l, u, t),
            "formhp_xchgn_launch_put_skip": lambda x, h, ids, w, r, l, tier, e, seat, st: sim.formhp_simn_put_skip(x, h, ids, w, r, l, tier, e, seat, t),
            "formhp_xchgn_launch_wait_add_skip": lambda x, tot, r, l, u, seat, st: sim.formhp_simn_wait_add_skip(x, tot, r, l, u, seat, t),
            "formhp_putdoorn_launch_skip": lambda x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, st: sim.formhp_simn_putdoor_skip(x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, t, 0),
            "formhp_putgridn_launch": lambda x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, gctl, blocks, unroll, keep, st: sim.formhp_simn_putgrid(
                x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, gctl, unroll, keep, 3, t, 0),
            "formhp_tailn_launch": lambda x, d, tot, out, slots, k, r, l, u, seat, cold, dctl, gctl, blocks, st: sim.formhp_simn_tail(
                x, d, tot, out, slots, k, r, l, u, seat, cold, dctl, gctl, 3, t, 0),
            "formhp_tailnx_launch": lambda x, d, tot, out, more, how, slots, k, r, l, u, seat, cold, dctl, gctl, blocks, st: sim.formhp_simn_tailx(
                x, d, tot, out, more, how, slots, k, r, l, u, seat, cold, dctl, gctl, 3, t, 0),
            "formhp_door_launch_store_credit": lambda d, h, ids, w, r, l, dctl, st: sim.formhp_sim_door_store_credit(d, h, ids, w, r, l, dctl, t),
            "formhp_door_launch_wait_add_rows": lambda d, l, er, tot, out, slots, k, r, th, u, cold, dctl, st: sim.formhp_sim_door_wait_add_rows_x(d, l, er, tot, out, slots, k, r, u, cold, dctl, t) and 0,
            "formhp_door_launch_add_rows_selftest": self._add_rows,                      # a kernel of the door's own file: its arithmetic, not its body
            "formhp_xchg_launch_peer_wait": lambda e, h, ids, w, r, l, st: sim.formhp_sim_peer_wait(e, h, ids, w, r, l, t) and 0,
            "formhp_xchg_launch_peer_put": lambda e, part, r, l, st: sim.formhp_sim_peer_put(e, part, r, l, t) and 0,
            "formhp_xchg_launch_peer_wait_cls": lambda e, c, h, ids, w, r, l, st: sim.formhp_sim_peer_wait_cls(e, c, h, ids, w, r, l, t) and 0,
            "formhp_xchg_launch_peer_classify": lambda c, ids, w, k, l, st: sim.formhp_sim_peer_classify(c, ids, w, k, l, t) and 0,
            "formhp_xchg_launch_peer_arm_wait": lambda e, h, ids, w, r, l, arm, started, st: sim.formhp_sim_peer_arm_wait(e, h, ids, w, r, l, arm, started, t) and 0,
            "formhp_xchgn_seat_ctl_words": lambda: ops.SEAT_CTL_WORDS_N, "formhp_door_ctl_words": lambda: ops.DOOR_CTL_WORDS, "formhp_door_rows_max": lambda: 256, "formhp_putdoor_abi": lambda: 1,
            "formhp_grid_abi": lambda buf, k: sim.formhp_sim_grid_abi(buf, k),
        }
        if partners == 2:
            n.update({
                "formhp_xchg_launch_count_selftest": lambda ids, k, tier, e, out, th, st: sim.formhp_sim_count_selftest(ids, k, tier, e, out, th) and 0,
                "formhp_xchg_launch_put_skip": lambda x, h, ids, w, r, l, tier, e, seat, st: sim.formhp_sim_put_skip(x, h, ids, w, r, l, tier, e, seat, t) and 0,
                "formhp_xchg_launch_wait_add_skip": lambda x, tot, r, l, u, seat, st: sim.formhp_sim_wait_add_skip(x, tot, r, l, u, seat, t) and 0,
                "formhp_putdoor_launch_skip": lambda x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, st: sim.formhp_sim_putdoor_skip(
                    x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, t, 0) and 0,
                "formhp_putgrid_launch": lambda x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, gctl, blocks, unroll, keep, st: sim.formhp_sim_putgrid(
                    x, d, h, ids, w, r, l, tier, e, seat, dids, dw, dctl, gctl, unroll, keep, 3, t, 0) and 0,
                "formhp_tail_launch": lambda x, d, tot, out, slots, k, r, l, u, seat, cold, dctl, gctl, blocks, st: sim.formhp_sim_tail(
                    x, d, tot, out, slots, k, r, l, u, seat, cold, dctl, gctl, 3, t, 0) and 0,
                "formhp_tailx_launch": lambda x, d, tot, out, more, how, slots, k, r, l, u, seat, cold, dctl, gctl, blocks, st: sim.formhp_sim_tailx(
                    x, d, tot, out, more, how, slots, k, r, l, u, seat, cold, dctl, gctl, 3, t, 0) and 0,
                "formhp_xchg_seat_ctl_words": lambda: ops.SEAT_CTL_WORDS,
            })
        for legacy in ("formhp_xchg_launch_put_skip", "formhp_xchg_launch_wait_add_skip", "formhp_door_launch_wait_copy_skip"):
            n.setdefault(legacy, lambda *a, _n=legacy: (_ for _ in ()).throw(AssertionError(f"{_n} launched with four partners")))
        for name, fn in n.items():
            setattr(self, name, self._logged(name, fn))

    def _logged(self, name: str, fn: Any) -> Any:
        def launch(*a: Any) -> int:
            self.log.append(name)
            if name in self.fail:
                return int(self.fail[name])
            return int(fn(*a) or 0)

        return launch

    def _add_rows(self, src, total, out, slots, topk, rows, hidden, threads, unroll, stream) -> int:
        n = rows * hidden
        s, t = torch.frombuffer(_arr(src, ctypes.c_float, n), dtype=torch.float32).view(rows, hidden), torch.frombuffer(_arr(total, ctypes.c_float, n), dtype=torch.float32).view(rows, hidden)
        o = torch.frombuffer(_arr(out, ctypes.c_uint16, n), dtype=torch.bfloat16).view(rows, hidden)
        has = (torch.frombuffer(_arr(slots, ctypes.c_int32, rows * topk), dtype=torch.int32).view(rows, topk) >= 0).any(dim=1, keepdim=True)
        t.add_(torch.where(has, s, torch.zeros_like(s)))
        o.copy_(t.to(torch.bfloat16))
        return 0

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_") or not name.startswith("formhp_"):
            raise AttributeError(name)
        if name in self.__dict__.get("fail", {}):
            return lambda *a: int(self.fail[name])
        return getattr(self._sim, name)


class Wire:
    """The transport as the endpoints read it: where every rank's window lies."""

    def __init__(self, windows: Any):
        self.windows = windows

    def graph_window_ptr(self, dst: int) -> int:
        return int(self.windows[dst].data_ptr())

    def route_names(self) -> Any:
        return {p: "bar1" for p in self.windows}


def launches(lib: CardLib, names: Tuple[str, ...]) -> List[str]:
    return [x for x in lib.log if x in names]
