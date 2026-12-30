# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PFDENSE: the Form B host's prefill dense layers split per sub-step (formhp-pfdense-1027).

Since f8e2ad38e6 a prefill chunk's dense part grew (f8e2 round 222 8212 rows: dense_card_ms 325.2,
between_host_ms 218.2; formb84 7b5337f398 round 3155 8768 rows: 429.2 / 326.4) and no instrument said in which sub-step --
FORMHP-DENSECLOCK(-FINE) times the DECODE verify graph only. This one hooks every decoder layer and its direct children
(linear_attn / self_attn, mlp incl. the MoE window, norms, ple, ...) of the host's model: per child the card's ms (CUDA
events) and the host thread's ms (perf_counter); ``other`` = the layer less its children (the HC mixing / prepare / post
steps that are methods, not modules). Sampled: every ``FLLIPER_FORMHP_PFDENSE_EVERY``-th prefill pass of at least
``MIN_ROWS`` rows (default 8; 0 = off), one synchronize at the pass end. Inactive passes cost one flag check per hook.
The chunk wavefront runs two ranges in child contexts: the open intervals are kept per context (ContextVar), so A and B pair
correctly; their intervals may overlap in time -- the line SUMS them (named).

nemochonk-1219 (p1): a model whose Form B view ``layers`` is one entry per MoE ordinal, not its decoder stack (Mistral Large 5: 28
MoE views over 40 blocks), names the stack as ``decoder_layers``; that list is hooked instead. A MoE window that runs INSIDE a hooked
child (a MoE module with a forward of its own) is that child's time: it is not taken off ``other`` a second time.
"""

from __future__ import annotations

import contextvars
import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple

import torch

logger = logging.getLogger(__name__)

MARK = "FORMHP-PFDENSE"
MIN_ROWS = 1024
EVERY_DEFAULT = 8

_OPEN: contextvars.ContextVar = contextvars.ContextVar("formhp_pfdense_open", default=None)
#: internal record key: the share of ``moe.window`` that ran inside a hooked child (never printed)
_WINDOW_IN_CHILD = "moe.window@child"


def every() -> int:
    try:
        from flliper.srt.environ import envs

        return max(0, int(envs.FLLIPER_FORMHP_PFDENSE_EVERY.get()))
    except Exception:  # noqa: BLE001 -- unit context: the env or the default
        return max(0, int(os.environ.get("FLLIPER_FORMHP_PFDENSE_EVERY", EVERY_DEFAULT)))


class PfDense:
    def __init__(self, cuda: Optional[bool] = None, emit=None):
        self.cuda = torch.cuda.is_available() if cuda is None else bool(cuda)
        self.emit = emit if emit is not None else logger.info
        self.active = False
        self.passes = 0
        self.sampled = 0
        self.rows = 0
        self._rec: List[Tuple[str, Any, Any, float, float]] = []
        self._handles: List[Any] = []
        self.layers = 0
        self._layer_ids: set = set()   # id() of the hooked decoder layers (a span opened under any OTHER open module is inside a child)

    # -- install --------------------------------------------------------------------------------------------------
    def install(self, inner: Any) -> int:
        """Hooks on every decoder layer (``inner.decoder_layers`` when the model names its stack apart from the Form B view, else
        ``inner.layers[i]``) and each of its direct children. Returns the hooked layers."""
        layers = getattr(inner, "decoder_layers", None)
        if layers is None:
            layers = getattr(inner, "layers", None)
        if layers is None:
            return 0
        n = 0
        for i, layer in enumerate(layers):
            self._layer_ids.add(id(layer))
            kind = "attn" if "Attention" in type(layer).__name__ else ("lin" if "Linear" in type(layer).__name__ else "layer")
            self._hook(layer, f"{kind}.layer", i)
            for name, child in layer.named_children():
                self._hook(child, f"{kind}.{name}", i)
            n += 1
        self.layers = n
        return n

    def _hook(self, mod: Any, key: str, layer: int) -> None:
        def pre(_m, _args):
            if not self.active:
                return
            st = _OPEN.get()
            if st is None:
                st = {}
                _OPEN.set(st)
            ev = None
            if self.cuda:
                ev = torch.cuda.Event(enable_timing=True)
                ev.record()
            st.setdefault(id(_m), []).append((ev, time.perf_counter()))

        def post(_m, _args, _out):
            if not self.active:
                return
            st = _OPEN.get()
            if not st or not st.get(id(_m)):
                return
            ev0, t0 = st[id(_m)].pop()
            ev1 = None
            if self.cuda:
                ev1 = torch.cuda.Event(enable_timing=True)
                ev1.record()
            self._rec.append((key, ev0, ev1, t0, time.perf_counter()))

        self._handles.append(mod.register_forward_pre_hook(pre))
        self._handles.append(mod.register_forward_hook(post))

    # -- explicit spans (formhp-pfmoe-1028) ------------------------------------------------------------------------
    def span_begin(self) -> Optional[Tuple[Any, float]]:
        """The MoE window is a method call inside the decoder layer (no ``mlp`` module forward on the Form B host), so no hook
        sees it: the window opens an explicit span. None while the pass is not sampled (one flag check)."""
        if not self.active:
            return None
        ev = None
        if self.cuda:
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
        return ev, time.perf_counter()

    def span_end(self, tok: Optional[Tuple[Any, float]], key: str = "moe.window") -> None:
        if tok is None or not self.active:
            return
        ev1 = None
        if self.cuda:
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
        t1 = time.perf_counter()
        self._rec.append((key, tok[0], ev1, tok[1], t1))
        if key == "moe.window" and self._inside_child():
            self._rec.append((_WINDOW_IN_CHILD, tok[0], ev1, tok[1], t1))

    def _inside_child(self) -> bool:
        """A hooked module that is NOT a decoder layer is open in this context: the span runs inside that child's forward."""
        st = _OPEN.get()
        return bool(st) and any(v and k not in self._layer_ids for k, v in st.items())

    # -- a prefill pass -------------------------------------------------------------------------------------------
    def begin(self, rows: int) -> bool:
        """Before a prefill forward of ``rows`` rows (the decided width): sample it or not."""
        self.active = False
        if self.layers <= 0 or int(rows) < MIN_ROWS:
            return False
        n = every()
        if n <= 0:
            return False
        self.passes += 1
        if (self.passes - 1) % n:
            return False
        self._rec = []
        self.rows = int(rows)
        self.active = True
        return True

    def end(self, rows: Optional[int] = None) -> Optional[str]:
        """After the forward: resolve, emit one line, deactivate. None when the pass was not sampled."""
        if not self.active:
            return None
        self.active = False
        rec, self._rec = self._rec, []
        if self.cuda:
            # formhp-pdconc1b-ts-1029: every span event is on the CURRENT stream -- wait for it only (switch off: device sync)
            from flliper.srt.formhp_pdconc_tsafe import stream_sync

            stream_sync()
        card: Dict[str, float] = {}
        host: Dict[str, float] = {}
        calls: Dict[str, int] = {}
        for key, ev0, ev1, t0, t1 in rec:
            c = float(ev0.elapsed_time(ev1)) if (ev0 is not None and ev1 is not None) else (t1 - t0) * 1000.0
            card[key] = card.get(key, 0.0) + c
            host[key] = host.get(key, 0.0) + (t1 - t0) * 1000.0
            calls[key] = calls.get(key, 0) + 1
        win_in_child_c = card.pop(_WINDOW_IN_CHILD, 0.0)   # the part of moe.window a hooked child's interval already holds
        win_in_child_h = host.pop(_WINDOW_IN_CHILD, 0.0)
        calls.pop(_WINDOW_IN_CHILD, None)
        for kind in ("attn", "lin", "layer"):
            tot = card.get(f"{kind}.layer")
            if tot is None:
                continue
            kids_c = sum(v for k, v in card.items() if k.startswith(kind + ".") and k != f"{kind}.layer")
            kids_h = sum(v for k, v in host.items() if k.startswith(kind + ".") and k != f"{kind}.layer")
            card[f"{kind}.other"] = max(0.0, tot - kids_c)
            host[f"{kind}.other"] = max(0.0, host.get(f"{kind}.layer", 0.0) - kids_h)
        # formhp-pfmoe-1028: the MoE window runs inside the layer (no child module), so it sits in ``*.other``; the line names the
        # rest of ``other`` without it (HC mixing / prepare / post)
        if "moe.window" in card:
            oth_c = sum(card.get(f"{k}.other", 0.0) for k in ("attn", "lin", "layer"))
            oth_h = sum(host.get(f"{k}.other", 0.0) for k in ("attn", "lin", "layer"))
            card["other_ex_moe"] = max(0.0, oth_c - max(0.0, card["moe.window"] - win_in_child_c))
            host["other_ex_moe"] = max(0.0, oth_h - max(0.0, host.get("moe.window", 0.0) - win_in_child_h))
        # formhp-hcfuse-1031: the hyper-connection kernels carry explicit ``hc.*`` spans (hyperconnection.py): what part of other_ex_moe they are
        hc_keys = [k for k in card if k.startswith("hc.")]
        if hc_keys and "other_ex_moe" in card:
            card["hc.total"] = sum(card[k] for k in hc_keys)
            host["hc.total"] = sum(host.get(k, 0.0) for k in hc_keys)
            card["other_ex_moe_ex_hc"] = max(0.0, card["other_ex_moe"] - card["hc.total"])
            host["other_ex_moe_ex_hc"] = max(0.0, host["other_ex_moe"] - host["hc.total"])
        self.sampled += 1
        keys = sorted((k for k in card if not k.endswith(".layer")), key=lambda k: -card[k])
        layer_c = sum(card.get(f"{k}.layer", 0.0) for k in ("attn", "lin", "layer"))
        layer_h = sum(host.get(f"{k}.layer", 0.0) for k in ("attn", "lin", "layer"))
        line = (f"{MARK} rows={int(rows if rows is not None else self.rows)} layers={self.layers} layers_card_ms={layer_c:.1f} "
                f"layers_host_ms={layer_h:.1f} "
                + " ".join(f"{k}={card[k]:.1f}/{host.get(k, 0.0):.1f}" for k in keys)
                + f" sampled={self.sampled}/{self.passes} (per decoder-layer child of the host's model, summed over the pass: "
                f"card ms (CUDA events) / host-thread ms; mlp includes the MoE window; moe.window = the Form B MoE window (explicit span); "
                f"other = the layer less its children, other_ex_moe = other less moe.window (HC mixing, prepare/post; a window inside a hooked child is that child's), hc.* = explicit spans of the hyper-connection steps (hc.total = their sum, other_ex_moe_ex_hc = the rest); the wavefront's two ranges are summed, not unioned)")
        try:
            self.emit(line)
        except Exception:  # noqa: BLE001
            pass
        return line


_PFDENSE: Optional[PfDense] = None


def sp_begin() -> Optional[Tuple[Any, float]]:
    """formhp-hcfuse-1031: an explicit span from code that has no handle on the instrument (the hyper-connection kernels). None unless
    the running prefill pass is sampled: one global load and one flag check."""
    p = _PFDENSE
    return p.span_begin() if (p is not None and p.active) else None


def sp_end(tok: Optional[Tuple[Any, float]], key: str) -> None:
    if tok is not None and _PFDENSE is not None:
        _PFDENSE.span_end(tok, key)


def install(inner: Any) -> Optional[PfDense]:
    global _PFDENSE
    if every() <= 0:
        return None
    _PFDENSE = PfDense()
    n = _PFDENSE.install(inner)
    logger.info("%s on: %d decoder layers hooked (every %d-th prefill pass >= %d rows sampled; FLLIPER_FORMHP_PFDENSE_EVERY=0 "
                "= off)", MARK, n, every(), MIN_ROWS)
    return _PFDENSE


def installed() -> Optional[PfDense]:
    return _PFDENSE
