"""formhp-pf2b-runner-1108 S1f (part 2): DENSE SHELLS on the worker ranks -- the place a stage's dense module takes on a 3080 rank, filled by
the place swap for an episode and emptied after it (S1f).

Today a Form B worker (3080 rank) builds experts + router only; every dense module of a decoder layer is a ``HostOnlyModule``
(form_a_construction.skip_on_worker): no parameters, any use raises. For the stage pipeline a 3080 must run the dense of its layer range --
but only DURING an episode (its VRAM belongs to its experts outside it; no reservation outside the prefill).

A ``StageShell`` IS a HostOnlyModule (no parameters, no buffers, use raises -- the boot, the VRAM census and every refusal are unchanged)
that remembers which module it stands for (kind, layer, prefix). At an episode's start the runner MATERIALIZES the shells of the stage's
layers (``materialize_shells``: the factory builds the real module on the card and loads the weights the place swap brought -- P2P from the
5090, formhp_pf2b_swap), at its end it puts the shells back (``dematerialize_shells``) and the memory goes back to the experts.
The V100 stages do NOT use this (the V100 peer is import-free, python -I; its stage kernels are the 1Cat ones).

Switch ``FLLIPER_FORMHP_PF2B_SHELLS`` (default ON): with it off the worker builds plain HostOnlyModules exactly as before.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import re
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Tuple

from torch import nn

from flliper.srt.form_a_construction import HostOnlyModule

ENV = "FLLIPER_FORMHP_PF2B_SHELLS"
#: pf2b-prefill-1111 part 2: the place swap does not move derivable RoPE caches (see is_derivable_rope_buffer); 0 = the old strict transfer
ROPE_SKIP_ENV = "FLLIPER_FORMHP_PF2B_ROPECACHE_SKIP"
#: the module kinds a stage runs for its layers (the dense of a decoder layer); embed / lm_head / draft / vision stay host-only
STAGE_KINDS = ("self_attn", "linear_attn", "o_proj", "hyper_connection", "ple", "norm", "shared_expert")
_LAYER = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")


def shells_on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def rope_cache_skip_on() -> bool:
    return str(os.environ.get(ROPE_SKIP_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def is_derivable_rope_buffer(name: str) -> bool:
    """pf2b-prefill-1111 part 2: a RoPE cos/sin cache is DERIVABLE from the module's config (base, theta, scaling) -- it is not a learned
    weight. The host's indexer carries its attention layer's rotary_emb (build_qsa_indexer(rotary_emb=self.rotary_emb)), so the cache rides
    in the indexer site's named_buffers as 'rotary_emb.cos_sin_cache': 640 MiB at the 1M ceiling, never fittable contiguously into the 3080's
    expert arena (boot int9 065038, episodes 23/36: 'no layer can free 671094784 contiguous bytes'). vLLM registers the same cache
    persistent=False and never transfers it; the receiving stage fills its own lazy reserve (formhp_pf2b_stagesvc's ARM rope step, the same
    _ensure_cos_sin_cache_length the host's ModelRunner calls per batch). Every cos_sin_cache buffer in this tree is such a table."""
    return str(name).rsplit(".", 1)[-1] == "cos_sin_cache"


def host_attn_rank() -> int:
    """The attention-TP rank of the HOST in the installed role plan (Form B: the 5090, rank 0; uneven TP 1,0,0 gives it every head). A stage
    built on a worker takes THIS rank's shard -- the worker's own is width 0 (the F11 backstop)."""
    try:
        from flliper.srt import rank_role as _rr

        plan = getattr(_rr, "_INSTALLED_PLAN", None)
        return int(plan.host_rank()) if plan is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def layer_of(prefix: str) -> Optional[int]:
    m = _LAYER.search(str(prefix or ""))
    return int(m.group(1)) if m else None


_BUILDING: contextvars.ContextVar[bool] = contextvars.ContextVar("pf2b_stage_build", default=False)


@contextlib.contextmanager
def stage_build(dtype: Any = None, device: Any = None):
    """Inside it a worker BUILDS a stage module for real (skip_on_worker returns None for the module and everything it constructs inside).

    formhp-pf2bswmm-1110: the model's own construction runs under ``set_default_torch_dtype(model dtype)`` and ``torch.device(card)``
    (model_loader.loader); an episode's stage build runs long after, in the plain process defaults (float32, CPU) -- the stage modules would
    be built float32 on the CPU while the host's tensors the place swap brought are bf16 on the card (``_typed``: "dense view ... B < ... B of the
    built tensor"). ``dtype`` / ``device`` give the build the same defaults (restored on exit, also on an exception)."""
    import torch

    tok = _BUILDING.set(True)
    old = torch.get_default_dtype()
    try:
        with contextlib.ExitStack() as st:
            if dtype is not None:
                torch.set_default_dtype(dtype)
                st.callback(torch.set_default_dtype, old)
            if device is not None:
                st.enter_context(torch.device(device))
            yield
    finally:
        _BUILDING.reset(tok)


def stage_building() -> bool:
    return bool(_BUILDING.get())


@contextlib.contextmanager
def stage_parallel():
    """formhp-pf2b-layerbound-1121 (17): the parallel view a STAGE has on a worker -- the attention-TP rank is the HOST's (uneven TP 1,0,0,..: the host owns every
    head, a worker's own shard is width 0). Everything a stage builds and runs outside its modules' constructors reads ``get_parallel()`` too: the attention
    backend of the stage runner (device Z1B42, both 3080s: 'ARM step stage runner: ZeroDivisionError'), the kernels' head maps, the state pools. One
    override (runtime_context.ParallelContext.override, a context variable: it holds for THIS thread's block only -- the ARM's build, a stage pass's thread), so
    the card's own rounds beside it keep the worker's view. No role plan / an unreadable context: nothing is overridden."""
    try:
        from flliper.srt.runtime_context import get_parallel

        cm = get_parallel().override(attn_tp_rank=int(host_attn_rank()))
    except Exception:  # noqa: BLE001
        cm = contextlib.nullcontext()
    with cm:
        yield


class StageShell(HostOnlyModule):
    """A HostOnlyModule that knows the module it stands for; ``materialize_shells`` swaps it for the real one during an episode. ``build`` =
    the construction site's own constructor (a closure over its config / quant config / prefix), never called at boot."""

    def __init__(self, kind: str, prefix: str, layer: int, build: Optional[Callable[[], nn.Module]] = None) -> None:
        super().__init__(kind, prefix)
        self.layer = int(layer)
        object.__setattr__(self, "_pf2b_build", build)

    @property
    def build(self) -> Optional[Callable[[], nn.Module]]:
        return object.__getattribute__(self, "_pf2b_build")


def shell_for(kind: str, prefix: str, build: Optional[Callable[[], nn.Module]] = None) -> Optional[StageShell]:
    """The shell a worker puts in place of a host-only module, or None (then a plain HostOnlyModule): a stage kind of a decoder layer."""
    if not shells_on() or kind not in STAGE_KINDS:
        return None
    layer = layer_of(prefix)
    return None if layer is None else StageShell(kind, prefix, layer, build)


class StageWeightMismatch(ValueError):
    pass


def load_swapped(module: nn.Module, weights: Mapping[str, Any]) -> int:
    """Copy the place swap's tensors (by parameter / buffer name, relative to the module) into a freshly built stage module. A shape or name
    mismatch raises naming the tensor -- the host's module and the worker's must be the SAME geometry (open point for the first card test:
    a worker's attention-TP width is 0 in the role plan; the stage build must use the host's full width)."""
    own = dict(module.named_parameters())
    own.update(dict(module.named_buffers()))
    # pf2b-prefill-1111 part 2: derivable RoPE caches are not swapped (the stage fills its own lazy reserve at the ARM); skip them on BOTH
    # sides -- the built module's reserve has another shape than the host's filled cache, the strict match would refuse every QSA stage.
    skip = rope_cache_skip_on()
    n = 0
    for name, src in weights.items():
        if skip and is_derivable_rope_buffer(name):
            continue
        if name not in own:
            raise StageWeightMismatch(f"swapped tensor {name!r} has no counterpart in the built stage module ({type(module).__name__})")
        dst = own[name]
        if tuple(dst.shape) != tuple(src.shape) or dst.dtype != src.dtype:
            raise StageWeightMismatch(f"{name}: built {tuple(dst.shape)} {dst.dtype} vs swapped {tuple(src.shape)} {src.dtype}")
        with __import__("torch").no_grad():
            dst.copy_(src, non_blocking=True)
        n += 1
    missing = [k for k in own if k not in weights and not (skip and is_derivable_rope_buffer(k))]
    if missing:
        raise StageWeightMismatch(f"the swap brought no tensor for {missing[:6]}{' ...' if len(missing) > 6 else ''}")
    return n


def _shells(model: nn.Module) -> List[Tuple[nn.Module, str, StageShell]]:
    out = []
    for parent in model.modules():
        for name, child in list(parent.named_children()):
            if isinstance(child, StageShell):
                out.append((parent, name, child))
    return out


Factory = Callable[[str, int, str], nn.Module]


def materialize_shells(model: nn.Module, layers: Iterable[int], factory: Optional[Factory] = None,
                       weights: Optional[Mapping[str, Mapping[str, Any]]] = None, *, dtype: Any = None, device: Any = None
                       ) -> Dict[Tuple[int, str], nn.Module]:
    """Swap every shell of ``layers`` for the real module: ``factory(kind, layer, prefix)`` when given, else the shell's own ``build`` run
    inside ``stage_build()`` (the construction site's constructor); then the place swap's tensors (``weights[prefix]``: name -> tensor) are
    copied in (``load_swapped``). Returns the materialized modules by (layer, prefix); the shells stay on them for dematerialize."""
    want = {int(x) for x in layers}
    out: Dict[Tuple[int, str], nn.Module] = {}
    entered = set()
    for parent, name, sh in _shells(model):
        if sh.layer in want:
            if id(parent) not in entered and hasattr(parent, "pf2b_enter_stage"):
                parent.pf2b_enter_stage()          # the layer's own attention geometry becomes the host's for the episode
                entered.add(id(parent))
            if factory is not None:
                real = factory(sh.kind, sh.layer, sh.prefix)
            elif sh.build is not None:
                with stage_build(dtype, device):
                    real = sh.build()
            else:
                raise StageWeightMismatch(f"shell {sh.prefix!r} ({sh.kind}) has no build and no factory was given")
            if weights is not None and sh.prefix in weights:
                load_swapped(real, weights[sh.prefix])
            object.__setattr__(real, "_pf2b_shell", sh)
            setattr(parent, name, real)
            out[(sh.layer, sh.prefix)] = real
    return out


def dematerialize_shells(model: nn.Module) -> int:
    """Put every materialized module's shell back (episode end: the weights are released with the module). Returns how many."""
    n = 0
    for parent in model.modules():
        left = False
        for name, child in list(parent.named_children()):
            sh = getattr(child, "_pf2b_shell", None)
            if isinstance(sh, StageShell):
                setattr(parent, name, sh)
                n += 1
                left = True
        if left and hasattr(parent, "pf2b_leave_stage"):
            parent.pf2b_leave_stage()
    return n
