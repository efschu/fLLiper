# SPDX-License-Identifier: Apache-2.0
"""Imports that do not wake a card.

WHY. A process whose CUDA driver is awake (``cuInit``) cannot be forked any more: the child's CUDA is dead. Importing the serving tree wakes it, without a single
kernel being run (measured 27.12.2026 with a stand-in ``libcuda`` that reports every ``cuInit``):

  * ``torch.cuda.is_available()`` (55 modules of this tree at import, through ``utils.common.is_cuda``) -- ``cudaGetDeviceCount``;
  * ``torch.utils._triton.has_triton()`` (torchao, reached by ``transformers``) -- ``torch.cuda.current_device()``, a full ``_lazy_init``;
  * ``torch.get_device_module()`` (``distributed/parallel_state`` and three more modules) -- the accelerator hook of c10;
  * ``flashinfer`` (its compilation context, ``gdn_kernels``), ``sgl_kernel.load_utils`` and the CuTe DSL (``cutlass``) -- which card is it.

While :class:`CardFree` is active these questions are answered by what NVML told a child of this process (``flliper._compat_boot.CARDS``: driver 595's NVML starts a thread itself) (``PYTORCH_NVML_BASED_CUDA_CHECK`` is PyTorch's own word for the first one, "attempts to
avoid fork poisoning"); afterwards everything is as it was. Two things are written down on the way, because the caller (``rank_template``) decides by them:

  * ``asked``: the modules whose IMPORT looked at the KIND of the card. Their state fits this kind only (a kernel variant, a list of architectures); everything else
    is the same for every card;
  * ``unanswered``: a question NVML has no answer to. The import that asked it may have drawn a wrong conclusion: the state of this process is good for nothing.

Fremdprojekte: PyTorch's NVML check (BSD-3) and pynvml (BSD-3) answer; the post-import hook is in-tree (``utils/post_import_hook``). Own part: the fixed list of
functions that stand for "wake the driver" in torch and cutlass."""

from __future__ import annotations

import ctypes
import functools
import os
import sys
import types
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple

import torch

NVML_CHECK = "PYTORCH_NVML_BASED_CUDA_CHECK"
_CUTE_CUDA = "cutlass.base_dsl.runtime.cuda"

#: modules that ask for the kind of the card and whose answer nothing in this tree uses: torchao defines its own MX quantisers for sm_100 and newer (nobody here calls torchao's mx_formats)
SAME_FOR_US = frozenset({"torchao.prototype.mx_formats.kernels"})


class Card(NamedTuple):
    capability: Tuple[int, int]
    name: str
    uuid: str
    bus_id: str
    sms: int
    total: int


def _facts() -> Dict[str, Tuple[int, int]]:
    """``{uuid: (shader modules, bytes)}`` from the list NVML gave a child of this process, else from NVML. An SM has 128 CUDA cores since Ampere, 64 on Volta and Turing."""
    from flliper import _compat_boot

    if _compat_boot.KNOWN is not None:
        return {c[3]: (c[5] // (64 if c[0] == 7 else 128), c[6]) for c in _compat_boot.KNOWN}
    out: Dict[str, Tuple[int, int]] = {}
    try:
        import pynvml

        pynvml.nvmlInit()
        try:
            for i in range(pynvml.nvmlDeviceGetCount()):
                h = pynvml.nvmlDeviceGetHandleByIndex(i)
                u = pynvml.nvmlDeviceGetUUID(h)
                major, _ = pynvml.nvmlDeviceGetCudaComputeCapability(h)
                try:
                    sms = int(pynvml.nvmlDeviceGetNumGpuCores(h)) // (64 if int(major) == 7 else 128)
                except Exception:  # noqa: BLE001 -- an NVML without this question: only who asks for the number is unanswered
                    sms = 0
                out[u.decode() if isinstance(u, bytes) else str(u)] = (sms, int(pynvml.nvmlDeviceGetMemoryInfo(h).total))
        finally:
            pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001 -- no NVML: nobody is answered, the caller starts its processes the old way
        pass
    return out


def visible_cards(environ: Optional[Dict[str, str]] = None) -> Optional[List[Card]]:
    """The cards ``CUDA_VISIBLE_DEVICES`` shows, in CUDA's order, from NVML alone; None when NVML cannot say which card an entry means (an index on a mixed box
    without ``CUDA_DEVICE_ORDER=PCI_BUS_ID``)."""
    from flliper.srt.utils import common

    e = os.environ if environ is None else environ
    devices = list(common._nvml_all_devices())
    if not devices:
        return None
    facts = _facts()
    cards = [Card((int(c[0]), int(c[1])), n, u, b, *facts.get(u, (0, 0))) for c, n, u, b in devices]
    pci = str(e.get("CUDA_DEVICE_ORDER", "FASTEST_FIRST")) == "PCI_BUS_ID"
    known = pci or len({(c.capability, c.name) for c in cards}) == 1
    cards.sort(key=(lambda c: c.bus_id) if pci else (lambda c: (-c.capability[0], -c.capability[1])))
    cvd = e.get("CUDA_VISIBLE_DEVICES")
    if cvd is None:
        return cards if known else None
    out: List[Card] = []
    for entry in (x.strip() for x in cvd.split(",")):
        if entry.startswith("GPU-"):
            hit = [c for c in cards if c.uuid.startswith(entry)]
            if len(hit) != 1:
                return None
            out.append(hit[0])
        elif entry.isdigit():
            if int(entry) >= len(cards):
                break                      # CUDA stops at the first entry that names nothing
            if not known:
                return None
            out.append(cards[int(entry)])
        else:
            break
    return out


def kind_of(cards: Optional[List[Card]]) -> Optional[Tuple[Tuple[Any, ...], ...]]:
    """What an import can see of its cards: two processes with the same value draw the same conclusions."""
    return None if cards is None else tuple((c.capability, c.name, c.sms) for c in cards)


def driver_awake() -> bool:
    """Whether somebody initialised the CUDA driver in this process. ``cuDeviceGetCount`` says CUDA_ERROR_NOT_INITIALIZED (3) until then and initialises nothing."""
    try:
        lib = ctypes.CDLL("libcuda.so.1", mode=os.RTLD_NOLOAD | os.RTLD_NOW)
    except OSError:
        return False
    n = ctypes.c_int(0)
    try:
        return int(lib.cuDeviceGetCount(ctypes.byref(n))) != 3
    except AttributeError:
        return False


def forget_card_answers() -> None:
    """Drop what the capability helpers remember of the cards seen so far (another ``CUDA_VISIBLE_DEVICES`` follows)."""
    from flliper.srt.utils import common

    common._nvml_cuda_device0.cache_clear()
    common.min_visible_cuda_capability_no_init.cache_clear()
    common.clear_per_device_gate_caches()
    tr = sys.modules.get("torch.utils._triton")
    for f in vars(tr).values() if tr is not None else ():
        if hasattr(f, "cache_clear"):
            f.cache_clear()


class CardFree:
    """``with CardFree() as c: import ...`` -- see the module text. One at a time, from the main thread."""

    active: Optional["CardFree"] = None

    def __init__(self) -> None:
        self.asked: Dict[str, List[str]] = {}
        self.unanswered: List[str] = []
        self._kept: List[Tuple[Any, str, Any]] = []
        self._env: Optional[str] = None
        self._cards: Optional[List[Card]] = None

    # -- who asks
    def _note(self, question: str) -> None:
        f = sys._getframe(2)
        while f is not None:
            n, w = f.f_globals.get("__name__", "?"), f.f_code.co_name
            if w == "has_triton" and n == "torch.utils._triton":
                return                                                    # "is it a Volta or newer": the same for every card here
            if w == "<module>":
                if n not in SAME_FOR_US:
                    self.asked.setdefault(n, []).append(question)
                return
            f = f.f_back

    def _card(self, device: Any, question: str) -> Card:
        self._note(question)
        d = torch.device(device) if isinstance(device, str) else device
        i = int(getattr(d, "index", d) or 0)
        if self._cards is None:
            self._cards = visible_cards() or []
        if not 0 <= i < len(self._cards):
            return self._no_answer(question, f"card {i} of {len(self._cards)} visible ones")
        return self._cards[i]

    def _no_answer(self, question: str, why: str) -> Any:
        self.unanswered.append(f"{question}: {why}")
        raise RuntimeError(f"{question} during a card-free import: {why}")

    # -- the answers
    def _properties(self, device: Any = None) -> Any:
        c, me = self._card(device, "get_device_properties"), self

        class Properties(types.SimpleNamespace):
            def __getattr__(self, name: str) -> Any:
                if name.startswith("__"):
                    raise AttributeError(name)
                return me._no_answer("get_device_properties." + name, "NVML does not know it")

        p = Properties(major=c.capability[0], minor=c.capability[1], name=c.name, total_memory=c.total)
        if c.sms:
            p.multi_processor_count = c.sms
        return p

    def _put(self, obj: Any, name: str, answer: Callable[..., Any]) -> None:
        """``obj.name`` answers with ``answer`` while this object is active. Somebody who keeps the function (Triton's driver binds ``torch.cuda.current_device`` when it is made) has the
        true one in it from the end on."""
        true = getattr(obj, name)

        @functools.wraps(true)
        def f(*a: Any, **k: Any) -> Any:
            return answer(*a, **k) if CardFree.active is self else true(*a, **k)

        self._kept.append((obj, name, true))
        setattr(obj, name, f)

    def __enter__(self) -> "CardFree":
        if CardFree.active is not None:
            raise RuntimeError("a card-free import inside a card-free import")
        self._env = os.environ.get(NVML_CHECK)
        os.environ[NVML_CHECK] = "1"
        c = torch.cuda
        module_of = torch.get_device_module
        self._put(c, "_lazy_init", lambda: self._no_answer("torch.cuda._lazy_init", "the driver stays asleep"))
        self._put(c, "current_device", lambda: 0)
        self._put(c, "get_device_capability", lambda device=None: self._card(device, "get_device_capability").capability)
        self._put(c, "get_device_name", lambda device=None: self._card(device, "get_device_name").name)
        self._put(c, "get_device_properties", self._properties)
        self._put(torch, "get_device_module", lambda device=None: c if device is None else module_of(device))
        CardFree.active = self
        from flliper.srt.utils import common, post_import_hook             # (asks for a card itself when it is imported)

        common.on_card_question(self._note)
        post_import_hook.install(_CUTE_CUDA, _cute_hook)
        return self

    def __exit__(self, *exc: Any) -> None:
        from flliper.srt.utils import common

        CardFree.active = None
        for obj, name, f in reversed(self._kept):
            setattr(obj, name, f)
        self._kept.clear()
        common.on_card_question(None)
        if self._env is None:
            os.environ.pop(NVML_CHECK, None)
        else:
            os.environ[NVML_CHECK] = self._env


def _cute_hook(module: Any) -> None:
    """The CuTe DSL asks the driver (cuInit) for the target architecture of its compiler when it is imported."""
    true = module.get_compute_capability_major_minor
    if getattr(true, "card_free", False):
        return

    def get_compute_capability_major_minor(device_id: int = 0) -> Any:
        c = CardFree.active
        return true(device_id) if c is None else c._card(device_id, "cutlass.get_compute_capability_major_minor").capability

    get_compute_capability_major_minor.card_free = True
    module.get_compute_capability_major_minor = get_compute_capability_major_minor
