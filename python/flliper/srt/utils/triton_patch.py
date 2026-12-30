"""Patch triton WHEN it is imported, not by importing it.

``utils/common.py`` used to do this at module scope::

    import triton
    ...
    setattr(triton, "next_power_of_2", next_power_of_2)

Two lines, and the first one is why every process on this box loaded triton.
``utils/common`` is reached by the package root, so the tokenizer manager and
the detokenizer -- processes that must never touch CUDA -- imported
a GPU kernel compiler to install a two-line integer helper they would never
call.

Deleting the patch is not on the table: 235 call sites across the tree read
``triton.next_power_of_2``, and the override exists because triton's own
implementation has been a loop rather than a bit-length shift. Moving the patch
"next to the first consumer" is not on the table either -- with 235 readers
there is no first consumer, and a patch that races its readers is a silent
numerics-and-perf landmine rather than a crash.

So the patch is applied BY THE IMPORT ITSELF. A meta-path finder claims
``triton``, resolves the real spec through the rest of the path, and wraps its
loader so the attribute is set immediately after the module body finishes and
BEFORE ``import triton`` returns to whoever asked. That is the ordering
property this module exists to guarantee, and it holds by construction rather
than by discipline:

    a reader must import triton to read the attribute, and the patch is
    installed inside that import.

Cost when nothing imports triton: one object on ``sys.meta_path``, and no
triton.
"""

from __future__ import annotations

from typing import Any

from flliper.srt.utils import post_import_hook

_MODULE = "triton"


def next_power_of_2(n: int) -> int:
    """The override itself: a bit-length shift instead of a loop."""
    return 1 << (n - 1).bit_length() if n > 0 else 1


def kernel_callable(module: Any) -> Any:
    """The override in the form THIS triton's kernels may reference.

    Since triton made ``triton.next_power_of_2`` a ``constexpr_function`` a kernel may call it in its body (``BLOCK: tl.constexpr =
    triton.next_power_of_2(DIM)``), and the dependency finder that hashes a kernel accepts exactly triton's own callables there -- a plain
    Python function raises ``RuntimeError: Unsupported function referenced``. The override was a plain function: every kernel that names the
    helper in its body stopped compiling in a process that had imported this package.

    Z1C61 (86f8a0ce89), the first boot with a V100 as a layer-bound PF2b stage (triton 3.6.0 in both environments):
    "PF2B-V100-STAGE BOOT-CAPTURE FAILED rank=3 ... exc=RuntimeError: Unsupported function referenced: <function next_power_of_2 at ...>"
    (triton/runtime/jit.py record_reference <- visit_Attribute <- visit_AnnAssign <- cache_key), both V100, "the stage of this card is
    refused by name at every ARM" -- the V100 environment's GDN kernels (vllm/models/qwen4_exp/nvidia/ops/hc.py: "BLOCK_SIZE: tl.constexpr =
    triton.next_power_of_2(GROUP_DIM)") name it in the kernel. This tree's own kernels call it in their Python wrappers only, so the Marlin
    cards never met it.

    So: a triton that has ``constexpr_function`` gets the override wrapped the same way -- host code calls it like before and gets the int,
    a kernel gets a constexpr. (Decided by the decorator alone, not by what stands in the attribute now: the patch may be applied to a
    module that already carries an override.) A triton without the decorator keeps the plain override."""
    cf = getattr(module, "constexpr_function", None)
    if cf is None:
        return next_power_of_2
    try:
        return cf(next_power_of_2)
    except Exception:  # noqa: BLE001 -- a triton that cannot wrap it: the plain override, as before
        return next_power_of_2


def apply_patch(module: Any) -> None:
    """Install the override onto an already-executed triton module."""
    setattr(module, "next_power_of_2", kernel_callable(module))


def install() -> None:
    """Arm the patch. Idempotent, and cheap: it does not import triton."""
    post_import_hook.install(_MODULE, apply_patch)


def uninstall() -> None:
    """Test hook: remove the finder."""
    post_import_hook.uninstall(_MODULE)


def is_armed() -> bool:
    return post_import_hook.is_armed(_MODULE)
