# SPDX-License-Identifier: Apache-2.0
"""Form B WP16: the phase (prefill / decode) of the forward being run, published for the MoE layers below.

``ForwardContext`` carries only the attention backend, so a MoE layer cannot see the forward mode.
``models/qwen4_exp.py::_run_qwen4_exp_mlp`` knows it and wraps ``self.mlp(...)`` in
:func:`host_prefill_phase_scope`; ``formhp_host_prefill_moe`` reads :func:`current_phase`. Kept in its own
dependency-free module (stdlib only) so the model file does not import the MoE/quantization stack for it.
"""

from __future__ import annotations

import contextlib
import contextvars
from typing import Optional

DECODE, PREFILL = "decode", "prefill"

_phase: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("formhp_host_prefill_phase", default=None)


def phase_from_forward_mode(forward_mode) -> str:
    """PREFILL for a plain extend (EXTEND / MIXED / SPLIT_PREFILL); DECODE for decode, idle, and target
    verify (a verify window is decode arithmetic: a handful of rows)."""
    if forward_mode is None:
        return DECODE
    is_extend = getattr(forward_mode, "is_extend", None)
    if is_extend is None or not is_extend():
        return DECODE
    is_verify = getattr(forward_mode, "is_target_verify", None)
    if is_verify is not None and is_verify():
        return DECODE
    return PREFILL


@contextlib.contextmanager
def host_prefill_phase_scope(forward_mode):
    """Publish the phase of the forward being run for the MoE layers below this frame."""
    token = _phase.set(phase_from_forward_mode(forward_mode))
    try:
        yield
    finally:
        _phase.reset(token)


def current_phase() -> str:
    """The published phase; DECODE when nothing published one (the conservative answer: Marlin)."""
    return _phase.get() or DECODE
