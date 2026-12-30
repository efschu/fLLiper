# SPDX-License-Identifier: Apache-2.0
"""formhp-pdconc-1029 stage 1b: the integration line between 1b-S (formhp_pdconc's side driver, which looks its adapters up HERE)
and 1b-T (formhp_pdconc_tsafe: thread-safe second forward).

1b-S expects:
* ``side_context()`` -> context manager entered on thread B around the chunk's forward;
* ``side_prefill_backend(model_runner)`` -> context manager under which a forward on the CURRENT thread uses thread B's own
  attention backend instance.
1b-T provides ``side_context(stream, model_runner=..., backend=...)``, ``side_prefill_backend(model_runner) -> backend`` and
``attn_backend_scope(model_runner, backend)``. This module adapts one to the other: the thread context carries the side lane, the
private ForwardFlags, the pfgraph PLE slot (no backend, no stream -- the driver enters its stream itself); the backend context adds
the fresh ForwardContext on the side backend and the runner's attn_backend override. 1b-T's switch off = SideThreadRefused from
either -> the side driver names it and the read stays on stage 1.
"""

from __future__ import annotations

import contextlib
from typing import Any


def side_context():
    """1b-S: thread B's scope (lane, flags, PLE slot); the backend and the stream are entered by the driver separately."""
    from flliper.srt import formhp_pdconc_tsafe as T

    return T.side_context(stream=None)


@contextlib.contextmanager
def side_prefill_backend(model_runner: Any):
    """1b-S: ``model_runner.attn_backend`` and the forward context are thread B's own backend inside this scope."""
    from flliper.srt import formhp_pdconc_tsafe as T
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    # Q1 pdconc1b MUSS 4: never built here (thread B, first long chunk, unbooked) -- prepare_side built it at construction
    be = T.side_prefill_backend(model_runner, build=False)
    if be is None:
        raise T.SideThreadRefused(f"{T.MARK}: no side prefill backend was built at construction (prepare_side) -- the read "
                                  "stays on stage 1")
    with forward_context(ForwardContext(attn_backend=be)), T.attn_backend_scope(model_runner, be):
        yield be


def prepare_side(model_runner: Any, device: Any = None) -> dict:
    """Q1 pdconc1b MUSS 4 (30.10.): at construction, before READY, on the scheduler thread -- build thread B's attention backend
    (its own flashinfer float workspace, the allocation formhp_plan books as ``PDCONC_SIDE_ITEM``) and warm thread B's cuBLAS
    handle + workspace for the stream it will run on, ON thread B itself (formhp_pdconc_tsafe's persistent worker, the same
    thread SideLane submits every side chunk to). Then zero the side workspaces once (#50: a fresh torch.empty workspace holds
    allocator residue). Returns what it did (for the log line)."""
    from flliper.srt import formhp_pdconc_tsafe as T

    be = T.side_prefill_backend(model_runner)
    stream = T.side_stream(device)
    cost = T.prewarm_side_thread(device, stream)
    zeroed = T.zero_side_workspaces()
    return {"backend": type(be).__name__, "warm": cost, "zeroed": zeroed}
