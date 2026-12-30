# SPDX-License-Identifier: Apache-2.0
"""ONE lock over the driver's batched copies (``cudaMemcpyBatchAsync``, ``cudaMemcpy3DBatchAsync``, ``cuMemcpyBatchAsync``). It is locked.

NVIDIA has an open fault in them, NVBug 7147021 (https://github.com/NVIDIA/cuCascade/issues/313): the card raises Xid 32 and the stream ends in
``cudaErrorLaunchFailure``; with several streams at work the same fault showed as illegal addresses, illegal instructions and SILENTLY WRONG DATA. Reproduced on 595.58.03 -- the driver
of our Marlin cards -- and on 580.82.07 (our V100s run a 580). One thread and one stream are enough: a first piece of 1 B to 1 KiB and more than about 1 015 larger ones behind it; with several
streams 250 to 1 000 pieces fault within seconds, so smaller calls are no way out. Pieces of one size never failed there. No driver is named as repaired. Beside it stands a report of
a segfault inside the call at 51 828 pieces and of a hang (580.159.04, https://github.com/vllm-project/vllm/issues/49276).

A self-test does not find it: ours copied three pieces, the lanes' canary a handful. Whether it ever hit us is UNKNOWN: the journal this host still has names no Xid 32, and it reaches back a few days only.

So every way of ours to such a call asks here first, and copies piece by piece when it is told no. ``FLLIPER_CUDA_BATCH_COPY=1`` unlocks them all, for whoever has a repaired driver and wants to
measure it; the C++ ways read the same variable (``batch_copy_unlocked`` in jit_kernel/csrc/kvcacheio/staged_write_back.cuh and sgl-kernel/csrc/kvcacheio/transfer.cu). The test
``test_cuda_batch_copy_lock_1224.py`` walks the tree: a new way that does not ask here fails it."""
from __future__ import annotations

import logging
import os
from typing import Mapping, Optional, Set

logger = logging.getLogger(__name__)

ENV = "FLLIPER_CUDA_BATCH_COPY"
MARK = "CUDA-BATCH-COPY"
_SAID: Set[str] = set()


def unlocked(env: Optional[Mapping[str, str]] = None) -> bool:
    """Exactly ``1`` unlocks: a value somebody mistyped leaves the lock closed."""
    return str((os.environ if env is None else env).get(ENV, "") or "").strip() == "1"


def why_not(where: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Why ``where`` must not call the driver's batched copies ("" = it may). Said once a place: a way that is closed is not closed in silence."""
    if unlocked(env):
        return ""
    if where not in _SAID:
        _SAID.add(where)
        logger.info("%s locked: %s copies piece by piece (the driver's batched copies raise Xid 32 or bring wrong data, NVBug 7147021, reproduced on 595.58.03 and 580.82.07; %s=1 unlocks "
                    "them for a repaired driver)", MARK, where, ENV)
    return f"locked ({ENV} is not 1): the driver's batched copies raise Xid 32 or bring wrong data, NVBug 7147021 -- piece by piece"
