# SPDX-License-Identifier: Apache-2.0
"""World-size-1 parallel groups without ``torch.distributed``.

The diffusion part asks its parallel state for TP / SP / CFG / DP / decode
groups everywhere, also when it runs on one device. The regular path builds
them with ``torch.distributed.new_group``, which needs an initialized default
process group -- a TCP rendezvous the host process may not open -- and it
writes its world group into ``flliper.srt.distributed.parallel_state`` when
that one is unset. Inside another process (``flliper.multimodal_gen.inprocess``
with ``distributed=False``) neither is acceptable.

The groups installed here are the real coordinator classes, assembled without
their constructors: every collective operation of ``GroupCoordinator`` returns
its input when ``world_size == 1``, so no process group is ever consulted.
"""

from __future__ import annotations

import torch

from flliper.multimodal_gen.runtime.distributed import parallel_state
from flliper.multimodal_gen.runtime.distributed.group_coordinator import (
    GroupCoordinator,
    PipelineGroupCoordinator,
    SequenceParallelGroupCoordinator,
)

_GLOBALS = ("_WORLD", "_TP", "_SP", "_PP", "_CFG", "_DP", "_VAE_DECODE")


def _group(cls, name: str, device: torch.device, local_rank: int):
    group = object.__new__(cls)
    group.unique_name = f"single:{name}"
    group.rank = 0
    group.local_rank = local_rank
    group.ranks = [0]
    group.world_size = 1
    group.rank_in_group = 0
    group.device_group = None
    group.cpu_group = None
    group.device = device
    group.use_device_communicator = False
    group.device_communicator = None
    group.mq_broadcaster = None
    group.srt_custom_allreduce = None
    group.use_custom_op_call = False
    return group


def single_process_groups_installed() -> bool:
    world = parallel_state._WORLD
    return world is not None and str(getattr(world, "unique_name", "")).startswith(
        "single:"
    )


def install_single_process_groups(device: torch.device, local_rank: int = 0) -> None:
    """Point the parallel state at world-size-1 groups on ``device``."""
    if parallel_state._WORLD is not None and not single_process_groups_installed():
        raise RuntimeError(
            "the diffusion part's parallel groups are already initialized through "
            "torch.distributed; single-process groups cannot replace them"
        )
    groups = {
        "_WORLD": _group(GroupCoordinator, "world", device, local_rank),
        "_TP": _group(GroupCoordinator, "tp", device, local_rank),
        "_CFG": _group(GroupCoordinator, "cfg", device, local_rank),
        "_DP": _group(GroupCoordinator, "dp", device, local_rank),
        "_VAE_DECODE": _group(GroupCoordinator, "vae_decode", device, local_rank),
        "_SP": _group(SequenceParallelGroupCoordinator, "sp", device, local_rank),
        "_PP": _group(PipelineGroupCoordinator, "pp", device, local_rank),
    }
    sp = groups["_SP"]
    sp.ulysses_group = None
    sp.ring_group = None
    sp.ulysses_world_size = sp.ring_world_size = 1
    sp.ulysses_rank = sp.ring_rank = 0
    pp = groups["_PP"]
    pp.cpu_groups = []
    pp.device_groups = []
    for name, group in groups.items():
        setattr(parallel_state, name, group)
        parallel_state._register_group(group)
    # held strongly: the registry above only keeps weak references
    parallel_state._single_process_groups = groups


def remove_single_process_groups() -> None:
    if not single_process_groups_installed():
        return
    for name in _GLOBALS:
        setattr(parallel_state, name, None)
    parallel_state._single_process_groups = None
