# SPDX-License-Identifier: Apache-2.0

from types import SimpleNamespace


from flliper.multimodal_gen.runtime.vla.parallel import VLASplitGroup


def test_vla_split_group_marks_all_action_ranks():
    split = VLASplitGroup(
        group=SimpleNamespace(world_size=2),
        prefix_root=0,
        action_root=1,
        action_ranks=(0, 1),
        rank=0,
    )

    assert split.is_prefix_rank
    assert split.is_action_rank
    assert split.uses_action_sp
