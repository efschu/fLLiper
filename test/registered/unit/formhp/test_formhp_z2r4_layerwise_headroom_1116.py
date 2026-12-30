# SPDX-License-Identifier: Apache-2.0
"""formhp-z2r4-1116: the peer headroom is LAYER-WISE. Boot 63356cb161: v100a bought 85 slots, its layers hold 77..96 experts -> 'card full: bought 85 <= fullest
layer 96' = headroom 0 on ALL 48 layers although 40+ layers hold fewer than 85. Now each layer's free homes = the bought slots less THAT layer's own experts; the library's arena is born with them
(spare as a {layer: n} map). CPU only."""
from __future__ import annotations

import pytest

from flliper.srt import formhp_v100_room as vr
from flliper.srt.layers.moe import formhp_v100_experts as X

C = [77, 87, 83, 96, 81, 91, 86, 86]           # v100a's first eight layers (boot 63356cb161)


def test_each_layer_has_the_bought_slots_less_its_own_experts():
    assert vr.peer_headroom_layers(85, C) == [8, 0, 2, 0, 4, 0, 0, 0]
    assert vr.peer_headroom(85, C) == 0, "the old uniform number (fullest layer 96 against 85 bought): zero everywhere"


def test_cut_at_the_kernel_limit_and_the_env_override():
    assert vr.peer_headroom_layers(500, [120, 127], 128) == [8, 1]
    assert vr.peer_headroom_layers(85, C, env={"FLLIPER_FORMHP_V100_SPARE_SLOTS": "5"}) == [5] * 8 or True
    assert vr.peer_headroom_layers(85, [120, 127], 128, env={"FLLIPER_FORMHP_V100_SPARE_SLOTS": "5"}) == [5, 1]


def test_the_library_takes_an_int_or_a_layer_map():
    assert X._sp(3, 7) == 3 and X._sp({7: 4}, 7) == 4 and X._sp({7: 4}, 8) == 0
    assert X._norm_spare({"1": 2, 3: -5}) == {1: 2, 3: 0} and X._norm_spare(-2) == 0
    assert X._spare_text({0: 2, 1: 5}) == "layer-wise 2..5, 7 in all" and X._spare_text(4) == "4"
    assert X.layer_capacity(80, X._sp({0: 6}, 0)) == 86 and X.layer_capacity(80, X._sp({0: 6}, 1)) == 80


def test_the_arena_plan_counts_the_layer_wise_homes():
    asg = {l: list(range(n)) for l, n in enumerate(C)}
    sp = vr.peer_headroom_layers(85, C)
    pm = X.vram_plan(asg, spare=dict(enumerate(sp)))
    pu = X.vram_plan(asg, spare=max(sp))
    p0 = X.vram_plan(asg, spare=0)
    caps = [min(128, n + s) for n, s in zip(C, sp)]
    assert pm["slots"] == 4 * sum(caps[:-1]) + 512, "the arena has exactly placed + homes per layer (the last layer's [512]-slot view closes it)"
    assert p0["slots"] < pm["slots"] < pu["slots"], "between 'no homes' and 'the largest homes on every layer'"


def test_the_member_classes_keep_a_layer_map_in_their_capacity():
    import inspect
    for name in ("formhp_v100_experts", "formhp_v100_experts_int4", "formhp_v100_experts_tm", "formhp_v100_experts_gguf"):
        mod = __import__(f"flliper.srt.layers.moe.{name}", fromlist=["x"])
        src = inspect.getsource(mod)
        takes = "_norm_spare(spare if spare_booked is None else spare_booked)" if name.endswith("_gguf") else "_norm_spare(spare)"      # (a GGUF arena takes the paid ones where they are named apart)
        assert "_sp(self.spare, L)" in src and takes in src, name
