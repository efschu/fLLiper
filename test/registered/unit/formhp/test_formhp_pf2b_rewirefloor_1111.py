# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-1111 part 4b review B4, ported into the Ein-Code stage: the ARM's VRAM floor of a boot-captured (offloaded) V100 stage.

The warm-hold version of this fix lived in formhp_v100_stage (deleted with the KEEP/warm hold). The boot-captured stage of compute_1cat parks its pool in
RAM between episodes; ``BootStage.acquire`` brings it back. What the pool does NOT bring back is allocated NEW at every ARM (``_alloc_rewired``): this is
``V100Stage.rewire_pending_bytes``. The floor (``BootStage.vram_check``, BEFORE the pool is resumed) = the pool's pages + that not-yet-allocated share +
the episode's new window, against a fresh free reading and the 400 MiB near-OOM floor.

Pinned (CPU, fakes of the boot test):
  * everything held (acts, metas, no links) -> pending 0; a link adds exactly its payload scratch; the KV_IN receive buffer adds
    the WHOLE ``kv_in_bytes()`` while a held ``_state_buf`` is smaller (``_state_in`` allocates a fresh full-size buffer, the small one saves nothing)
    and 0 once the held buffer is large enough;
  * a shape without a held metadata buffer / an activation buffer not held adds exactly Meta.device_bytes / acts_bytes;
  * ``vram_check`` counts pool + pending + window, refuses by name (reason=vram) under the floor, passes above it;
  * ``acquire`` refuses on the floor BEFORE ``resume`` (no pool pages mapped, the pool stays paused) and passes with room.
MUTANTS (source run): the kv_in term dropped; the pool bytes dropped from the floor -> red."""

from __future__ import annotations

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_1110 as T  # noqa: E402
import test_formhp_pf2b_compute_1cat_boot_1110 as B  # noqa: E402

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

MIB = 1 << 20
LINK = dict(nbytes=8192, depth=2, framed=False)


@pytest.fixture(autouse=True)
def _clean():
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)


def _spec(**kw):
    return C1.StageSpec.from_dict(T.spec_dict(episode=4, **kw))


def _link_bytes(d=LINK):
    return C1._al(C1.byte_layout(int(d["nbytes"]), depth=d["depth"], framed=d["framed"]).payload_bytes)


def test_everything_held_is_zero_and_a_link_adds_exactly_its_scratch():
    bs, _ops, _ad, _fac, _ = B._boot()
    st = bs.stage
    assert st.rewire_pending_bytes(_spec()) == 0                         # acts, metas, pools, weights, graphs: held
    sp = _spec(kv_link=dict(LINK))
    assert st.rewire_pending_bytes(sp) == _link_bytes()                  # hold cleared the links, each one is made fresh


def test_kv_in_buffer_counts_in_full_while_the_held_one_is_too_small():
    bs, _ops, _ad, _fac, _ = B._boot()
    st = bs.stage
    sp = _spec(prefix0=64, state_in_link=dict(LINK))
    kv = st.kv_in_bytes(sp)
    assert kv > 0
    assert st.rewire_pending_bytes(sp) == _link_bytes() + kv             # no buffer yet: the whole receive buffer is the episode's
    st._state_buf = torch.empty(kv // 2, dtype=torch.uint8)
    assert st.rewire_pending_bytes(sp) == _link_bytes() + kv             # a smaller held buffer saves nothing: _state_in makes a NEW full-size one
    st._state_buf = torch.empty(kv - 1, dtype=torch.uint8)
    assert st.rewire_pending_bytes(sp) == _link_bytes() + kv             # one byte short: still the whole receive buffer
    st._state_buf = torch.empty(kv, dtype=torch.uint8)
    assert st.rewire_pending_bytes(sp) == _link_bytes()                  # large enough: 0
    st._state_buf = torch.empty(kv * 2, dtype=torch.uint8)
    assert st.rewire_pending_bytes(sp) == _link_bytes()                  # a larger held buffer: 0, not negative


def test_an_unheld_shape_and_unheld_activations_add_exactly_their_buffers():
    bs, _ops, _ad, _fac, _ = B._boot()
    st = bs.stage
    sp = _spec(shapes=[[8, 1], [8, 2], [8, 3]])
    assert st.rewire_pending_bytes(sp) == C1.Meta.device_bytes(8, 3, st.cap["ppr"], st.cap["ippr"])
    top = st.acts_width(sp)
    held = st.acts.pop(top)
    try:
        want = C1.acts_bytes(top, sp.g, C1.acts_groups_for(sp.kinds)) + C1.Meta.device_bytes(8, 3, st.cap["ppr"], st.cap["ippr"])
        assert st.rewire_pending_bytes(sp) == want
    finally:
        st.acts[top] = held


def test_vram_check_counts_pool_pending_and_window_and_refuses_by_name():
    bs, _ops, _ad, _fac, _ = B._boot()
    assert bs.pool.state == "paused" and bs.pool.bytes == 96 * MIB
    sp = _spec(kv_link=dict(LINK))
    pend = bs.stage.rewire_pending_bytes(sp)
    need = bs.pool.bytes + pend + 5 * MIB
    assert bs.vram_check(sp, 5 * MIB, lambda: need + C1.NEAR_OOM_FLOOR_MIB * MIB) == need     # exactly at the floor: passes
    with pytest.raises(C1.VramRefused, match="reason=vram") as ei:
        bs.vram_check(sp, 5 * MIB, lambda: need + C1.NEAR_OOM_FLOOR_MIB * MIB - 1)             # one byte under the floor
    assert ei.value.need_mib == -(-need // MIB) and ei.value.floor_mib == C1.NEAR_OOM_FLOOR_MIB


def test_acquire_refuses_on_the_floor_before_the_pool_is_resumed():
    bs, _ops, ad, _fac, _ = B._boot()
    with pytest.raises(C1.VramRefused):
        bs.acquire(_spec(), 0, free_fn=lambda: 100 * MIB)               # the 96 MiB pool + the 400 MiB floor do not fit
    assert ("resume", C1.BOOT_TAG) not in ad.calls and bs.pool.state == "paused" and bs.episodes == 0
    st = bs.acquire(_spec(), 0, free_fn=lambda: 4096 * MIB)             # with room: resumed and rewired as before
    assert ("resume", C1.BOOT_TAG) in ad.calls and st.state == "rewired" and bs.episodes == 1
