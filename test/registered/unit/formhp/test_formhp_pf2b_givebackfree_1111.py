# SPDX-License-Identifier: Apache-2.0
"""pf2b-prefill-pf2b-1111 review R7 (11.11.): what a boot-captured stage keeps between episodes is ONLY what the boot capture baked inside BOOT_TAG.

The boot capture parks its pool (graphs, pools, weights, activations, metadata, the bulk buffer) in system RAM through the tag; ``give_back`` pauses it
again. Everything an EPISODE adds after the capture -- the STATE_IN / KV_IN receive buffer (``_state_buf``), the framed hand-off buffer (``_in_buf``), and
the acts / metas entries of shapes the boot did not cover -- sits OUTSIDE the tag, so ``pause`` does not offload it. ``BootStage.give_back`` frees exactly
that (only after a PROVEN drain, ``hold()`` True), hands the pages back on a cuda card, and leaves every boot-baked address for ``check_unmoved``.

Pinned (CPU, fakes of the boot test):
  * give_back: foreign ``_state_buf`` / ``_in_buf`` (another data_ptr than the boot's, or none at boot) -> None; episode acts / metas entries removed;
    every boot key still there; ``check_unmoved`` still passes; the adapter sees the pause; return True;
  * a buffer that already stood at boot (same data_ptr) survives give_back as exactly that tensor;
  * hold() False (sync_stream raises): NOTHING is freed, give_back returns False;
  * vram_check / acquire: the episode's NEW window counts into the floor, refusal happens BEFORE resume (pool stays paused);
  * stage_bytes_info: graph_need_mib unchanged plus pool_mib = ceil(pool.bytes) and rewire_pending_mib (estimate for an episode switch with the boot's
    spec: link scratch + KV_IN buffer; the binding ceiling stays BootStage.vram_check); without boot both new keys are 0.
MUTANTS (source run): the release skipped -> the episode buffers stay, test a red; the release also on hold()==False -> test c red."""

from __future__ import annotations

import os
import sys
import types

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import test_formhp_pf2b_compute_1cat_1110 as T  # noqa: E402
import test_formhp_pf2b_compute_1cat_boot_1110 as B  # noqa: E402

from flliper.srt import formhp_pf2b_compute_1cat as C1  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

MIB = 1 << 20


@pytest.fixture(autouse=True)
def _clean():
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)
    yield
    C1._BOOT.update(boot=None, why="boot capture has not run", spec=None)


def _spec(**kw):
    return C1.StageSpec.from_dict(T.spec_dict(episode=4, **kw))


def test_give_back_frees_the_episode_buffers_and_keeps_every_boot_entry():
    bs, _ops, ad, _fac, _ = B._boot()
    st = bs.acquire(_spec(), 0, free_fn=lambda: 4096 * MIB)
    boot_acts, boot_metas = dict(st.acts), dict(st.metas)
    assert boot_acts and boot_metas                                        # the boot captured activations and metadata: those stay
    boot_act = next(iter(boot_acts.values()))
    st._state_buf = torch.empty(64, dtype=torch.uint8)                     # episode-scoped receive buffers, born AFTER the capture
    st._in_buf = torch.empty(32, dtype=torch.uint8)
    st.acts[999] = types.SimpleNamespace(h=torch.zeros(4))                 # shapes the boot did not cover
    st.metas[(999, 1)] = types.SimpleNamespace(t=torch.zeros(4))
    assert bs.give_back() is True
    assert st._state_buf is None and st._in_buf is None                    # not the boot's tensors: given back to the card
    assert 999 not in st.acts and (999, 1) not in st.metas
    assert dict(st.acts) == boot_acts and dict(st.metas) == boot_metas     # every boot entry survived, untouched and at its address
    assert st.acts[next(iter(boot_acts))] is boot_act
    bs.check_unmoved()                                                     # the boot's baked addresses still stand
    assert ad.calls[-1] == ("pause", C1.BOOT_TAG) and bs.pool.state == "paused"


def test_a_buffer_that_already_stood_at_boot_survives_as_that_very_tensor():
    bs, _ops, _ad, _fac, _ = B._boot()
    st = bs.stage
    buf = torch.zeros(48, dtype=torch.uint8)
    st._state_buf = buf
    bs.boot_refs["_state_buf"] = int(buf.data_ptr())                       # as if the boot itself had left this buffer standing
    assert bs.give_back() is True
    assert st._state_buf is buf                                            # the boot's own buffer: exact tensor, not freed


def test_a_drain_that_was_not_proven_frees_nothing_and_reports_false():
    bs, ops, _ad, _fac, _ = B._boot()
    st = bs.acquire(_spec(), 0, free_fn=lambda: 4096 * MIB)
    buf = torch.empty(64, dtype=torch.uint8)
    st._state_buf = buf
    st.acts[998] = types.SimpleNamespace(h=torch.zeros(4))

    def boom():
        raise RuntimeError("stage stream sync failed")

    ops.sync_stream = boom                                                 # hold(): the drain is not proven
    assert bs.give_back() is False
    assert st._state_buf is buf and 998 in st.acts                         # nothing that could still run was freed
    assert bs.pool.state == "paused"


def test_the_episode_window_counts_into_the_floor_and_refuses_before_resume():
    bs, _ops, ad, _fac, _ = B._boot()
    sp = _spec()
    need = bs.pool.bytes + bs.stage.rewire_pending_bytes(sp)               # need WITHOUT a new window
    assert bs.vram_check(sp, 0, lambda: need + C1.NEAR_OOM_FLOOR_MIB * MIB) == need             # exactly at the floor: passes
    with pytest.raises(C1.VramRefused, match="reason=vram"):                                    # the same room minus the 5 MiB window: refused by name
        bs.acquire(sp, 0, window_bytes=5 * MIB, free_fn=lambda: need + C1.NEAR_OOM_FLOOR_MIB * MIB)
    assert ("resume", C1.BOOT_TAG) not in ad.calls and bs.pool.state == "paused"                # refusal BEFORE the pool is resumed


def test_stage_bytes_info_adds_the_pool_and_the_rewire_estimate():
    bs, _ops, _ad, _fac, _ = B._boot()
    sb = C1.stage_bytes_info()
    assert sb["graph_need_mib"] == bs.graph_need_mib                                        # unchanged key
    assert sb["pool_mib"] == -(-bs.pool.bytes // MIB)                                       # the pool's pages that resume brings back
    pend = bs.stage.rewire_pending_bytes(bs.stage.spec)
    assert isinstance(sb["rewire_pending_mib"], int) and sb["rewire_pending_mib"] >= 0      # estimate: link scratch + KV_IN buffer, ceil of the pending
    assert sb["rewire_pending_mib"] == -(-pend // MIB)
    C1._BOOT.update(boot=None)
    sb = C1.stage_bytes_info()
    assert sb["graph_need_mib"] == 0 and sb["pool_mib"] == 0 and sb["rewire_pending_mib"] == 0 and "graph_need_why" in sb
