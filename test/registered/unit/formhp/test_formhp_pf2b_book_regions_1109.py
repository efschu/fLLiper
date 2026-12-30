# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-runner-1108 REAL_RUNNER: the PF2b stage regions are BOOKED before the KV sizing (production default).

The regions open at construction (formhp_construct -> formhp_pf2b_boot.boot_open), AFTER the pools were sized (model_runner.alloc_memory_pool
-> init_memory_pool before init_cuda_graphs -> _run_formhp_construct). Pinned:
  * formhp_plan.pf2b_regions_mib(host) = formhp_pf2b_boot.planned_bytes (MiB, rounded up); in the host's post-pool items (the KV pool budget
    leaves it free) and in the host runtime post; 0 with FLLIPER_FORMHP_PF2B_REGIONS=0 or FLLIPER_FORMHP_PF2B_REGIONS_BOOK=0;
  * planned_bytes bounds what capacity_specs opens on every TP rank (req / part through the exchange window bound).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import pytest

from flliper.srt import formhp_pf2b_boot as B
from flliper.srt import formhp_plan as FP
from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry


@pytest.fixture(autouse=True)
def _production_booking(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF2B_REGIONS", raising=False)
    # 09.11.: by default the regions open PER EPISODE and the plan books nothing at boot (test_formhp_pf2b_epreg_1109); the boot booking
    # pinned here is the emergency switch's
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_EPISODE_REGIONS", "0")


def test_booked_in_the_post_pool_items_and_off_switches(monkeypatch, tmp_path):
    # formhp-pfwidth-1109 F-A: the plan books only what is held -- a given device smoke and a credit region that can open (the booking's
    # preconditions are pinned in test_formhp_pfwidth_fa_1109); here the booking itself
    from flliper.srt.distributed.device_communicators import barlink_user_region as _bur

    monkeypatch.setattr(_bur, "USER_REGION_CHECK_SLOT", 1024)
    smoke = tmp_path / "smoke.log"
    smoke.write_text("PF2B-STAGESMOKE DONE rc=0\n")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_DEVICE_SMOKE", str(smoke))
    h, p = FP.pf2b_regions_mib(True), FP.pf2b_regions_mib(False)
    assert h > p > 0
    assert h == -(-B.planned_bytes(True, n_owners=1 + 2 + __import__("flliper.srt.formhp_topology", fromlist=["x"]).external_peers())
                  // (1 << 20))
    assert FP.host_post_pool_items_mib()[FP.PF2B_REGIONS_ITEM] == h
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "0")
    assert FP.pf2b_regions_mib(True) == 0 and FP.PF2B_REGIONS_ITEM not in FP.host_post_pool_items_mib()
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS", "0")
    assert FP.pf2b_regions_mib(False) == 0


def test_planned_bytes_bound_the_opened_regions():
    base = FormhpExchangeGeometry(host_rank=0, peers=(1, 2, 3, 4), hidden_size=2560, top_k=10, dtype_bytes=2, max_decode_rows=48,
                                  prefill_sub_chunk_rows=2048, buffer_depth=4, layers_per_round=48, window_bytes=1,
                                  prefill_partial_bytes=2, decode_partial_bytes=2, partial_slot_bytes=2)
    xw = max(base.required_host_window_bytes, base.required_peer_window_bytes)
    import dataclasses

    base = dataclasses.replace(base, window_bytes=xw)
    specs = B.capacity_specs(B.all_owner_geometry(base), 3)          # the live window is too small for 4 foreign senders: lifted
    for r in range(3):
        opened = sum(int(s.sizes[r]) for s in specs.values())
        assert opened <= B.planned_bytes(r == 0, n_owners=5, exchange_window_bytes=xw), r
