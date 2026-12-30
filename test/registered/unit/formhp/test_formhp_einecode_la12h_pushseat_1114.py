# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode LA12h (CPU only; every test here runs on the FAKE fabric / source, none on a card -- see the METAL list below).

Boot LA12B5g (0d64cf71c9, wall 4): ``FormhpTransportUnavailable: rank 0: the route to rank 4 cannot read its window`` -- the host's arrival-order collect pulled seat 3 (the V100 x4,
a PUSH seat). ``_collect_chunk_arrival`` tested a push seat's arrival flag once (-> push read) and then a SECOND time without the push guard (-> pull): a partial landing between the two
reads took the pull branch. Pinned: with the flag read stale once, no push seat is ever pulled and the sum stays the dense reference bit for bit (the pulled 3080 seats unchanged).
Also: a V100 world member does not run the FlashInfer sampling warmup (TP3 ``FlashInfer requires GPUs with sm75 or higher``).
METAL (only the card shows): the real flag / header order of a V100 -> 5090 BAR1 write; whether rank 0 can read rank 4's window at all (it cannot: that is why the push path is the only one).
"""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

from flliper.srt import formhp_scheduler_hooks as hooks
from flliper.test.ci.ci_register import register_cpu_ci
from test_formhp_einecode_la12f_peercompact_1114 import X16, X4, _round

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _race_hook(seen):
    """Host exchange hook: every PUSH seat's arrival flag reads STALE on its first read of a chunk (the partial 'lands' between the two reads); _pull_issue is spied."""
    def hook(ex):
        real_read, real_pull = ex._read_u32, ex._pull_issue
        flags = {}

        def read(offset):
            for seat in ex._push_seats:
                for slot in range(ex.geometry.buffer_depth):
                    if offset == ex.geometry.host_part_arrive_flag(seat, slot):
                        n = flags.get(offset, 0)
                        flags[offset] = n + 1
                        if n % 2 == 0:
                            return 0                      # stale on the 1st, 3rd ... read, current on the 2nd: the race
            return real_read(offset)

        def pull(peer, *a, **k):
            seen.append(peer)
            return real_pull(peer, *a, **k)
        ex._read_u32, ex._pull_issue = read, pull
    return hook


@pytest.mark.parametrize("mode", ["random", "all"])
def test_a_push_seat_is_never_pulled_even_when_its_flag_lands_between_two_reads(mode):
    seen = []
    comp, _rt, hx = _round(compact=True, peer_compact=True, mode=mode, pull=True, host_hook=_race_hook(seen))   # sums against the dense reference inside
    assert hx.pull and set(hx.push_peers) == {X16, X4}
    assert not set(seen) & {X16, X4}, f"push seats pulled: {seen}"            # before the fix: [7, 9] (the V100s)
    assert set(seen) <= {1, 2} and hx.stats.get("arrival_collects", 0) > 0


def test_the_collect_has_the_push_guard_on_its_second_flag_test():
    import inspect

    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeV2

    src = inspect.getsource(FormhpExchangeV2._collect_chunk_arrival)
    assert 'if state[seat] == "wait" and seat not in push and seq_not_older(' in src


# ---------------------------------------------------------------------------------------------------------------------------------
# sampling warmup
# ---------------------------------------------------------------------------------------------------------------------------------
def test_a_v100_world_member_skips_the_flashinfer_sampling_warmup_by_name(monkeypatch):
    from flliper.srt import formhp_card_profile as CP

    monkeypatch.setattr(hooks.envs.FLLIPER_FORMHP, "get", lambda: True)
    monkeypatch.setattr(CP, "member_capability_exempt", lambda device_id=None: CP.SM70)
    why = hooks.sampling_warmup_skip_reason(None)
    assert why is not None and why.startswith("skipped:") and "sm70" in why and "sm75" in why
    assert hooks.sampling_warmup_skip_reason(object()) is None                 # with a rendezvous barrier the rank stays in the collective
    monkeypatch.setattr(CP, "member_capability_exempt", lambda device_id=None: None)
    assert hooks.sampling_warmup_skip_reason(None) is None                     # a 3080 / 5090 / any non-member process: the warmup runs as before
    monkeypatch.setattr(hooks.envs.FLLIPER_FORMHP, "get", lambda: False)
    monkeypatch.setattr(CP, "member_capability_exempt", lambda device_id=None: CP.SM70)
    assert hooks.sampling_warmup_skip_reason(None) is None                     # no Form B: nothing changes


def test_the_scheduler_asks_the_hook_before_warming():
    import inspect

    from flliper.srt.managers import scheduler as sc

    src = inspect.getsource(sc.Scheduler.warm_sampling_backend)
    i = src.index("sampling_warmup_skip_reason(group)")
    assert i < src.index("warm_sampling_backend_kernels(\n")
    assert "return" in src[i: i + 300]
