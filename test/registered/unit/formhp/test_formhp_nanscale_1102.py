# SPDX-License-Identifier: Apache-2.0
"""formhp-nanscale-1102 (crash 02.11., boot 145213): a non-finite global scale must never become a live CPU row's scale
-- through ANY writer. CPU only, plain pytest (never -n).

THE LOG (boot_weg2_dkrnfnvfp4bbar1sw311021451_26a8d41081_1102_145213.D.log):
  job 4921 commit=parts commit_rows=192  / job 4923 commit=parts commit_rows=173  (staged CPU experts into live
           rows by ``write_cpu_rows`` -- the commit with NO scale gate; every FORMHP-SWAP-PATH line of the boot reads scale_nonfinite=0)
  FIRST non-finite mlp_out at layer 47 (rows=1152); 126 nan-guard hits to the end of the boot, ALL layer 47
  ``CPU expert has gate/up global scales nan != nan`` in the async fill (src=cpu: CPU rows -> Marlin) -> async fill OFF, SWAP DISABLED
  shrink 179 -> 288 slots/layer (+5778 MiB) then the room give: the synchronous fill promotes CPU experts, hits the SAME row
           again (61st raise) after a 4.7 s scheduler stall; TP1/TP2 wait 10 s for a host request that never comes -> FormhpPeerDeadline.
The row was live for 26 minutes: is the victim, not the writer. formhp-nanscale-1029 gated the FLIP job's spare-row landings
(``_scales_gate`` / ``_flip_cpu_scales``); the ``parts`` commit (``write_cpu_rows`` / ``write_cpu_finish``), ``write`` and the
KV-AHEAD / room-RAM-copy adoption (``_adopt_row``) wrote scales unchecked. Now every staged CPU expert is checked at its staging
(``check_cpu_row``) and at ``write`` BEFORE the row's window opens; the adopters name a refusal and leave the row unadopted.
"""

from __future__ import annotations

import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_kv_elastic as ke  # noqa: E402
from flliper.srt import formhp_room_copy as rcp  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU  # noqa: E402
from flliper.srt.layers.moe import formhp_swap_cascade as SC  # noqa: E402
from flliper.srt.layers.moe.formhp_control import FormhpControlError  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

NAN = float("nan")


class _Row:
    def __init__(self):
        self.gu = torch.zeros(4, dtype=torch.uint8)
        self.down = torch.zeros(3, dtype=torch.uint8)
        self.sg = self.su = 1.5
        self.sd = 2.5


def _store(n=4):
    rows = [_Row() for _ in range(n)]
    return SC.HostSwapStore(types.SimpleNamespace(blocks={}), {0: rows}), rows


def _staged(v, sg=2.0, su=2.0, sd=3.0):
    return types.SimpleNamespace(gu=torch.full((4,), v, dtype=torch.uint8), down=torch.full((3,), v, dtype=torch.uint8),
                                 sg=sg, su=su, sd=sd)


def _untouched(rows, idx):
    return all(float(rows[i].sg) == 1.5 and float(rows[i].sd) == 2.5 and int(rows[i].gu.sum()) == 0 for i in idx)


def test_the_parts_commit_never_writes_a_nan_scale_into_a_live_row():
    """RED before: ``write_cpu_rows`` wrote (nan, nan, 3.0) into the row (and the bytes) -- NaN for every token routed to it, the
    state. Now the whole batch is refused before the first byte: the rows keep their finite scales, no window opened, counted."""
    st, rows = _store()
    items = [(0, 0, _staged(7)), (0, 1, _staged(8, sg=NAN, su=NAN)), (0, 2, _staged(9))]
    with pytest.raises(FormhpControlError, match="non-finite global scales"):
        st.write_cpu_rows(items)
    assert _untouched(rows, (0, 1, 2)), "a byte or a scale of the batch was written before the gate"
    assert all(st.row_seq(0, r) == 0 for r in range(3)), "a write window was opened for a refused batch"
    assert st.scale_nonfinite == 1


def test_a_good_batch_still_commits_and_nothing_else_changes():
    st, rows = _store()
    assert st.write_cpu_rows([(0, 0, _staged(7)), (0, 1, _staged(8, sg=0.0))]) in ("torch", "pool")   # 0.0 is a finite scale
    assert (float(rows[0].sg), float(rows[0].sd)) == (2.0, 3.0) and int(rows[1].gu[0]) == 8 and float(rows[1].sg) == 0.0
    assert not getattr(st, "scale_nonfinite", 0)


@pytest.mark.parametrize("which", ["sg", "su", "sd"])
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_every_one_of_the_three_scales_and_every_non_finite_value_is_refused(which, bad):
    st, rows = _store()
    kw = {which: bad}
    with pytest.raises(FormhpControlError):
        st.check_cpu_row(0, 1, _staged(5, **kw))


def test_write_refuses_before_the_rows_window_opens_and_before_the_bytes():
    """The split writer (``write`` = bytes then scales): the KV-AHEAD / room-copy adoption goes through it."""
    st, rows = _store()
    with pytest.raises(FormhpControlError):
        st.write(TIER_CPU, 0, 2, _staged(6, sg=NAN, su=NAN))
    assert _untouched(rows, (2,)) and st.row_seq(0, 2) == 0


def test_every_staging_site_checks_the_staged_scales_before_it_stages_the_expert():
    """The three places a non-flip job stages CPU experts (5090 batch, 5090 multi-layer bulk, 3080 mailbox run) call ``check_cpu_row``
    right before ``staged.append`` -- and ``check_cpu_row`` is the scale gate."""
    src = inspect.getsource(SC.CascadeSwapDriver)
    sites = [i for i in range(len(src)) if src.startswith("staged.append((TIER_CPU", i)]
    assert len(sites) == 3, len(sites)
    for i in sites:
        assert "check_cpu_row(" in src[max(0, i - 220):i], src[max(0, i - 220):i]
    assert "_check_cpu_scales" in inspect.getsource(SC.HostSwapStore.check_cpu_row)
    assert "check_cpu_row(" in inspect.getsource(SC.HostSwapStore.write_cpu_rows)


def test_kv_ahead_adoption_names_a_refused_row_and_leaves_it_unadopted():
    """The scheduler thread's ``_ahead_adopt`` must not raise on a copy-down row whose scales are NaN: the row is not adopted, no holder
    claim is set, the good rows of the same job are."""
    st, rows = _store()
    tier = [ke.TIER_HOST, ke.TIER_HOST]
    slot = [5, 6]
    cpu_row = [-1, -1]
    holder = {0: {}}
    job = {"error": None, "ms": 1.0, "bytes": 0, "dropped": 0, "stop": types.SimpleNamespace(is_set=lambda: False), "k": 1,
           "done": [(0, 0, 5, 1, (2.0, 2.0, 3.0)), (0, 1, 6, 2, (NAN, NAN, 3.0))]}
    for r in (1, 2):    # the worker's byte copy: rows written, windows open until the scales close them
        st._row_seq_open(((0, r),))
        rows[r].gu.copy_(torch.full((4,), 9, dtype=torch.uint8))
    fake = types.SimpleNamespace(
        _ahead_job=job, _ahead_reserved={}, store=st, holder=holder, _row_seen={}, clock=lambda: 1.0,
        counters={"ahead_rows": 0, "ahead_stale": 0, "ahead_dropped": 0}, _ahead_unclaim=lambda j, a: None,
        _rows=lambda l: (tier, slot, cpu_row), _ahead=None, quarantine={})
    fake.note_unadopted = lambda l, r, e, exc, who: ke.HostKvElastic.note_unadopted(fake, l, r, e, exc, who)
    ke.HostKvElastic._ahead_adopt(fake)
    assert holder[0] == {1: 0}, holder                      # expert 0 adopted into row 1; the NaN one (row 2) has no claim
    assert fake.counters["ahead_rows"] == 1 and fake.counters["ahead_stale"] == 1 and fake.counters["ahead_nonfinite"] == 1
    assert float(rows[2].sg) == 1.5, "the refused row's scales changed"
    assert st.row_seq(0, 2) % 2 == 0, "review 61 (2): the refused row's window stayed open for good (the row is lost)"
    assert (0, 1) in fake.quarantine and fake.counters["rows_unadopted"] == 1


def test_room_copy_adoption_catches_the_refusal_too():
    # formhp-roomchg-1105 Hebel 5: the per-row adoption moved into ``_adopt_items`` (round-edge slices and the job's end share it)
    src = (inspect.getsource(rcp.RoomRamCopy._adopt) + inspect.getsource(rcp.RoomRamCopy._adopt_items)
           # formhp-roundside-B2-1105: the store half (side thread or here) and the claim half (round boundary)
           + inspect.getsource(rcp.RoomRamCopy._adopt_store) + inspect.getsource(rcp.RoomRamCopy._adopt_claim))
    assert "FormhpControlError" in src and 'counters["nonfinite"]' in src and "note_unadopted" in src


def test_the_fill_still_trips_on_a_row_that_is_already_live_with_a_nan_scale_by_name():
    """The read side is unchanged (a row that already carries NaN raises ``nan != nan`` when promoted): the gate is
    on the WRITE side -- with it a NaN scale cannot reach a live row, so this read never meets one."""
    src = inspect.getsource(SC.CascadeSwapDriver) + inspect.getsource(SC.HostSwapStore) + inspect.getsource(SC)
    assert "carries one global scale" in src and "bad_su = np.nonzero(sg != su)" in src
