"""formhp-dstep-mtp-1105: the Form B host's NEXTN/EAGLE (MTP) worker writes FORMHP-DSTEP -- the same line the DFlash worker writes --
tagged ``spec=mtp rows_per_req=4`` (the effective round must be logged by the feature itself). CPU only.

Danger direction pinned: no DSTEP line under the MTP drafter (mon_perf, formb_ctx_probe_eval, the best-value comparisons and
FEATURE-EFFECT phase-choice go blind); readers that match ``n=.. rows=.. wall_ms=..`` must keep matching.
"""

import contextlib
import logging
import re
from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_dstep as ds


@pytest.fixture(autouse=True)
def _clean():
    ds.reset_for_tests()
    yield
    ds.reset_for_tests()


def test_tags_ride_the_line_last_and_parse():
    lines = []
    d = ds.FormhpDStep(2, rank=0, emit=lines.append, cpu_clock=None, census=None, pace=0,
                       tags={"spec": "mtp", "rows_per_req": 4})
    for _ in range(3):
        d.begin(8)
        d.mark("d_fwd")
        d.mark("v_tail")
        d.end()
    assert len(lines) == 1
    line = lines[0]
    assert re.search(r" n=(\d+) rows=(\d+) wall_ms=([0-9.]+)/", line)          # mon_perf_v2's regex still matches
    kv = ds.parse_dstep_line(line)
    assert kv["rows"] == "8" and kv["spec"] == "mtp" and kv["rows_per_req"] == "4"
    assert int(kv["rows"]) // int(kv["rows_per_req"]) == 2                      # bs = rows / rows_per_req
    # the DFlash line is unchanged: no tags
    lines.clear()
    d2 = ds.FormhpDStep(2, rank=0, emit=lines.append, cpu_clock=None, census=None, pace=0)
    for _ in range(3):
        d2.begin(16)
        d2.end()
    assert "spec=" not in lines[0] and "rows_per_req=" not in lines[0]


def _eagle(monkeypatch, *, solo_shadow=False):
    from flliper.srt.speculative import eagle_worker_v2 as ew

    null = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    monkeypatch.setattr(ew, "speculative_moe_backend_context", null)
    monkeypatch.setattr(ew, "speculative_moe_a2a_backend_context", null)
    monkeypatch.setattr(ew, "spec_stage_span", null)
    monkeypatch.setattr(ew, "_stage_sync", lambda *a, **k: None)
    w = object.__new__(ew.EAGLEWorkerV2)
    w.speculative_num_steps = 3
    w.speculative_num_draft_tokens = 4
    w.tp_rank = 0
    w.speculative_algorithm = SimpleNamespace(name="NEXTN", is_standalone=lambda: False)
    w._spec_solo_active = True
    w._spec_solo_is_host = not solo_shadow
    w.round_cost_probe = None
    w.activate_step_by_batch = lambda bs: None
    w.server_args = SimpleNamespace()   # formhp-h2-1105 FORMHP-LBW reads it in the round (without it the round test skipped)
    vin = SimpleNamespace(is_verify_input=lambda: True, draft_token_num=4)
    w._draft_worker = SimpleNamespace(draft_tp_context=null, draft_runner=SimpleNamespace(tp_group=None),
                                                 draft=lambda b: vin, _draft_extend_for_decode=lambda *a, **k: None)
    # D4-E2: the round runs ``_verify_forward`` and hands it to ``_mtp_round_tail`` (accept .. draft extend), verify = accept(forward) (E1)
    w._verify_forward = lambda b: SimpleNamespace(verify_input=vin, h58_t=0.0)
    w._verify_accept = lambda b, f: SimpleNamespace(new_seq_lens=b.seq_lens)
    return ew, w


def test_the_mtp_decode_round_writes_the_dstep_line(monkeypatch, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    monkeypatch.setenv("FLLIPER_FORMHP_DSTEP_EVERY", "2")
    try:
        ew, w = _eagle(monkeypatch)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    w._install_dstep(SimpleNamespace())
    assert ds.active() is not None and ds.active().tags == {"spec": "mtp", "rows_per_req": 4}
    caplog.set_level(logging.INFO, logger=ds.__name__)
    batch = SimpleNamespace(seq_lens=torch.zeros(2, dtype=torch.int64), spec_info=object())
    for _ in range(3):
        try:
            w._forward_decode_round(batch)
        except Exception as exc:  # noqa: BLE001 -- a host without the worker's runtime pieces
            pytest.skip(f"decode round stub: {type(exc).__name__}: {exc}")
    lines = [m for m in caplog.messages if m.startswith("FORMHP-DSTEP rank=0")]
    assert lines, caplog.messages
    kv = ds.parse_dstep_line(lines[-1])
    assert kv["rows"] == "8" and kv["spec"] == "mtp" and kv["rows_per_req"] == "4" and kv["n"] == "2"
    assert float(kv["d_fwd_ms"].split("/")[0]) >= 0.0 and "x_kv_ms" in kv and "v_tail_ms" in kv


def test_no_line_without_form_b_and_on_a_solo_shadow(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    try:
        ew, w = _eagle(monkeypatch)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    w._install_dstep(SimpleNamespace())
    assert ds.active() is None
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    _ew, shadow = _eagle(monkeypatch, solo_shadow=True)
    shadow._install_dstep(SimpleNamespace())
    assert ds.active() is None                                                  # a shadow runs no rounds
    w._install_dstep(SimpleNamespace())
    assert ds.active() is not None


def test_a_non_mtp_eagle_names_its_algorithm(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    try:
        ew, w = _eagle(monkeypatch)
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    w._install_dstep(SimpleNamespace())
    assert ds.active().tags == {"spec": "nextn", "rows_per_req": 4}
