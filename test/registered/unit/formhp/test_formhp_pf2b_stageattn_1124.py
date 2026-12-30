# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2b-stageattn-1124 (98): a stage runner's hybrid GDN + QSA backend is built without the stock full-attention backend the wrapper replaces --
no flashinfer float workspace (384 MiB, kept for good, booked by no plan) on a stage card. Every boot since Z1C09: live_cap 573 -> 171 MiB after the
first episode; Z1C12: "LEND refused: Bar1Unavailable ... 4194304 B contiguous of 285021184 B" for the cut 24/12/12. CPU only."""
from __future__ import annotations

from types import SimpleNamespace

from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt.layers.attention import attention_registry as AR
from flliper.srt.layers.attention.qsa import config as QC


def _mr(calls, *, gdn=True, draft=False):
    return SimpleNamespace(hybrid_gdn_config=object() if gdn else None, is_draft_worker=draft, model_config=SimpleNamespace(hf_config=object()),
                           server_args=SimpleNamespace(get_attention_backends=lambda: ("flashinfer", "flashinfer")),
                           _get_attention_backend=lambda: calls.append("factory") or "FACTORY", token_to_kv_pool="KV")


def _alloc():
    return SimpleNamespace(kvcache=None, get_kvcache=lambda: None)


def test_a_qsa_gdn_stage_never_builds_the_backend_the_wrapper_replaces(monkeypatch):
    calls = []
    monkeypatch.delenv(SV.STAGE_ATTN_DIRECT_ENV, raising=False)
    monkeypatch.setattr(QC, "is_qwen_qsa", lambda cfg: True)
    monkeypatch.setattr(AR, "attn_backend_wrapper", lambda runner, full: calls.append(("wrapper", full, runner.req_to_token_pool)) or "HYBRID")
    mr = _mr(calls)
    al = _alloc()
    srun = SV.stage_runner(mr, "POOL", al)
    assert srun.attn_backend == "HYBRID" and calls == [("wrapper", None, "POOL")]       # the wrapper alone, on the COPY with the stage's pools
    assert srun.prefill_attention_backend_str == "flashinfer" and srun.init_new_workspace is False and al.kvcache == "KV"
    assert srun is not mr and not hasattr(mr, "attn_backend")


def test_every_other_case_takes_the_runners_factory(monkeypatch):
    monkeypatch.setattr(AR, "attn_backend_wrapper", lambda runner, full: (_ for _ in ()).throw(AssertionError("not here")))
    for qsa, kw, env in ((False, {}, None), (True, {"gdn": False}, None), (True, {"draft": True}, None), (True, {}, "0")):
        calls = []
        monkeypatch.setattr(QC, "is_qwen_qsa", lambda cfg, q=qsa: q)
        if env is None:
            monkeypatch.delenv(SV.STAGE_ATTN_DIRECT_ENV, raising=False)
        else:
            monkeypatch.setenv(SV.STAGE_ATTN_DIRECT_ENV, env)
        assert SV.stage_runner(_mr(calls, **kw), "POOL", _alloc()).attn_backend == "FACTORY" and calls == ["factory"]


def test_a_wrapper_that_raises_falls_back_to_the_factory(monkeypatch):
    calls = []
    monkeypatch.delenv(SV.STAGE_ATTN_DIRECT_ENV, raising=False)
    monkeypatch.setattr(QC, "is_qwen_qsa", lambda cfg: True)

    def boom(runner, full):
        raise TypeError("the wrapper read the stock backend")

    monkeypatch.setattr(AR, "attn_backend_wrapper", boom)
    assert SV.stage_runner(_mr(calls), "POOL", _alloc()).attn_backend == "FACTORY" and calls == ["factory"]


def test_the_wrapper_replaces_the_full_backend_for_qsa_before_any_use():
    # the premise of (98), read from the wrapper itself: for a hybrid GDN model with QSA the passed backend is overwritten, and nothing reads it before
    src = open(AR.__file__).read()
    body = src[src.index("def attn_backend_wrapper"):]
    gdn = body[body.index("if runner.hybrid_gdn_config is not None:"):body.index("elif runner.mamba2_config is not None:")]
    assert "full_attn_backend = QwenSparseAttnBackend(runner)" in gdn
    head = body[:body.index("full_attn_backend = QwenSparseAttnBackend(runner)")]
    uses = [ln for ln in head.splitlines()[1:] if "full_attn_backend" in ln and "MiniMaxHybridAttnBackend" not in ln and "sparse_backend" not in ln]
    assert all(ln.strip().startswith(("full_attn_backend,", "#")) for ln in uses), uses


def test_103_the_pass_join_sees_the_hosts_abort_while_it_waits():
    """formhp-pf2b-passjoin-1124 (103). Z1C21: the host aborted a pass, the stage cards' main threads stood in one join until the pass timeout
    (900 s) while their pass threads waited for a block that never came; the host's put-back waited 90 s per card."""
    import threading
    import time

    gate, seen, handed = threading.Event(), {"end": False}, []
    th = threading.Thread(target=gate.wait, daemon=True)
    th.start()

    def ended(ep, threads, b, errors):
        handed.append((ep, [t.is_alive() for t in threads]))
        gate.set()                                           # the close thread frees the waits: the pass thread ends
        return True

    svc = SimpleNamespace(_end_seen=lambda: seen["end"], _ended_mid_pass=ended)
    t0 = time.monotonic()
    threading.Timer(0.15, lambda: seen.__setitem__("end", True)).start()
    assert SV.WorkerStageService._join_or_end(svc, 7, [th], None, [], time.monotonic() + 30.0) is True
    assert time.monotonic() - t0 < 5.0 and handed == [(7, [True])]
    th.join(2)
    # no abort: the join ends with the thread; the deadline ends it without an abort (the caller names the threads that still run)
    done = threading.Thread(target=lambda: None)
    done.start()
    assert SV.WorkerStageService._join_or_end(SimpleNamespace(_end_seen=lambda: False, _ended_mid_pass=None), 7, [done], None, [], time.monotonic() + 5.0) is False
    hang = threading.Event()
    th2 = threading.Thread(target=hang.wait, daemon=True)
    th2.start()
    t0 = time.monotonic()
    assert SV.WorkerStageService._join_or_end(SimpleNamespace(_end_seen=lambda: False, _ended_mid_pass=None), 7, [th2], None, [], time.monotonic() + 0.2) is False
    assert 0.15 < time.monotonic() - t0 < 3.0 and th2.is_alive()
    hang.set()


def test_127_a_stage_that_sees_the_end_sends_nothing_of_its_block():
    """Z1C36: the card in front of a stopped card queued its hand-over after the abort and stood 31 s behind a credit that
    never came."""
    import pytest

    from flliper.srt import formhp_pf2b_stagesvc as SV

    st = SV._RealStage.__new__(SV._RealStage)
    st.should_stop = lambda: False
    st._ended_before_emit()                                   # the episode stands: the block's results go out
    st.should_stop = lambda: True
    with pytest.raises(SV._PassEnded) as ei:
        st._ended_before_emit()
    assert "before this block's results went out" in str(ei.value)
    st.should_stop = None                                     # a stage without the checkpoint (a test's toy): nothing
    st._ended_before_emit()
