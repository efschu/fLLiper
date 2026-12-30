"""Form B solo DFlash2 draft: flashinfer head counts and the draft decode capture (formb9 26.10.).

formb9 died capturing the draft decode graph: flashinfer PrefillPlanImpl "num_qo_heads 32 should be divisible by
num_kv_heads 6". The solo host builds the drafter weight-TP=1 (32 q / 8 kv, pool 8 kv heads), but the backend derived
its counts from attn_tp_size=3 under the base plan [1,0,0]: q honours allow_zero -> 32, kv does not -> [6,1,1][0] = 6.
"""

import types
from types import SimpleNamespace

import pytest

from flliper.srt.configs.model_config import ModelConfig
from flliper.srt.distributed import utils as dist_utils
from flliper.srt.layers.attention import flashinfer_backend as fb
from flliper.srt.runtime_context import get_parallel
from flliper.srt.speculative import dflash_worker_v2 as dw


class _DraftMC:
    """The DFlash2 draft's head geometry with the REAL ModelConfig kv derivation bound."""

    is_draft_model = True
    get_num_kv_heads = ModelConfig.get_num_kv_heads
    _uneven_tp_num_kv_heads = staticmethod(ModelConfig._uneven_tp_num_kv_heads)

    def __init__(self, q=32, kv=8):
        self.num_attention_heads = q
        self._kv = kv

    def get_total_num_kv_heads(self):
        return self._kv


def _runner(*, draft=True, solo_host=True, q=32, kv=8):
    return SimpleNamespace(
        is_draft_worker=draft, is_draft_solo_host=solo_host, model_config=_DraftMC(q, kv)
    )


@pytest.fixture
def form_b_plan(monkeypatch):
    """The formb9 geometry: TP=3, --rank-tp-ratio 1,0,0 (zero-width peers admitted)."""
    dist_utils.set_tp_partition_ratios([1, 0, 0], allow_zero=True)
    monkeypatch.setattr(fb, "_FORMHP_SOLO_DRAFT_HEADS_LOGGED", False)
    with get_parallel().override(attn_tp_size=3, attn_tp_rank=0, tp_size=3, tp_rank=0):
        yield
    dist_utils.set_tp_partition_ratios(None)


def test_root_cause_kv_unit_split_reserves_a_head_per_rank():
    # The kv path (partition_sizes without allow_zero) vs the q path (allow_zero from the plan).
    assert dist_utils.partition_units(8, [1, 0, 0]) == [6, 1, 1]
    assert dist_utils.partition_units(8, [1, 0, 0], allow_zero=True) == [8, 0, 0]


def test_formhp_solo_host_draft_plans_all_heads(monkeypatch, form_b_plan):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    assert fb._local_attn_head_counts(_runner()) == (32, 8)


def test_without_formhp_the_derivation_is_unchanged(monkeypatch, form_b_plan):
    # Form A keeps the old (group-split) numbers byte-identical -- this is exactly the 32/6 formb9 handed flashinfer.
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    assert fb._formhp_solo_draft_full_head_counts(_runner()) is None
    assert fb._local_attn_head_counts(_runner()) == (32, 6)


@pytest.mark.parametrize("draft,solo_host", [(False, True), (True, False), (False, False)])
def test_formhp_scope_is_the_solo_host_draft_only(monkeypatch, form_b_plan, draft, solo_host):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    r = _runner(draft=draft, solo_host=solo_host)
    assert fb._formhp_solo_draft_full_head_counts(r) is None
    assert fb._local_attn_head_counts(r) == (32, 6)


def test_formhp_solo_draft_refuses_a_non_gqa_ratio(monkeypatch, form_b_plan):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    with pytest.raises(ValueError, match="not a whole multiple"):
        fb._formhp_solo_draft_full_head_counts(_runner(q=30, kv=8))


def test_formhp_solo_draft_heads_logged_once(monkeypatch, form_b_plan, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    caplog.set_level("INFO", logger=fb.logger.name)
    for _ in range(3):  # backend + prefill updater + decode updater
        fb._local_attn_head_counts(_runner())
    lines = [r.getMessage() for r in caplog.records if "FORMHP-DRAFT-HEADS" in r.getMessage()]
    assert lines == [
        "FORMHP-DRAFT-HEADS solo draft flashinfer plan heads q=32 kv=8 (weight-TP=1 drafter, "
        "= draft KV pool) instead of the group split over attn_tp_size=3"
    ]


# --- the draft decode capture under Form B: ON by default, named eager fallback -------------------------------



def _worker(capture_raises=None):
    calls = []
    installed = []

    def init_cuda_graphs(capture_decode_cuda_graph=True):
        calls.append(capture_decode_cuda_graph)
        if capture_raises is not None and capture_decode_cuda_graph:
            raise capture_raises

    dmr = SimpleNamespace(capture_tail_hooks=[], _install_eager_only_runners=installed.append)
    w = SimpleNamespace(
        _solo_is_shadow=False,
        draft_kv_only=False,
        _spec_solo_is_host=True,
        draft_model_runner=dmr,
        server_args=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(backend="full"))
        ),
        device="cuda",
        gpu_id=0,
        _draft_sampler=None,
        _draft_worker=SimpleNamespace(init_cuda_graphs=init_cuda_graphs),
        _maybe_build_draft_sampler=lambda: None,
        _prove_drawn_rounds=lambda: None,           # (the self-tests in front of the capture: test_dflash_drawn_rounds_proven_1228)
        _install_draft_pad_sink=lambda: "stub",     # formhp-bootfix-1110: the stub of before padsink-1102 (init_cuda_graphs calls both)
        _zero_draft_hole_slot=lambda why: 0,
    )
    w._formhp_draft_eager_fallback = types.MethodType(
        dw.DFlashWorkerV2._formhp_draft_eager_fallback, w
    )
    w._draft_graph_min_free_gb = types.MethodType(dw.DFlashWorkerV2._draft_graph_min_free_gb, w)
    return w, calls, installed


@pytest.fixture
def plenty_of_memory(monkeypatch):
    import flliper.srt.utils as fu

    monkeypatch.setattr(fu, "get_available_gpu_memory", lambda *a, **k: 2.47)
    monkeypatch.setattr(dw, "is_cuda", lambda: True)


def test_formhp_draft_decode_capture_is_on(monkeypatch, plenty_of_memory, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    caplog.set_level("INFO")
    w, calls, installed = _worker()
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [True]
    assert installed == []
    assert w.draft_model_runner.spec_solo_rank_local_graphs is True
    msgs = [r.getMessage() for r in caplog.records]
    assert any("FORMHP-DRAFT-GRAPH DFLASH draft decode cuda graph CAPTURED" in m for m in msgs)
    assert not any("draft decode cuda graph disabled" in m for m in msgs)


def test_formhp_draft_capture_failure_falls_back_to_eager(monkeypatch, plenty_of_memory, caplog):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFT_GRAPH_EAGER_OK", "1")   # formhp-bootfix-1110: the user's switch; without it the failure is a named DraftGraphCaptureDefect
    w, calls, installed = _worker(capture_raises=RuntimeError("Capture cuda graph failed: boom\nmore"))
    sampler, hook, other = object(), object(), object()
    w._maybe_build_draft_sampler = lambda: sampler
    monkeypatch.setattr(dw, "make_draft_sampler_capture_hook", lambda s: hook if s is sampler else None)
    w.draft_model_runner.capture_tail_hooks.append(other)  # a foreign hook survives the fallback
    dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert calls == [True]
    assert len(installed) == 1 and "EAGER after a failed decode capture" in installed[0]
    assert w._draft_sampler is None and w.draft_model_runner.capture_tail_hooks == [other]
    assert any(
        "FORMHP-DRAFT-GRAPH FALLBACK EAGER" in r.getMessage() and "boom" in r.getMessage()
        for r in caplog.records
    )


def test_without_formhp_capture_failure_still_raises(monkeypatch, plenty_of_memory):
    monkeypatch.delenv("FLLIPER_FORMHP", raising=False)
    w, calls, installed = _worker(capture_raises=RuntimeError("boom"))
    with pytest.raises(RuntimeError, match="boom"):
        dw.DFlashWorkerV2.init_cuda_graphs(w)
    assert installed == []
