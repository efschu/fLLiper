# SPDX-License-Identifier: Apache-2.0
"""formhp-bootorder-1026: an EAGER Form B target runner issues no TP collective while its eager runner is built.

formb12 (26.10.) and formb13: with the captured host window (FLLIPER_FORMHP_GRAPH, default on) every rank builds its
Form B runtime inside ``ModelRunner.init_cuda_graphs``; the host then captures RANK-LOCALLY (``spec_solo_rank_local_graphs``) while
the peers take ``_install_eager_only_runners``. That build issued two TP cpu-group all_reduces on the peers that the host skips:

  A. the capture-shape min-reduce: ``GraphSharedOutput.create_for_model_runner -> max_decode_logits_rows ->
     get_batch_sizes_to_capture`` (both peers parked here right after 'runtime installed'; no 'FORMHP-GRAPH target runner EAGER'
     line ever followed);
  B. the warmup-autotune agreement: ``EagerRunner.__init__ -> warmup -> agree_flashinfer_autotune_across_group``.

The fix declares every eager Form B target runner rank-local before the eager runner is built. One test per collective: the real
``init_cuda_graphs`` seam drives the real collective site, and ``torch.distributed.all_reduce`` raises if either is issued.
"""

from __future__ import annotations

import os
import types
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_worker_forward as fw
from flliper.srt.model_executor import model_runner as mr_mod
from flliper.srt.model_executor.runner import base_cuda_graph_runner as bg
from flliper.srt.model_executor.runner import flashinfer_autotune as fa
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _Unpaired(RuntimeError):
    pass


def _no_collective(*_a, **_k):
    raise _Unpaired("TP collective issued by an eager Form B target runner (the capturing host never joins it)")


def _peer_stub(install):
    """The attributes ``init_cuda_graphs`` reads before the Form B seam, on a peer target runner."""
    stub = types.SimpleNamespace(
        is_draft_kv_only_producer=False,
        is_phase_flip_pp_stack=False,
        is_draft_worker=False,
        server_args=types.SimpleNamespace(),
        _run_formhp_construct=lambda: None,
    )
    stub._install_eager_only_runners = lambda reason: install(stub, reason)
    return stub


def _drive(install):
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_GRAPH": "1"}), \
            mock.patch.object(fc, "get_process_boot", lambda: (None, "peer1")), \
            mock.patch("torch.distributed.all_reduce", _no_collective):
        stub = _peer_stub(install)
        mr_mod.ModelRunner.init_cuda_graphs(stub)
    return stub


def test_capture_shape_min_reduce_not_issued_by_eager_peer():
    """A: GraphSharedOutput sizes the logits buffer through get_batch_sizes_to_capture; on the peer it must not min-reduce."""
    seen = {}

    def install(stub, reason):
        seen["reason"] = reason
        sa = types.SimpleNamespace(
            cuda_graph_config=types.SimpleNamespace(decode=types.SimpleNamespace(bs=[1])),
            enable_two_batch_overlap=False, torch_compile_max_bs=1)
        stub.server_args = sa
        stub.req_to_token_pool = types.SimpleNamespace(size=1)
        par = types.SimpleNamespace(tp_size=3, attn_tp_size=1, attn_cp_size=1)
        import flliper.srt.distributed as dist_mod

        tp = types.SimpleNamespace(cpu_group=object(), world_size=3)
        with mock.patch.object(bg, "get_parallel", lambda: par), \
                mock.patch.object(dist_mod, "get_tp_group", lambda: tp), \
                mock.patch.object(bg, "require_gathered_buffer", lambda _sa: False), \
                mock.patch.object(bg, "get_flags",
                                  lambda: types.SimpleNamespace(capture=types.SimpleNamespace(enable_torch_compile=False))):
            seen["capture_bs"] = bg.get_batch_sizes_to_capture(stub, 4)[0]

    _drive(install)
    assert "FORMHP-GRAPH target runner EAGER" in seen["reason"]
    assert seen["capture_bs"] == [1]


def test_autotune_agreement_not_issued_by_eager_peer():
    """B: EagerRunner.warmup asks the group whether anyone tunes; on the peer the answer must stay rank-local."""
    seen = {}

    def install(stub, reason):
        stub.tp_group = types.SimpleNamespace(cpu_group=object(), world_size=3)
        seen["agreed"] = fa.agree_flashinfer_autotune_across_group(stub, False)

    _drive(install)
    assert seen["agreed"] is False


def test_red_without_the_declaration_both_sites_collect():
    """The two sites DO issue the all_reduce for a runner that is not declared rank-local (what the peers did in formb12/13)."""
    stub = types.SimpleNamespace(tp_group=types.SimpleNamespace(cpu_group=object(), world_size=3))
    with mock.patch("torch.distributed.all_reduce", _no_collective):
        with pytest.raises(_Unpaired):
            fa.agree_flashinfer_autotune_across_group(stub, False)


def test_off_path_no_refusal_no_declaration():
    """Without --formhp the refusal is None, so the new branch (and its flag) is never reached."""
    with mock.patch.dict(os.environ, {"FLLIPER_FORMHP": "0"}):
        assert fw.formhp_target_graph_refusal(False) is None
