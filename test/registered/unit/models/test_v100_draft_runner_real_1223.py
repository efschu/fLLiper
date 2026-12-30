# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1223: the REAL draft recorders, through their own constructors and the whole capture loop, with the draft fork.

THE METAL (boot c6b3c872c1): ``EAGLEDraftCudaGraphRunner.__init__`` -> ``capture`` -> ``_capture_one_stream`` -> ``_capture_fork_orders`` -> ``_capture_graph_size``:
"'EAGLEDraftCudaGraphRunner' object has no attribute 'ragged_verify_mode'". The two draft recorders never run the base recorder's __init__; test_v100_draft_fork_1223 had a stand-in in their place.

Here only the card is replaced: its streams, ``torch.cuda.CUDAGraph``, the graph context, the memory pool's handle, the free-memory reading. Real are both recorders, the capture loop, the
graph backend with its warm-ups, the graph keys, ``draft_forward`` of the draft worker, the replay of a width, and the fork with its guard."""
from __future__ import annotations

import contextlib
import logging
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flliper.srt import formhp_window_fork as fk  # noqa: E402
from flliper.srt.distributed import parallel_state  # noqa: E402
from flliper.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig  # noqa: E402
from flliper.srt.layers.attention import formhp_commit_graph as cg  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode  # noqa: E402
from flliper.srt.model_executor.runner import decode_cuda_graph_runner as dcr  # noqa: E402
from flliper.srt.model_executor.runner.shape_key import ShapeKey  # noqa: E402
from flliper.srt.runtime_context import get_parallel  # noqa: E402
from flliper.srt.speculative.eagle_draft_cuda_graph_runner import EAGLEDraftCudaGraphRunner  # noqa: E402
from flliper.srt.speculative.eagle_draft_extend_cuda_graph_runner import EAGLEDraftExtendCudaGraphRunner  # noqa: E402
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="stage-a-test-cpu")

D = fk.DRAFT
HID, VOCAB, STEPS, WIDTHS = 16, 32, 3, [1, 2, 4]


class _Stream:
    cuda_stream = 0

    def __init__(self, name):
        self.name = name

    def wait_stream(self, other):
        pass


class _Graph:
    """torch.cuda.CUDAGraph: remembers that it was replayed."""

    def __init__(self, keep_graph=False):
        self.replays = 0

    def replay(self):
        self.replays += 1


@pytest.fixture
def card(monkeypatch):
    e = NS(capturing=False, nodes=0, main=_Stream("main"), side=[], recorded=0)
    now = [e.main]

    @contextlib.contextmanager
    def on(stream):
        old, now[0] = now[0], stream
        try:
            yield
        finally:
            now[0] = old

    @contextlib.contextmanager
    def graph(cuda_graph, pool=None, stream=None, **_kw):
        assert not e.capturing
        e.capturing = True
        e.recorded += 1
        try:
            yield
        finally:
            e.capturing = False

    def side(device):
        assert not e.capturing, "a side stream made while something is recorded"
        e.side.append(str(device))
        return _Stream("side")

    @contextlib.contextmanager
    def graph_capture(stream=None):
        yield NS(stream=e.main)

    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: now[0])
    monkeypatch.setattr(torch.cuda, "stream", on)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: e.capturing)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _Graph)
    monkeypatch.setattr(torch.cpu, "graph", graph, raising=False)
    monkeypatch.setattr(torch.cpu, "graph_pool_handle", lambda: (0, 1), raising=False)
    monkeypatch.setattr(cg, "private_capture_stream", side)
    monkeypatch.setattr(fk, "tail", lambda stream: (e.nodes,) if stream is e.main else (99,))
    monkeypatch.setattr(dcr, "graph_capture", graph_capture)
    monkeypatch.setattr(dcr, "get_available_gpu_memory", lambda *a, **k: 0.0)
    monkeypatch.setattr(parallel_state, "_TP", NS(world_size=1, barrier=lambda: None))       # a world of one rank
    for f in fk.FORKS:
        monkeypatch.delenv(f.env, raising=False)
    fk.reset_for_tests()
    with get_parallel().override(attn_cp_size=1, tp_rank=0, attn_tp_size=1, tp_size=1):
        yield e
    fk.reset_for_tests()


class _Block:
    """The drafter's block as the runners see it: router and experts on the side stream beside the attention (``Fork.beside``) while a pass is recorded or warmed up for it, whole otherwise.
    (The block itself, with its weights: test_v100_draft_fork_1223.)"""

    def __init__(self, card):
        self.card, self.orders, self.stray_at = card, [], None

    def __call__(self, rows):
        x = torch.ones(rows, HID)

        def experts():
            if self.card.capturing and rows == self.stray_at:
                self.card.nodes += 1                                                      # a kernel that went to the main stream
            return x * 2

        fork = D.on()
        if self.card.capturing:
            self.orders.append((rows, int(fork)))
        a, b = D.beside(experts, lambda: x * 3, torch.device("cpu"), self.card.capturing, 0) if fork else (experts(), x * 3)
        return a + b


def _worker(card):
    """The draft worker and its model runner: the fields the recorders read, no more -- a field missing HERE fails by name."""
    from flliper.srt.speculative.eagle_worker_v2 import EagleDraftWorker

    block = _Block(card)
    args = NS(pp_size=1, disable_cuda_graph_padding=False, enable_profile_cuda_graph=False, speculative_num_steps=STEPS, speculative_eagle_topk=1, speculative_num_draft_tokens=STEPS + 1,
              max_running_requests=max(WIDTHS), speculative_use_rejection_sampling=False, enable_dp_attention=False, disable_attn_tp_gather=True, enable_dp_lm_head=False, moe_dense_tp_size=None, enable_memory_saver=False,
              enable_cudagraph_gc=True, debug_cuda_graph=False, enable_pdmux=False, enable_two_batch_overlap=False, enable_torch_compile=False, torch_compile_max_bs=0, dp_size=1,
              cuda_graph_config=CudaGraphConfig(decode=PhaseConfig(bs=list(WIDTHS), max_bs=max(WIDTHS))), flashinfer_allreduce_fusion_backend=None, attention_backend="fa3")
    cfg = NS(vocab_size=VOCAB, hidden_size=HID, spec_hidden_size=HID, dtype=torch.float32, hf_config=NS(architectures=["MistralLarge5MTP"], vocab_size=VOCAB))
    out = lambda rows: NS(next_token_logits=block(rows)[:, :1] * torch.arange(VOCAB, dtype=torch.float32), hidden_states=torch.zeros(rows, HID), customized_info=None)   # noqa: E731
    mr = NS(device="cpu", gpu_id=0, tp_size=1, dp_size=1, pp_size=1, server_args=args, model_config=cfg, tp_group=NS(barrier=lambda: None, ca_comm=None), dtype=torch.float32,
            spec_algorithm=SpeculativeAlgorithm.EAGLE, is_draft_worker=True, is_draft_model_runner=True, is_weightless_head=False, is_weightless_worker=False, device_timer=None, canary_manager=None,
            req_to_token_pool=NS(size=max(WIDTHS), req_to_token=torch.zeros(1)), token_to_kv_pool=None, graph_shared_output=NS(get_logits_buffer=lambda vocab, rows: torch.zeros(rows, vocab)),
            model=NS(forward=lambda ids, pos, fb: out(int(ids.shape[0])), _can_torch_compile=True), attn_backend=None, page_size=64)
    mr.forward = lambda fb, *a, **k: NS(logits_output=out(int(fb.batch_size)), can_run_graph=False)
    be = NS(init_cuda_graph_state=lambda *a: None, get_cuda_graph_seq_len_fill_value=lambda: 1, init_forward_metadata_in_graph=lambda fb: None,
            init_forward_metadata_out_graph=lambda fb, in_capture=False: None, on_after_cuda_graph_warmup=lambda: None, init_forward_metadata=lambda fb: None)
    be.attn_backends = [be] * STEPS
    mr.draft_attn_backend = be
    w = EagleDraftWorker.__new__(EagleDraftWorker)                                        # its methods are the real ones; its __init__ would load a model
    for k, v in dict(draft_runner=mr, draft_attn_backend=be, draft_extend_attn_backend=be, speculative_num_steps=STEPS, speculative_num_draft_tokens=STEPS + 1, topk=1, server_args=args,
                     speculative_algorithm=SpeculativeAlgorithm.EAGLE, hot_token_id=None, device="cpu", survival_probe=None, mtp_rule=None).items():
        setattr(w, k, v)
    w._init_dsa_index_share_state()
    w._rebuild_topk1_chain_buffers()
    return w, block


RUNNERS = [EAGLEDraftCudaGraphRunner, EAGLEDraftExtendCudaGraphRunner]


@pytest.mark.parametrize("cls", RUNNERS)
def test_the_real_recorder_records_every_width_with_the_fork(card, caplog, cls):
    w, block = _worker(card)
    with caplog.at_level(logging.INFO, logger=fk.logger.name):
        r = cls(w)
    assert type(r) is cls and r._fork_orders == {bs: (1,) for bs in WIDTHS} and r._fork_of is D
    assert card.recorded == len(WIDTHS) and set(r.backend._graphs) == {ShapeKey(size=bs) for bs in WIDTHS} and card.side == ["cpu"]
    assert {o for _rows, o in block.orders} == {1} and D.off_why() is None
    said = [m.getMessage() for m in caplog.records if "ML5-DRAFT-FORK SELFTEST" in m.getMessage()]
    assert len(said) == 1 and "SELFTEST OK" in said[0] and "recorded widths 1,2,4" in said[0] and cls.__name__ in said[0]


@pytest.mark.parametrize("cls", RUNNERS)
def test_a_stray_kernel_records_the_width_again_in_the_old_order(card, caplog, cls):
    w, block = _worker(card)
    tokens = 1 if cls is EAGLEDraftCudaGraphRunner else STEPS + 1
    block.stray_at = 2 * tokens
    with caplog.at_level(logging.INFO, logger=fk.logger.name):
        r = cls(w)
    # widest first: 4 forked, 2 forked and strayed -> again in the old order, 1 in the old order from the start (nothing of it forks: no entry)
    assert r._fork_orders == {4: (1,), 2: (0,)} and card.recorded == len(WIDTHS) + 1
    assert set(r.backend._graphs) == {ShapeKey(size=bs) for bs in WIDTHS}
    assert [o for rows, o in block.orders if rows == tokens] and {o for rows, o in block.orders if rows == tokens} == {0}
    assert "bs 2" in D.off_why() and any("SELFTEST OFF" in m.getMessage() for m in caplog.records)
    assert fk.WINDOW.off_why() is None


@pytest.mark.parametrize("cls", RUNNERS)
@pytest.mark.parametrize("env", ["0", None])
def test_without_a_fork_nothing_is_noted(card, monkeypatch, cls, env):
    """The switch, and a drafter whose block never forks (every other model): the loop is the one of before."""
    w, block = _worker(card)
    if env is not None:
        monkeypatch.setenv(D.env, env)
    else:
        monkeypatch.setattr(D, "on", lambda: False)
    r = cls(w)
    assert r._fork_orders is None and card.recorded == len(WIDTHS) and {o for _rows, o in block.orders} == {0}


def test_a_recorded_width_replays_through_the_runners_own_execute(card):
    w, _block = _worker(card)
    r = EAGLEDraftCudaGraphRunner(w)
    from flliper.srt.speculative.eagle_info import EagleDraftInput

    bs = 3
    fb = ForwardBatch(forward_mode=ForwardMode.DECODE, batch_size=bs, input_ids=None, req_pool_indices=torch.zeros(bs, dtype=torch.int64), seq_lens=torch.ones(bs, dtype=torch.int64),
                      seq_lens_cpu=torch.ones(bs, dtype=torch.int64), extend_seq_lens=torch.ones(bs, dtype=torch.int32), extend_seq_lens_cpu=[1] * bs,
                      out_cache_loc=torch.arange(bs * STEPS), seq_lens_sum=bs, positions=torch.zeros(bs, dtype=torch.int64), mrope_positions=torch.zeros(3, bs, dtype=torch.int64),
                      spec_algorithm=SpeculativeAlgorithm.EAGLE, sampling_info=NS(temperatures=torch.ones(bs, 1)),
                      spec_info=EagleDraftInput(topk_p=torch.zeros(bs, 1), topk_index=torch.zeros(bs, 1, dtype=torch.int64), draft_probs=None, hidden_states=torch.zeros(bs, HID)))
    assert r.can_run_graph(fb)
    r.execute(fb)
    assert {k.size: g.replays for k, g in r.backend._graphs.items()} == {1: 0, 2: 0, 4: 1}          # padded to the next width, replayed once
