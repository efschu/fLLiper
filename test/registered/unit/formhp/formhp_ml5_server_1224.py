# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1224: the Mistral's rank as the server has it, without a card -- every CLASS on the way of a round is the server's own: ``ModelRunner`` (forward, the rotary check, the eager runner, the start state's
copy, the sampler's door), ``DecodeCudaGraphRunner`` through its own constructor (its buffers, its registry, the recording of every width and of the wide round, load, launch), ``TpModelWorker``,
``EAGLEWorkerV2`` and ``EagleDraftWorker`` (the tree of a chain, the verify), ``ForwardBatch.init_new``, ``MistralLarge5ForCausalLM.forward`` with the logits processor, both attention backends and the pools.

WHY. Four starts of the night of 24.12. ended on an attribute a stand-in did not have, or a value the model answers with ("nothing"). An object made here holds only what its constructor would have given it: what
the code reads and this file does not set raises, as it would on the rig.

What stands in for the card: a "recording" is the forward itself, run again at every launch into the tensors the first run returned (:class:`Recorder`); streams and events do nothing; the two GDP kernels of the
commit run in the interpreter (formhp_wide_round_case_1223)."""
from __future__ import annotations

import ast
import contextlib
import inspect
import textwrap
import types

import formhp_wide_round_case_1223 as C
import torch

from flliper.srt.model_executor.runner_backend.base_cuda_graph_backend import BaseCudaGraphBackend

W = 4                                                                            # rows of a round of the drafter's width (three drafts)


def leaves(x):
    if isinstance(x, torch.Tensor):
        yield x
    elif isinstance(x, dict):
        for k in sorted(x):
            yield from leaves(x[k])
    elif isinstance(x, (list, tuple)):
        for y in x:
            yield from leaves(y)
    elif hasattr(x, "__dict__"):
        yield from leaves(vars(x))


class Recorder(BaseCudaGraphBackend):
    """A recording without a card. ``live`` = a launch is running: what the window's program takes for "the kernels of a recorded round"."""

    def __init__(self, runner):
        self.runner, self.made, self.live, self.launched = runner, {}, False, []

    @contextlib.contextmanager
    def capture_session(self, stream):
        yield

    def capture_one(self, shape_key, forward_fn, dummies=None, post_warmup_hook=None):
        forward_fn()
        if post_warmup_hook is not None:
            post_warmup_hook()
        self.made[shape_key] = (forward_fn, forward_fn())

    def can_run(self, forward_batch, shape_key):
        return shape_key in self.made

    @contextlib.contextmanager
    def replay_session(self):
        yield

    def replay(self, shape_key, static_forward_batch, **kwargs):
        fn, out = self.made[shape_key]
        self.launched.append(shape_key)
        self.live = True
        try:
            new = fn()
        finally:
            self.live = False
        for a, b in zip(leaves(out), leaves(new)):
            assert a.shape == b.shape
            if a.data_ptr() != b.data_ptr():
                a.copy_(b)
        return out

    def cleanup(self):
        self.made.clear()


def constants(cls, *start):
    """What the class's own constructor (and those it calls ``super().__init__`` for) writes into the object without looking at anything: ``self.x = None`` and the like, at the constructor's own level.
    ``start``: methods of its start that do the same."""
    out = {}
    for c, name in [(c, "__init__") for c in reversed(cls.__mro__)] + [(cls, n) for n in start]:
        fn = c.__dict__.get(name)
        fn = getattr(fn, "__wrapped__", fn)
        if fn is None or not inspect.isfunction(fn):
            continue
        for st in ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0].body:
            for t in st.targets if isinstance(st, ast.Assign) else [st.target] if isinstance(st, ast.AnnAssign) and st.value is not None else []:
                if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                    try:
                        out[t.attr] = ast.literal_eval(st.value)
                    except ValueError:
                        out.pop(t.attr, None)
    return out


def bare(cls, *start, **have):
    """An object of the class with these attributes and its constructor's constants: everything else it reads raises, as on the rig."""
    o = cls.__new__(cls)
    if isinstance(o, torch.nn.Module):
        torch.nn.Module.__init__(o)
    else:
        o.__dict__.update(constants(cls, *start))
    for k, v in have.items():
        o.__dict__[k] = v
    return o


def server_args(**more):
    """The operation's settings as its log prints them (boot 2b6a79557a, 24.12.), as far as this path reads them."""
    from flliper.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig, PhaseConfig
    from flliper.srt.server_args import ServerArgs, set_global_server_args_for_scheduler

    a = ServerArgs(model_path="dummy", page_size=1)
    a._mamba_cache_chunk_size = 64
    values = dict(device="cpu", mamba_radix_cache_strategy="extra_buffer", speculative_algorithm="EAGLE", speculative_num_steps=3, speculative_eagle_topk=1, speculative_num_draft_tokens=W, max_running_requests=8,
                  chunked_prefill_size=8192, tp_size=1, dp_size=1, pp_size=1, disable_overlap_schedule=False, disable_cuda_graph=False)
    for k, v in {**values, **more}.items():
        setattr(a, k, v)
    a.cuda_graph_config = CudaGraphConfig(decode=PhaseConfig(backend=Backend.FULL, bs=[1, 2, 8], max_bs=8), prefill=PhaseConfig(backend=Backend.DISABLED))
    set_global_server_args_for_scheduler(a)
    return a


def one_process():
    """The parallel state of a rank that has its trunk alone (the Form B host): the server's own set-up, one process."""
    import socket

    from flliper.srt.distributed import init_distributed_environment, initialize_model_parallel
    from flliper.srt.distributed import parallel_state as ps

    if ps._TP is not None:
        return
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    init_distributed_environment(backend="gloo", world_size=1, rank=0, local_rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}")
    initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)


def rank(e, monkeypatch, *, hooks=None, args=None):
    """The target's runner over the model and the pools of ``e`` (test_ml5_whole_round_1224.build), its rounds of 4 and 8 rows and the wide one recorded. ``hooks``: the Form B host's (FormhpGraphRuntime)."""
    from flliper.srt import formhp_pin_fallback as PF
    from flliper.srt import formhp_worker_forward as wf
    from flliper.srt.layers.logits_processor import LogitsProcessor
    from flliper.srt.layers.sampler import create_sampler
    from flliper.srt.model_executor import forward_batch_info as FB
    from flliper.srt.model_executor import model_runner as MR
    from flliper.srt.model_executor.model_runner import ModelRunner
    from flliper.srt.model_executor.runner import decode_cuda_graph_runner as DG
    from flliper.srt.model_executor.graph_shared_output import GraphSharedOutput
    from flliper.srt.model_executor.runner.eager_runner import EagerRunner
    from flliper.srt.models import mistral_large_5 as M
    from flliper.srt.speculative import formhp_wide_round as WR
    from flliper.srt.speculative.spec_info import SpeculativeAlgorithm
    from flliper.kernels.ops.speculative import cache_locs as CL
    from flliper.test.triton_interpret import interpreted_kernels

    args = args or server_args()
    one_process()
    cfg, text = e.cfg, e.m
    model = bare(M.MistralLarge5ForCausalLM, config=cfg, pool_state=True, formb_role="host", _states={}, _rows={})
    model.model = text
    text.forward = text.pool_body
    model.lm_head = M._HeadWeight(text.lm_head)
    model.logits_processor = LogitsProcessor(cfg)
    mc = types.SimpleNamespace(hidden_size=int(cfg.hidden_size), vocab_size=int(cfg.vocab_size), dtype=torch.bfloat16, hf_config=cfg, hf_text_config=cfg, is_generation=True, is_encoder_decoder=False, is_multimodal=False,
                               is_hybrid_swa=False, context_len=e.r2t.req_to_token.shape[1])
    group = types.SimpleNamespace(is_last_rank=True, is_first_rank=True, rank=0, size=1, barrier=lambda: None, cpu_group=None)
    r = bare(ModelRunner, "initialize", "alloc_memory_pool", "init_attention_backends", "init_cuda_graphs", model=model, model_config=mc, server_args=args, device="cpu", gpu_id=0, tp_rank=0, tp_size=1, dp_size=1, dp_rank=None, pp_rank=0, pp_size=1, is_draft_worker=False,
             is_draft_model_runner=False, is_draft_pool_worker=False, is_generation=True, spec_algorithm=SpeculativeAlgorithm.EAGLE, req_to_token_pool=e.r2t, token_to_kv_pool=e.pool,
             attn_backend=e.runner.attn_backend, _linear_attn_registry_cache=MR._UNSET, page_size=1, forward_pass_id=0, tp_group=group, pp_group=group, max_running_requests=8, max_total_num_tokens=int(e.pool.size),
             _rope_lazy_batch_margin=3 * W * 2 + 64, capture_tail_hooks=[], capture_end_hooks=[], graph_out_cache_loc_pad=None, canary_manager=None, dcp_rank=0, dcp_size=1, dtype=torch.bfloat16,
             enable_elastic_ep=False, eplb_manager=None, is_weightless_head=False, is_weightless_worker=False, kv_cache_dtype=torch.bfloat16, model_is_mrope=False, sampler=create_sampler(),
             use_ngram_embedding=False, _formhp_construct_done=True, support_pp=False)             # (the three cards are the test's: ``hooks``)
    assert r.mambaish_config is not None, "the runner does not take this model for one with recurrent states"
    monkeypatch.setattr(wf, "formhp_graph_hooks", lambda runner: hooks if runner is r else None)
    monkeypatch.setattr(DG, "formhp_graph_hooks", lambda runner: hooks if runner is r else None)
    monkeypatch.setattr(PF, "alloc_pinned_or_pageable", lambda ctor, args, kwargs, where: ctor(*args, **kwargs))      # (no card, no pinned memory)
    monkeypatch.setattr(DG, "resolve_decode_backend", Recorder)
    monkeypatch.setattr(DG, "graph_capture", lambda *a, **k: contextlib.nullcontext(types.SimpleNamespace(stream=None)))
    monkeypatch.setattr(DG, "get_available_gpu_memory", lambda *a, **k: 1.0)
    monkeypatch.setattr(FB.ForwardMode, "is_cpu_graph", FB.ForwardMode.is_cuda_graph)          # (the rig's device is a card: a verify is launched recorded there)
    cells_of = CL.assign_extend_cache_locs_func

    def cells_of_a_round(**kw):
        with interpreted_kernels():
            out = cells_of(**kw)
        assert out is not None, "a round without cells of its own: its K/V go to cell 0"
        return out

    monkeypatch.setattr(CL, "_is_cuda", True)                                   # (without a card it returns nothing at all, and says so nowhere: found by formhp_short_read_check, 24.12.)
    monkeypatch.setattr(CL, "assign_extend_cache_locs_func", cells_of_a_round)
    r.graph_shared_output = GraphSharedOutput.create_for_model_runner(r)
    r.eager_runner = EagerRunner(r)
    r.prefill_cuda_graph_runner = None
    warm = WR.Wide.warm_commit

    def warm_commit(self):
        with interpreted_kernels(), C.on_a_card():
            warm(self)

    monkeypatch.setattr(WR.Wide, "warm_commit", warm_commit)
    r.decode_cuda_graph_runner = DG.DecodeCudaGraphRunner(r)
    assert WR.of(r) is not None, "the wide round is not recorded"
    return r


def worker(r, e, allocator):
    """The speculative worker on top: what formhp_short_read is handed. (The drafter's own model is not here: the rounds of a read ask it for the shape of a chain only.)"""
    from flliper.srt.managers.tp_worker import TpModelWorker
    from flliper.srt.speculative.eagle_utils import set_spec_kernel_backend
    from flliper.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2, EagleDraftWorker

    set_spec_kernel_backend("triton")                                            # (the Triton bodies, in the interpreter)
    group = types.SimpleNamespace(is_last_rank=True, is_first_rank=True, rank=0, size=1)
    target = bare(TpModelWorker, _model_runner=r, pp_group=group, tp_rank=0, device="cpu", hicache_layer_transfer_counter=None, dllm_algorithm=None,
                  server_args=r.server_args, pp_rank=0, tp_size=1, enable_overlap=True, enable_spec=True)
    draft = bare(EagleDraftWorker, topk=1, speculative_num_steps=W - 1, speculative_num_draft_tokens=W, device="cpu", target_worker=target, _topk1_parents_prealloc=None, tree_mask_mode=0)
    return bare(EAGLEWorkerV2, _target_worker=target, _draft_worker=draft, topk=1, speculative_num_steps=W - 1, speculative_num_draft_tokens=W, device="cpu", plan_stream=None,
                plan_stream_ctx=contextlib.nullcontext(), req_to_token_pool=e.r2t, token_to_kv_pool_allocator=allocator)
