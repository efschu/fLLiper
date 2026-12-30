# SPDX-License-Identifier: Apache-2.0
"""P0C H1: the streamed prefix extend joins the load-back of ITS layer itself.

``QwenSparseAttnBackend._forward_streamed_prefix_extend`` stages the prefix through ``LayerStream.gather_rows`` (a kernel on the current stream reading the
pinned HOST copy) and never calls ``get_key_buffer`` for those rows, hence never ``_wait_for_layer``. A load-back (HiCache H2D on the load stream) that is still
writing the rows of this layer was fenced only by the indexer of the same layer, which waited before on the same stream -- an implicit coupling: a future indexer
branch that does not touch ``get_qsa_compressed_k_buffer`` (top-k reuse in the prefill, a cache of the compressed keys) would leave the gather unordered and the
tokens wrong without a crash. The line at the top of the function makes the join explicit.

The pool double joins nowhere in its accessors (as a pool whose accessor does not wait): the explicit call is the ONLY join in the test, so the test is red without
the line (mutant below). Driven through the REAL method over a real streamed pool, CPU only.
"""

from __future__ import annotations

import importlib.util
import os
import types
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_kvstream as ks  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _sibling(name):
    spec = importlib.util.spec_from_file_location(f"_p0c_{name}", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SP = _sibling("test_formhp_stagepersist_1103")


@pytest.fixture(autouse=True)
def _clean():
    ks.reset_holders_for_tests()
    ks._TLS_SCOPE.depth = 1
    ks._STAGE["priced_cap"] = ks._STAGE["priced_credit"] = ks._STAGE["last_cap"] = ks._STAGE["last_credit"] = 0
    fe.reset_for_tests()
    yield
    ks._TLS_SCOPE.depth = 0
    ks.reset_holders_for_tests()
    ks._STAGE["reqs"] = ()
    ks.set_pass(None)
    ks._STAGE["topk_cells"] = 0
    ks._STAGE["priced_cpr"] = 0
    ks._STAGE["priced"] = 0
    fe.reset_for_tests()


@pytest.fixture(autouse=True)
def _cpu_kernel(monkeypatch):
    """The attention kernel is not what is pinned (the ORDER of the join and the gather is): a CPU stand-in with the kernel's output shape, so the test needs
    neither a GPU nor the Triton interpreter (whose env switch must be set before ``triton`` is first imported -- order-dependent in a combined run)."""
    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be

    def kernel(q, k, v, topk, cu_q, cu_k, kv_lens, scaling, max_q=None):
        return q.new_zeros((q.shape[0], q.shape[1], v.shape[-1]))

    monkeypatch.setattr(be, "sparse_gqa_fwd_interface_triton_ck", kernel)


@pytest.fixture()
def pool():
    ks._reset_for_tests()
    ks.configure(8, 2051)
    p = ks.pool_class()(size=60, page_size=4, dtype=torch.float16, head_num=2, head_dim=256, layer_num=2, device="cpu", enable_memory_saver=False)
    yield p
    ks.note_geometry(0)
    ks.take_staged_peak()
    ks._STAGE["reqs"] = ()
    ks.set_pass(None)
    ks._reset_for_tests()


def _instrument(prompt, monkeypatch, log, joins=True):
    """The backend double's pool: ``_wait_for_layer`` logs; its accessors join nowhere; every ``gather_rows`` logs."""
    hybrid = prompt.fake.token_to_kv_pool
    if joins:
        hybrid._wait_for_layer = lambda layer_id: log.append(("wait", int(layer_id)))
    orig_key = hybrid.get_key_buffer
    hybrid.get_key_buffer = lambda layer_id: (log.append(("key", int(layer_id))), orig_key(layer_id))[1]  # an accessor that does NOT wait
    orig_gather = ks.LayerStream.gather_rows

    def gather(self, *a, **k):
        log.append(("gather",))
        return orig_gather(self, *a, **k)

    monkeypatch.setattr(ks.LayerStream, "gather_rows", gather)


def _run(pool, monkeypatch, joins=True):
    prompt = SP._Prompt(pool)
    log = []
    _instrument(prompt, monkeypatch, log, joins=joins)
    p, m = next(iter(prompt.chunks()))
    prompt.price(p, m)
    prompt.run_chunk(p, m, layers=(0, 1))
    return log


def test_the_layer_is_joined_before_its_first_gather(pool, monkeypatch):
    log = _run(pool, monkeypatch)
    assert log[0] == ("wait", 0), "the join is the first act of the function: before the pool accessor and any staging"
    assert [e for e in log if e[0] == "wait"] == [("wait", 0), ("wait", 1)], "one join per call, naming the layer of the call"
    i0, i1 = log.index(("wait", 0)), log.index(("wait", 1))
    assert ("gather",) in log[i0:i1] and ("gather",) in log[i1:], "each layer's gathers sit behind that layer's join"
    assert ("gather",) not in log[:i0]


def _mutant_without_the_line(monkeypatch):
    """The method with the join removed from its source (the explicit call is the only join of the double)."""
    import inspect
    import textwrap

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be

    src = textwrap.dedent(inspect.getsource(be.QwenSparseAttnBackend._forward_streamed_prefix_extend))
    assert "wait(layer.layer_id)" in src
    mutated = src.replace("    wait = getattr(pool, \"_wait_for_layer\", None)\n    if callable(wait):\n        wait(layer.layer_id)\n", "")
    assert mutated != src, "the mutation did not apply"
    ns = dict(vars(be))
    exec(compile(mutated, "<mutant H1>", "exec"), ns)
    monkeypatch.setattr(be.QwenSparseAttnBackend, "_forward_streamed_prefix_extend", ns["_forward_streamed_prefix_extend"])


def test_mutant_without_the_line_the_gather_runs_unjoined(pool, monkeypatch):
    """MUTANT (danger direction: the gather reads rows a load-back is still writing): the call at the top of the function removed from the source. The pool
    double's accessors do not wait, so nothing joins -- the test of the join must be red."""
    _mutant_without_the_line(monkeypatch)
    with pytest.raises((AssertionError, ValueError)):
        test_the_layer_is_joined_before_its_first_gather(pool, monkeypatch)
    log = _run(pool, monkeypatch)
    assert not [e for e in log if e[0] == "wait"] and ("gather",) in log


def test_a_pool_without_the_hook_is_not_an_error(pool, monkeypatch):
    """The call is ``getattr``-safe: a pool double without ``_wait_for_layer`` (the older tests' doubles) runs as before."""
    log = _run(pool, monkeypatch, joins=False)
    assert ("gather",) in log


def test_the_real_pools_have_the_hook():
    """The getattr must find something on the pools the Form B host really has (else the line would be a silent no-op)."""
    from flliper.srt.mem_cache import memory_pool as mp

    assert callable(getattr(mp.HybridLinearKVPool, "_wait_for_layer", None))
    wrappers = [c for n, c in vars(mp).items() if isinstance(c, type) and "_wait_for_layer" in vars(c) and n != "HybridLinearKVPool"]
    assert wrappers, "no pool wrapper with the hook besides the hybrid pool"


def test_the_line_is_the_first_statement_of_the_function():
    import inspect

    from flliper.srt.layers.attention import qwen_sparse_attn_backend as be

    src = inspect.getsource(be.QwenSparseAttnBackend._forward_streamed_prefix_extend)
    body = src.split('"""', 2)[2]
    assert body.index('wait(layer.layer_id)') < body.index("_kvstream.pool_streams(pool)") < body.index("ls.gather_rows(")
