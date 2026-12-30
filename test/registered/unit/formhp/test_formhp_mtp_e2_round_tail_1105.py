"""D4-E2 formhp-mtp-cxxtail-1105: the MTP/EAGLE round's post-verify stretch -- accept, publish, draft extend -- is ONE method with a fixed
signature, ``EAGLEWorkerV2._mtp_round_tail(batch, f, on_publish, _h58_t)``, bit-identical to the stretch of ``_forward_decode_round`` before
(1330641d4); the MTP probes of formhp_mtp_cxx_tail (ring cells, accept_length / verified_id, draft-extend hidden, slot facts cloned before
the stretch). CPU only.

Danger directions pinned: (a) a statement of the old round changed, dropped, reordered or added (AST digests of the round's head, of the
stretch and of the round's rest) -> red; (b) the round calls the halves in another order / without the publish between accept and draft
extend -> red; (c) a probe indexes a ring cell outside the ring, reads the slots AFTER the stretch, or compares floats by value -> red.
"""

import ast
import hashlib
import inspect
import textwrap
from types import SimpleNamespace

import pytest
import torch

#: sha256 over ast.dump of the statements of EAGLEWorkerV2._forward_decode_round at 1330641d4 (docstring-free), one dump per line:
#: the 19 statements before ``batch_output = self.verify(batch)``, the 9 after it through ``_dstep.mark("x_kv")``, the 4 after that
BASE_HEAD = (19, "9929ff80b2b5d624195ca8f46552fa860357dd9f47f441aeaa4f11a360147ca1")
BASE_STRETCH = (9, "0be900a180aec6c104b887cd29e887aed9f10fc1bdae63e8af523b5769a16fe9")
BASE_REST = (4, "db888613b3cd094ccb0e2998bd332ec1feec8370b47bb03244eb761eb0ac81a0")


def _fn(cls, name):
    return ast.parse(textwrap.dedent(inspect.getsource(getattr(cls, name)))).body[0]


def _body(f):
    b = f.body
    if b and isinstance(b[0], ast.Expr) and isinstance(getattr(b[0], "value", None), ast.Constant):
        b = b[1:]
    return b


def _digest(stmts):
    return len(stmts), hashlib.sha256("\n".join(ast.dump(s) for s in stmts).encode()).hexdigest()


def _src(s):
    return ast.unparse(s).strip()


@pytest.fixture(scope="module")
def ew():
    try:
        from flliper.srt.speculative import eagle_worker_v2 as m
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"worker import: {exc}")
    return m


#: qwen-mtp-1224 (FORMHP-MTP-RULE): the rule's own statements stand in front of the round, inside the draft's ``with`` and behind the tail; they are taken out here, the rest is held as it was
_RULE_AROUND = "self.draft_worker.draft(batch)"


def _without_rule(s):
    class Out(ast.NodeTransformer):
        def visit_If(self, n):
            return None if ast.unparse(n.test) == "_rule is not None" else self.generic_visit(n)

    return Out().visit(s) if _RULE_AROUND in _src(s) else s


def _round_parts(ew):
    """(head, tail call region, rest) of the new round: head = up to ``batch.spec_info = verify_input``; rest = after the tail's
    result is in ``batch_output`` (E3's stage block, if any, sits between and is skipped)."""
    b = [_without_rule(s) for s in _body(_fn(ew.EAGLEWorkerV2, "_forward_decode_round")) if "_rule" not in _src(s) or _RULE_AROUND in _src(s)]
    i = [k for k, s in enumerate(b) if _src(s) == "batch.spec_info = verify_input"][0]
    j = [k for k, s in enumerate(b) if "if self.round_cost_probe is not None" in _src(s) and "end()" in _src(s)][0]
    return b[: i + 1], b[i + 1: j], b[j:]


def test_the_round_head_and_rest_are_unchanged(ew):
    head, _mid, rest = _round_parts(ew)
    assert _digest(head) == BASE_HEAD                            # up to and incl. batch.spec_info = verify_input (19 statements)
    assert _digest(rest) == BASE_REST


def test_the_tail_is_the_old_stretch_statement_for_statement(ew):
    t = _body(_fn(ew.EAGLEWorkerV2, "_mtp_round_tail"))
    imp = [s for s in t if isinstance(s, ast.ImportFrom)]
    assert [(s.module, [a.asname for a in s.names]) for s in imp] == [("flliper.srt", ["_dstep"])]
    t = [s for s in t if not isinstance(s, ast.ImportFrom)]
    assert _src(t[0]) == "verify_input = f.verify_input"
    assert _src(t[1]) == "batch_output = self._verify_accept(batch, f)"    # == self.verify(batch) = accept(forward) (E1), forward in the round
    assert _src(t[-1]) == "return batch_output"
    assert _digest(t[2:-1]) == BASE_STRETCH


def test_the_round_runs_forward_then_the_tail(ew):
    _head, mid, _rest = _round_parts(ew)
    srcs = [_src(s) for s in mid]
    assert "_vf = self._verify_forward(batch)" in srcs
    assert any("self._mtp_round_tail(batch, _vf, on_publish, _h58_t)" in s for s in srcs)
    assert srcs.index("_vf = self._verify_forward(batch)") == 0


def test_the_tail_signature_is_fixed(ew):
    params = list(inspect.signature(ew.EAGLEWorkerV2._mtp_round_tail).parameters)
    assert params == ["self", "batch", "f", "on_publish", "_h58_t"]


def test_the_python_round_calls_in_the_old_order(ew, monkeypatch):
    """Draft -> target forward -> accept -> publish(new_seq_lens) -> draft extend(verify_width = the width that ran) -> result."""
    import contextlib

    calls = []
    null = lambda *a, **k: contextlib.nullcontext()  # noqa: E731
    for n in ("speculative_moe_backend_context", "speculative_moe_a2a_backend_context", "spec_stage_span"):
        monkeypatch.setattr(ew, n, null)
    monkeypatch.setattr(ew, "_stage_sync", lambda *a, **k: None)
    w = object.__new__(ew.EAGLEWorkerV2)
    w.speculative_num_steps, w.speculative_num_draft_tokens, w.tp_rank = 3, 4, 0
    w.speculative_algorithm = SimpleNamespace(name="NEXTN", is_standalone=lambda: False)
    w._spec_solo_active, w._spec_solo_is_host, w.round_cost_probe = True, True, None
    w.activate_step_by_batch = lambda bs: None
    w.server_args = SimpleNamespace()
    vin = SimpleNamespace(is_verify_input=lambda: True, draft_token_num=3)
    res = SimpleNamespace(new_seq_lens=torch.tensor([7, 9]))

    def dext(b, r, verify_width=None):
        calls.append(("dext", r is res, verify_width))

    w._draft_worker = SimpleNamespace(draft_tp_context=null, draft_runner=SimpleNamespace(tp_group=None),
                                      draft=lambda b: calls.append("draft") or vin, _draft_extend_for_decode=dext)
    fwd = SimpleNamespace(verify_input=vin, h58_t=0.0)
    w._verify_forward = lambda b: calls.append("forward") or fwd
    w._verify_accept = lambda b, f: calls.append(("accept", f is fwd)) or res
    batch = SimpleNamespace(seq_lens=torch.zeros(2, dtype=torch.int64), spec_info=object())
    try:
        out = w._forward_decode_round(batch, on_publish=lambda nsl: calls.append(("publish", nsl is res.new_seq_lens)))
    except Exception as exc:  # noqa: BLE001 -- a host without the worker's runtime pieces
        pytest.skip(f"decode round stub: {type(exc).__name__}: {exc}")
    assert out is res
    assert calls == ["draft", "forward", ("accept", True), ("publish", True), ("dext", True, 3)]


# ---- the MTP probes (formhp_mtp_cxx_tail, E2 half) ----------------------------------------------------------------------------
def test_ring_cells_are_host_checked_and_wrap():
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    # seat 1 at 98 with 100 cells wraps to 98, 99, 0, 1; seat 5 is outside a 3-seat ring; a negative length is dropped
    cells = mt.ring_cells([1, 5, 2, 0], [98, 10, 4, -1], width=4, n_seats=3, cells=100)
    assert cells == [198, 199, 100, 101, 204, 205, 206, 207]
    assert mt.pool_rows([0, 5, 5, 99, 100, 3], n_rows=100) == [5, 99, 3]


def test_slot_facts_are_cloned_before_the_stretch():
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    b = SimpleNamespace(req_pool_indices=torch.tensor([4, 2]), seq_lens=torch.tensor([10, 20]), out_cache_loc=torch.arange(8) + 50)
    pre = mt.pre_slots(b, bs=2, width=4)
    b.seq_lens.add_(3)
    b.out_cache_loc.fill_(-9)                                    # the next round reuses the buffers
    seats, sl, ocl = mt.split_pre(pre, 2, 4)
    assert seats == [4, 2] and sl == [10, 20] and ocl == list(range(50, 58))
    b2 = SimpleNamespace(req_pool_indices=torch.tensor([1]), seq_lens=torch.tensor([3]))
    assert mt.split_pre(mt.pre_slots(b2, 1, 2), 1, 2)[2] == [-1, -1]


def test_ring_views_are_rows_not_gathers():
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    ring = SimpleNamespace(k=torch.zeros(10, 6, dtype=torch.uint8), v=torch.ones(10, 6, dtype=torch.uint8))
    vs = mt.ring_views(ring, [3, 9, 12])
    assert len(vs) == 4 and all(v.untyped_storage().data_ptr() in (ring.k.untyped_storage().data_ptr(),
                                                                      ring.v.untyped_storage().data_ptr()) for v in vs)


def test_output_probe_names_every_field_and_compares_float_bits():
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    nan = torch.tensor([float("nan"), 1.0], dtype=torch.bfloat16)
    ndi = SimpleNamespace(bonus_tokens=torch.tensor([7], dtype=torch.int32), topk_index=torch.tensor([[5]]),
                          topk_p=torch.ones(1, 1), hidden_states=nan.view(1, 2))
    out = (torch.tensor([1, 2, 3, 0], dtype=torch.int32), torch.tensor([3], dtype=torch.int32), torch.tensor([13]), ndi)
    p = mt.probe_outputs(out, 1)
    # d7 (ab7e325d0b, formhp_mtp_cxx_tail.probe_outputs): the probe holds the float fields as raw bits and their dtype beside them (the
    # tolerance compare reads the bits back as values)
    assert set(p) == {"out_tokens", "commit", "nsl", "bonus", "draft_topk_index", "draft_topk_p", "draft_hidden_states",
                      "draft_topk_p_dtype", "draft_hidden_states_dtype"}
    assert p["draft_topk_p_dtype"] == torch.float32 and p["draft_hidden_states_dtype"] == torch.bfloat16
    assert p["draft_hidden_states"].dtype == torch.int16 and torch.equal(p["draft_hidden_states"], mt.probe_outputs(out, 1)["draft_hidden_states"])
    ndi.hidden_states = None
    assert "draft_hidden_states_error" in mt.probe_outputs(out, 1)


def test_tail_out_carries_the_result():
    from flliper.srt.speculative import formhp_mtp_cxx_tail as mt

    res = SimpleNamespace(next_token_ids="P", accept_lens="A", new_seq_lens="N", next_draft_input="D")
    seen = {}

    def py_tail(batch, f, on_publish, h58_t):
        seen.update(batch=batch, f=f, onp=on_publish, t=h58_t)
        return res

    vi = SimpleNamespace(draft_token_num=4, draft_token=torch.zeros(8))
    c = mt.MtpRoundCtx.of("B", SimpleNamespace(verify_input=vi, bs=2, logits_output="LO"), "ONP", 1.5)
    assert (c.bs, c.verify_width, c.logits_output) == (2, 4, "LO")
    t = mt.call_tail(py_tail, c)
    assert tuple(t) == ("P", "A", "N", "D") and t.res is res and seen == {"batch": "B", "f": c.fwd, "onp": "ONP", "t": 1.5}
    mt.call_tail(py_tail, c, on_publish="REC")
    assert seen["onp"] == "REC"
