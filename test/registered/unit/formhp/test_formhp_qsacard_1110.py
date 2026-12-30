# SPDX-License-Identifier: Apache-2.0
"""formhp-qsacard-1110: the card ms of the QSA indexer in a prefill round (CUDA-event pair, resolved by query() at the take, never waited) -- breaks field
``qsa_card:ms/n`` of FORMHP-PREFILLCLOCK and FEATURE-EFFECT ``qsa-indexer-card`` per prefix band. CPU only (fake events)."""

from __future__ import annotations

import ast
import inspect
import os
import textwrap

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import feature_effect as fe  # noqa: E402
from flliper.srt import formhp_pfgraph as pg  # noqa: E402
from flliper.srt import formhp_qsacard as qc  # noqa: E402

SRT = os.path.dirname(os.path.abspath(qc.__file__))


class Ev:
    """A fake CUDA event: ``query()`` says done or not; ``elapsed_time`` of an unfinished pair would be a WAIT on the real card -- it raises here."""

    def __init__(self, done=True, t=0.0):
        self.done, self.t = done, t

    def record(self):
        pass

    def query(self):
        return self.done

    def elapsed_time(self, other):
        assert other.done, "elapsed_time on an unfinished event = a wait"
        return other.t - self.t


@pytest.fixture
def effect():
    fe.reset_for_tests()
    qc.reset_for_tests()
    yield
    fe.reset_for_tests()
    qc.reset_for_tests()


def _merge():
    with fe._LOCK:
        fe._merge_locked()


def _pair(ms, done=True):
    return (Ev(t=0.0), Ev(done=done, t=ms))


# ---------------------------------------------------------------------------------------------------------------------------------
# 1. the field appears
# ---------------------------------------------------------------------------------------------------------------------------------
def test_take_gives_the_card_field_and_zeroes(effect):
    assert qc.take(3000, 70000) == ("", "")                                   # nothing recorded: no text
    qc._Q.extend([_pair(10.0), _pair(12.5), _pair(7.5)])
    kind, ev = qc.take(3000, 73000)
    assert kind == "qsa_card:30.0/3" and ev == "qsa_card_ev=3/3", (kind, ev)
    assert qc.take(3000, 73000) == ("", "")                                   # zeroed by the take


def test_the_field_lands_inside_the_breaks_list_or_opens_one():
    with_breaks = qc.splice("breaks=attn:16.3/12,qsa:12.4/12 attn_stage=0.9/43.0/2 attn_prefix=70000", "qsa_card:30.0/3", "qsa_card_ev=3/3")
    assert with_breaks == "breaks=attn:16.3/12,qsa:12.4/12,qsa_card:30.0/3 attn_stage=0.9/43.0/2 attn_prefix=70000 qsa_card_ev=3/3", with_breaks
    eager = qc.splice("attn_stage=0.9/43.0/2", "qsa_card:30.0/3", "qsa_card_ev=3/3")      # an eager round: no host breaks, the field opens the list
    assert eager == "breaks=qsa_card:30.0/3 attn_stage=0.9/43.0/2 qsa_card_ev=3/3", eager
    assert qc.splice("", "qsa_card:1.0/1", "qsa_card_ev=1/1") == "breaks=qsa_card:1.0/1 qsa_card_ev=1/1"
    assert qc.splice("breaks=attn:1.0/1", "", "") == "breaks=attn:1.0/1"                  # nothing recorded: the text is untouched


def test_an_unfinished_pair_is_skipped_never_waited_for_and_marks_the_round_partial(effect):
    qc._Q.extend([_pair(10.0), _pair(99.0, done=False)])
    kind, ev = qc.take(4000, 54000)
    assert kind == "qsa_card:10.0/1" and ev == "qsa_card_ev=1/2", (kind, ev)           # the unfinished pair's elapsed_time was never asked (Ev asserts)
    _merge()
    f = fe._FEATURES[qc.NAME]
    assert f.counters.get("partial") == 1 and not any(f.samples.values())              # a partial round is counted, not booked
    qc._Q.append(_pair(99.0, done=False))
    assert qc.take(4000, 54000) == ("qsa_card:-/0", "qsa_card_ev=0/1")


def test_the_hook_sits_after_take_attn_stage_and_before_the_clock_line_ends():
    from flliper.srt import formhp_worker_forward as fw

    src = inspect.getsource(fw)
    assert src.index("_kvs.take_attn_stage()") < src.index("_qsac.take(") < src.index("pclk.end_window(times")
    assert src.index("_kvs0.take_attn_stage(emit=False)") < src.index("_qsac0.discard()") < src.index("pclk.end_window(times")


# ---------------------------------------------------------------------------------------------------------------------------------
# FEATURE-EFFECT qsa-indexer-card
# ---------------------------------------------------------------------------------------------------------------------------------
def test_band_edges():
    assert [qc.band_of(p) for p in (0, 31999, 32000, 95999, 96000, 159999, 160000, 400000)] == \
        ["lt32k", "lt32k", "32_96k", "32_96k", "96_160k", "96_160k", "gt160k", "gt160k"]


def test_feature_effect_p50_p90_per_band_and_slope(effect):
    # tokens 4000: ms1k = ms / 4.0. prefix = n_max - tokens
    for ms, prefix in ((8.0, 10000), (10.0, 20000), (12.0, 15000)):                     # <32k: ms1k 2.0 / 2.5 / 3.0
        qc._Q.extend([_pair(ms)])
        qc.take(4000, 4000 + prefix)
    for ms, prefix in ((20.0, 150000), (24.0, 130000)):                                  # 96-160k: ms1k 5.0 / 6.0
        qc._Q.extend([_pair(ms)])
        qc.take(4000, 4000 + prefix)
    _merge()
    f = fe._FEATURES[qc.NAME]
    assert len(f.samples["ms1k:lt32k"]) == 3 and len(f.samples["ms1k:96_160k"]) == 2 and "ms1k:32_96k" not in f.samples
    line = fe.line_for(f, 60.0)
    assert line is not None and "name=qsa-indexer-card" in line and "verdict=OK" in line, line
    assert "lt32k[n=3,ms1k_p50=2.50,ms1k_p90=2.90,ms_p50=10.0,ms_p90=11.6,prefix_p50=15000]" in line, line
    assert "32_96k[n=0]" in line and "gt160k[n=0]" in line, line
    assert "96_160k[n=2,ms1k_p50=5.50,ms1k_p90=5.90," in line, line
    # slope: (5.5 - 2.5) ms per 1k tokens over (140000 - 15000) of prefix = 2.4 per 100k
    assert "slope_ms1k_per_100k=2.40" in line, line


def test_small_rounds_noprefix_and_off_switch(effect, monkeypatch):
    qc._Q.append(_pair(5.0))
    qc.take(1000, 50000)                                                                 # < 2048 tokens: counted as small, not booked
    qc._Q.append(_pair(5.0))
    qc.take(4000, 0)                                                                      # staged depth unknown: counted, not booked
    _merge()
    f = fe._FEATURES[qc.NAME]
    assert f.counters.get("small") == 1 and f.counters.get("noprefix") == 1 and not any(f.samples.values())
    fe.reset_for_tests()
    monkeypatch.setenv(qc.ENV, "0")
    qc._Q.append(_pair(5.0))
    assert qc.take(4000, 50000)[0].startswith("qsa_card:")                               # the field itself is the instrument's; the off switch stops RECORDING
    assert qc.begin(torch.zeros(1)) is None
    assert qc.NAME not in fe._FEATURES


def test_default_is_on(monkeypatch):
    monkeypatch.delenv(qc.ENV, raising=False)
    assert qc.enabled() is True


# ---------------------------------------------------------------------------------------------------------------------------------
# 3. capture and non-prefill forwards stay untouched
# ---------------------------------------------------------------------------------------------------------------------------------
class _H:
    is_cuda = True


class _Mode:
    def __init__(self, extend):
        self._e = extend

    def is_extend(self):
        return self._e


class _FB:
    def __init__(self, extend=True):
        self.forward_mode = _Mode(extend)


def _fake_cuda(monkeypatch, capturing):
    made = []

    class FE(Ev):
        def __init__(self, enable_timing=False):
            super().__init__()
            made.append(self)

    monkeypatch.setattr(torch.cuda, "Event", FE)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
    return made


def test_begin_records_nothing_while_a_graph_is_captured(effect, monkeypatch):
    made = _fake_cuda(monkeypatch, capturing=True)
    assert qc.begin(_H(), _FB()) is None and not made and not qc._Q
    qc.end(None)
    assert not qc._Q


def test_begin_skips_decode_cpu_and_a_full_buffer_and_records_a_prefill_pair(effect, monkeypatch):
    made = _fake_cuda(monkeypatch, capturing=False)
    assert qc.begin(_H(), _FB(extend=False)) is None and not made                       # the decode path of the same eager branch
    assert qc.begin(torch.zeros(1), _FB()) is None and not made                          # a CPU tensor
    e0 = qc.begin(_H(), _FB())
    assert e0 is not None and len(made) == 1
    qc.end(e0)
    assert len(qc._Q) == 1 and len(made) == 2 and qc._Q[0][0] is e0
    qc._Q.extend([_pair(1.0)] * (qc.CAP - 1))
    assert qc.begin(_H(), _FB()) is None                                                  # bounded between takes


def test_the_capture_wrapper_and_the_side_stream_island_are_untouched():
    # eager_on_graph keys / wraps the break by its __name__ and the body stays the same function with its arguments
    assert hasattr(pg._pf_qsa_topk, "__wrapped__") and pg._pf_qsa_topk.__name__ == "_pf_qsa_topk"
    assert list(inspect.signature(pg._pf_qsa_topk.__wrapped__).parameters) == ["attn_layer", "h", "positions", "out"]
    body = inspect.getsource(pg._pf_qsa_topk.__wrapped__)
    assert "attn_layer._compute_qsa_topk_indices(h[:T], pos, fb)" in body
    assert body.index("narrow_pcg_token_views(fb, T)") < body.index("_qsacard.begin(") < body.index("_compute_qsa_topk_indices(") < body.index("_qsacard.end(") \
        < body.index("restore_pcg_token_views(fb, orig)")
    assert "_qsacard" not in inspect.getsource(pg.qsa_topk_break)                         # the graph-segment side (buffer allocation) is not touched
    src = open(os.path.join(SRT, "models", "qwen4_exp.py")).read()
    island = src[src.index("if overlap_indexer:\n            with torch.cuda.stream(branch):"):src.index("elif self.is_qsa and _pf:")]
    assert "_qsacard" not in island                                                       # the capture-mode overlap branch has no mark
    pf = src[src.index("elif self.is_qsa and _pf:"):src.index("elif self.is_qsa:\n            # formhp-qsacard-1110")]
    assert "_qsacard" not in pf                                                           # the pf break's own seam: the pair is inside _pf_qsa_topk
    assert "_qsacard.begin(hidden_states, forward_batch)" in src and "_qsacard.end(_qc0)" in src


# ---------------------------------------------------------------------------------------------------------------------------------
# 2. no synchronize / .item() in the place (AST), and the mutant "sync built in" is red
# ---------------------------------------------------------------------------------------------------------------------------------
_FORBIDDEN = {"synchronize", "item", "cpu", "tolist", "wait", "wait_event", "wait_stream", "numpy", "block_until_ready"}


def _violations(src: str, funcs=None) -> list:
    """Names of the forbidden attribute calls (a wait / a host read of a device value) in ``src`` (only the given function defs when ``funcs``), plus an
    ``elapsed_time`` that is not guarded by a ``.query()`` test (reading an event that may be unfinished = a wait on the card)."""
    tree = ast.parse(textwrap.dedent(src))
    roots = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and (funcs is None or n.name in funcs)] if funcs is not None else [tree]
    out = []
    for root in roots:
        parents = {}
        for p in ast.walk(root):
            for c in ast.iter_child_nodes(p):
                parents[c] = p
        for n in ast.walk(root):
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                if n.func.attr in _FORBIDDEN:
                    out.append(n.func.attr)
                if n.func.attr == "elapsed_time":
                    p, guarded = parents.get(n), False
                    while p is not None and p is not root:
                        if isinstance(p, ast.If) and any(isinstance(x, ast.Attribute) and x.attr == "query" for x in ast.walk(p.test)):
                            guarded = True
                        p = parents.get(p)
                    if not guarded:
                        out.append("elapsed_time-unguarded")
    return out


def _sites():
    mod = open(qc.__file__).read()
    pf = inspect.getsource(pg._pf_qsa_topk.__wrapped__)
    q4 = open(os.path.join(SRT, "models", "qwen4_exp.py")).read()
    a = q4.index("            _qc0 = _qsacard.begin(hidden_states, forward_batch)")
    b = q4.index('            dense_mark("~indexer")\n', a)
    # the branch this change added (the capture-mode overlap island above it has its own, older wait_stream and is not ours)
    return mod, pf, textwrap.dedent(q4[a:b])


def test_no_synchronize_item_or_unguarded_event_read_in_the_place():
    mod, pf, sa = _sites()
    assert _violations(mod) == []                                                         # the whole module: begin / end / take / splice / feature
    assert _violations(pf) == []                                                          # the pf break body
    assert _violations(sa) == []                                                          # the eager branch of the layer (our lines)
    assert "_qsacard.begin" in sa and "_qsacard.end" in pf


def _mutate(src: str, anchor: str, add=None, replace=None) -> str:
    """Insert ``add`` after (or ``replace`` for) the first line whose stripped text is ``anchor``, with that line's indentation."""
    out, done = [], False
    for ln in src.split("\n"):
        if not done and ln.strip() == anchor:
            ind = ln[: len(ln) - len(ln.lstrip())]
            done = True
            if replace is not None:
                out.append(ind + replace)
            else:
                out += [ln, ind + add]
            continue
        out.append(ln)
    assert done, anchor
    return "\n".join(out)


@pytest.mark.parametrize("where,anchor,add,replace,expect", [
    ("mod", "e0.record()", "torch.cuda.synchronize()", None, "synchronize"),                       # sync built in (begin)
    ("mod", "e1.record()", "e1.synchronize()", None, "synchronize"),                               # sync built in (end)
    ("mod", "_Q.append((e0, e1))", "e1.elapsed_time(e0).item()", None, "item"),                    # a host read of a device value
    ("mod", "if e1.query():", None, "if True:", "elapsed_time-unguarded"),                         # the query() guard dropped
    ("pf", "_qsacard.end(_qc0)", "torch.cuda.synchronize()", None, "synchronize"),
    ("sa", "_qsacard.end(_qc0)", "topk_indices.sum().item()", None, "item"),
])
def test_mutant_sync_built_in_is_red(where, anchor, add, replace, expect):
    mod, pf, sa = _sites()
    src = {"mod": mod, "pf": pf, "sa": sa}[where]
    assert _violations(src, funcs=None) == []   # the clean site is green ...
    mutant = _mutate(src, anchor, add=add, replace=replace)
    got = _violations(mutant, funcs=None)
    assert expect in got, (where, expect, got)                                            # ... the mutant is red
