# SPDX-License-Identifier: Apache-2.0
"""v100-1224 (FORMHP-PFOVERLAP): a pass that is a few rows narrower than two sub-chunks lets the cards work on two parts at once like one of full width.

Six runs of the 422B with one prompt of 294 000 tokens (24.12.2026): 4 096 rows a pass ran as a wavefront of two parts at 2 656 ms (nacht36); 4 095 (nacht40), 4 080 (35), 4 051 (39) ran one part behind the
other at 3 540 to 3 923. An even split of a prompt is nearly always a little narrower than the widest pass. The second part had to have a whole sub-chunk; half a one is enough now (FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS=-1).

CPU only, on the host runtime's own rule, the live switch file, both models' own cut over the WP11 rig (real host runtime, real peers' protocol): where the line is; that the switch is turned in the running
server; that the answer of the two uneven parts is that of the same rows read one part behind the other; that a prompt whose pieces are a few rows short is named once."""
from __future__ import annotations

import json
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import formhp_wp11_kit as kit
import test_formhp_pfovl_1026 as W
import test_v100_wavefront_ml5_1221 as ML5W
from flliper.srt import formhp_pf2b_switches as SW
from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt import formhp_worker_forward as fw
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="stage-a-test-cpu")
ENV = "FLLIPER_FORMHP_PF_OVERLAP_MIN_RANGE_ROWS"
rig_factory, rigs, world, env = W.rig_factory, ML5W.rigs, ML5W.world, ML5W.env


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for k in (ENV, "FLLIPER_FORMHP_PF_OVERLAP", "FLLIPER_FORMHP_PF_OVERLAP_RANGES"):
        monkeypatch.delenv(k, raising=False)
    pfo.reset_range_policy(probe_every=0)
    pfo._SHORT["rids"].clear()
    yield
    pfo.reset_range_policy()


def host(sub=2048, depth=4):
    """The three questions of the host runtime with the 422B's geometry (FORMHP-XCHG-RING depth=4 sub_rows=2048)."""
    ns, H = types.SimpleNamespace, fw.FormhpHostRuntime
    s = ns(graph=None, cpu_tier=ns(max_rows=8), cold_stream=ns(stream_all_min=256), prefill_nosync=True, observe=None, peer_cold=None,
           exchange=ns(geometry=ns(prefill_sub_chunk_rows=sub, buffer_depth=depth)))
    s.range_cuts, s.a_rows, s.split_refusal = (lambda T: H.range_cuts(s, T)), (lambda T: H.a_rows(s, T)), (lambda T: H.split_refusal(s, T))
    return s


# ---- where the line is --------------------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("rows", [4095, 4096, 4097])
def test_one_row_more_or_less_decides_nothing(rows):
    h = host()
    assert h.split_refusal(rows) is None and h.range_cuts(rows) == [2048]


def test_every_width_the_six_runs_had(monkeypatch):
    h = host()
    for rows in (3083, 3117, 3252, 3482, 3577, 3608, 3669, 3674, 3997, 4037, 4051, 4052, 4080, 4081, 4094):
        assert h.split_refusal(rows) is None and h.range_cuts(rows) == [2048], rows
    assert h.range_cuts(3072) == [2048] and h.split_refusal(3071) == h.split_refusal(2774) == "small_range"       # below half a sub-chunk: one part behind the other, as before
    assert h.split_refusal(2048) == "one_sub_chunk"
    cuts = {n: h.range_cuts(n) for n in (4096, 6011, 8150, 8192, 14784, 16384)}                                    # the wider pieces of the 95B and the Qwen: cut as before
    monkeypatch.setenv(ENV, "2048")
    assert all(cuts.values()) and cuts == {n: h.range_cuts(n) for n in cuts}


def test_a_whole_sub_chunk_can_still_be_asked_for(monkeypatch):
    monkeypatch.setenv(ENV, "2048")
    h = host()
    assert h.split_refusal(4095) == "small_range" and h.split_refusal(4096) is None and h.split_refusal(4097) is None


def test_it_is_turned_while_the_server_runs(tmp_path, monkeypatch):
    f, h = tmp_path / "switches.json", host()
    monkeypatch.setenv(SW.FILE_ENV, str(f))
    SW.reset_for_tests()
    try:
        seen = []
        for n, content in enumerate(({ENV: "2048"}, {}, {ENV: 2048})):
            f.write_text(json.dumps(content))
            os.utime(f, (1000 + n, 1000 + n))
            SW.apply()
            seen.append(h.range_cuts(4095))
        assert seen == [[], [2048], []]
    finally:
        SW.reset_for_tests()
        os.environ.pop(ENV, None)


# ---- the line ----------------------------------------------------------------------------------------------------------------------------------------------------------------------
def _said(caplog):
    return [r.getMessage() for r in caplog.records if "ONE PART BEHIND THE OTHER" in r.getMessage()]


def test_a_prompt_whose_pieces_are_a_few_rows_short_is_named_once(monkeypatch, caplog):
    monkeypatch.setenv(ENV, "2048")
    h, b = host(), lambda *r: types.SimpleNamespace(rids=list(r) or None)
    with caplog.at_level("WARNING", pfo.logger.name):
        for rid in ("a", "a", "b", "a", "b"):
            pfo.note_short(h.split_refusal(4095), 4095, h, b(rid))
        pfo.note_short("one_sub_chunk", 1000, h, b("c"))
        pfo.note_short("small_range", 4095, None, b("d"))                                                          # nothing to ask: no line, no error
    said = _said(caplog)
    assert len(said) == 2 and "a pass of 4095 rows leaves its second part 2047, 2048 are asked for -- 1 rows short" in said[0] and "rid=a" in said[0] and "rid=b" in said[1]


# ---- the models' own cut ------------------------------------------------------------------------------------------------------------------------------------------------------------
def _qwen(rig_factory, T):
    """(what the model's own cut returns, the same rows through its sequential loop, the lines of the rig) of a pass of ``T`` rows."""
    import flliper.srt.models.qwen4_exp as q
    from flliper.srt.model_executor.forward_context import ForwardContext, forward_context

    r_seq, r_wf, p = rig_factory(), rig_factory(), 4
    toy, x, parent = W.make_toy(r_seq), W.tokens(T), W._Backend("parent", W._Pool(None))
    for r in (r_seq, r_wf):
        r.host.route_fn = lambda mlp, h, fb: W.route(toy, mlp.layer, h)
        r.host.shared_fn = lambda mlp, h: kit.shared_out(toy.W, h)
    pos = torch.arange(p, p + T).expand(3, T).contiguous()
    fb = W._fb(T=T, p=p, mrope_positions=pos)
    fb.rids = ["prompt"]
    pfo.set_backend_factory(lambda: W._Backend("child", parent.req_to_token_pool))
    try:
        fw.install_formhp_host_runtime(r_seq.host)
        with forward_context(ForwardContext(attn_backend=parent)):
            ref, _ = W._glue_model(toy, W.ReqState(T), [])._qwen4_layer_loop(x, None, pos, fb, None, [], ())
        fw.clear_formhp_runtimes()
        fw.install_formhp_host_runtime(r_wf.host)
        with forward_context(ForwardContext(attn_backend=parent)):
            got = q.Qwen4ExpModel._formhp_wavefront_layers(W._glue_model(toy, W.ReqState(T), []), x, pos, fb, None, ())
    finally:
        fw.clear_formhp_runtimes()
        pfo.set_backend_factory(None)
        r_seq.close()
        r_wf.close()
    return got, ref, r_wf.lines


def test_the_qwen_reads_two_uneven_parts_as_one_behind_the_other(rig_factory, monkeypatch, caplog):
    monkeypatch.setenv(ENV, "8")
    with caplog.at_level("WARNING", pfo.logger.name):
        got, _ref, _lines = _qwen(rig_factory, 15)                                                                  # sub-chunks of 8 rows: 8 and 7
    assert got is None and len(_said(caplog)) == 1 and "rid=prompt" in _said(caplog)[0]                             # as before: the loop follows, and the log says so
    monkeypatch.delenv(ENV)
    got, ref, lines = _qwen(rig_factory, 15)
    assert torch.equal(got[0], ref)
    assert len([ln for ln in lines if "mode=wavefront" in ln and "range_rows=8/7 " in ln]) == 1, lines


def test_the_mistrals_read_two_uneven_parts_as_one_behind_the_other(env, rigs, monkeypatch, caplog):
    r_old = rigs()
    monkeypatch.setenv(ENV, "8")
    with caplog.at_level("WARNING", pfo.logger.name):
        ML5W._wave(env, r_old, 3, 15)
    assert any("mode=sequential" in ln and "reason=small_range" in ln for ln in r_old.lines) and len(_said(caplog)) == 1
    monkeypatch.delenv(ENV)
    r_seq, r_wf = rigs(), rigs()
    assert r_wf.host.range_cuts(15) == [8]
    ref, got = ML5W._chunks(env, r_seq, 1, 15, [8], monkeypatch), ML5W._wave(env, r_wf, 2, 15)
    assert torch.equal(got, ref)
    assert all(torch.equal(a, b) for a, b in zip(ML5W._state(env, 1, 15), ML5W._state(env, 2, 15)))
    for r in (r_old, r_seq, r_wf):
        r.close()
    assert len([ln for ln in r_wf.lines if "mode=wavefront" in ln and "range_rows=8/7 " in ln]) == 1, r_wf.lines
