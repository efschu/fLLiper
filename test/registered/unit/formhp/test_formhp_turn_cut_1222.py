# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): a pass that anchors a turn runs as overlapping ranges -- the rule that cuts its descriptor (``turn_anchor.TurnTracks``), for one request and for
several, and when such a pass counts as written. The pass itself, on the real mixers and pools: test_v100_wavefront_ml5_1221; on the card: the boot's GDP-RANGE-CUT SELFTEST.

What must never happen: an anchor inserted into the prefix tree (and written to the disk) whose state no range wrote. The whole batch's own mark is set when a backend reads
the batch, before anyone knows it runs in pieces -- so with pieces only the pieces count."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode  # noqa: E402
from flliper.srt.pdflip.turn_anchor import TurnTracks, insert_verdict  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _on(monkeypatch):
    monkeypatch.setattr(pfo, "_TURN_CUT", {"backend": True, "off": None})
    monkeypatch.delenv(pfo.TURN_ENV, raising=False)


def _entries(t):
    """(row, absolute target, the rows the piece runs of that request)"""
    return [(r, x, (p, p + e)) for r, x, p, e in zip(t.rows, t.targets, t.prefixes, t.ext_lens)]


@pytest.mark.parametrize("t,a,b", [(101, 1, 0), (163, 1, 0), (164, 1, 0), (165, 0, 1), (260, 0, 1), (100, 1, 0)])
def test_the_range_that_ends_at_or_behind_the_target_takes_it(t, a, b):
    d = TurnTracks(1)
    d.add(0, "slot", t, 100, 160)
    x, y = d.cut(64)
    assert (len(x), len(y)) == (a, b) and x.piece and y.piece and not d.piece
    got = _entries(x) + _entries(y)
    assert got == [(0, t, (100, 164) if a else (164, 260))]
    assert (x.slots + y.slots) == ["slot"] and all(0 <= tt - p <= e for q in (x, y) for tt, p, e in zip(q.targets, q.prefixes, q.ext_lens))


def test_it_is_written_when_every_piece_with_an_entry_wrote_and_never_by_the_whole_batchs_mark():
    d = TurnTracks(3)
    d.add(0, "s0", 150, 100, 160)
    d.add(2, "s2", 30, 0, 40)
    d.done.add("gdn")                                                               # the backend read the whole batch first
    assert d.complete()
    a, b = d.cut(64)
    assert not d.complete() and insert_verdict((150, "s0", d, 100, 260)) == (False, "unmarked:gdn")
    a.done.add("gdn")
    assert not d.complete()                                                         # request 2's entry lies in B
    b.done.add("gdn")
    assert d.complete() and insert_verdict((150, "s0", d, 100, 260)) == (True, "ok")
    b2, c = b.cut(32)                                                               # three ranges: B is cut again
    assert _entries(b2) == [] and _entries(c) == [(2, 30, (0, 40))]
    b.done.add("gdn")
    assert not d.complete()
    c.done.add("gdn")
    assert d.complete()                                                             # b2 carries nothing: it owes nothing
    e = TurnTracks(1)
    e.parts = (TurnTracks(1), TurnTracks(1))
    e.add(0, "s", 1, 0, 4)
    assert e.written() == set() and not e.complete()                                # an entry no piece took is never written


def _batch(reqs, turns):
    """An EXTEND of several requests: ``reqs`` = [(prefix, rows)], ``turns`` = {request: absolute target}."""
    n = [r for _p, r in reqs]
    T, starts = sum(n), [sum(n[:i]) for i in range(len(n))]
    fb = ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=len(reqs), input_ids=torch.arange(T), req_pool_indices=torch.arange(len(reqs)),
                      seq_lens=torch.tensor([p + r for p, r in reqs]), out_cache_loc=torch.arange(T) + 1000, seq_lens_sum=sum(p + r for p, r in reqs))
    fb.positions = torch.cat([torch.arange(p, p + r) for p, r in reqs])
    fb.extend_num_tokens = T
    fb.extend_seq_lens, fb.extend_prefix_lens = torch.tensor(n), torch.tensor([p for p, _ in reqs])
    fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = list(n), [p for p, _ in reqs]
    fb.extend_start_loc = torch.tensor(starts)
    fb.seq_lens_cpu = torch.tensor([p + r for p, r in reqs])
    t = TurnTracks(len(reqs))
    for i, x in turns.items():
        t.add(i, torch.tensor([50 + i]), x, *reqs[i])
    fb.pdflip_turn_tracks = t
    return fb


def _held(children):
    """What the children hold together: {slot: (absolute target, its request's rows in that child)}; every entry lies in its child's rows."""
    out = {}
    for c in children:
        t = c.pdflip_turn_tracks
        if t is None or not len(t):
            continue
        assert t.geometry_matches(c.batch_size, c.extend_prefix_lens_cpu, c.extend_seq_lens_cpu)
        for r, s, x, p, e in zip(t.rows, t.slots, t.targets, t.prefixes, t.ext_lens):
            assert 0 <= x - p <= e and int(s) not in out
            out[int(s)] = (x, (p, p + e))
    return out


def test_one_request_in_three_ranges():
    for x, rows in ((10, (0, 64)), (64, (0, 64)), (65, (64, 128)), (129, (128, 200)), (200, (128, 200))):
        fb = _batch([(0, 200)], {0: x})
        assert pfo.batch_refusal(fb) is None
        assert _held(pfo.build_children_k(fb, [64, 128])) == {50: (x, rows)}


def test_several_requests_cut_inside_the_first():
    fb = _batch([(500, 200), (0, 30), (90, 40)], {0: 690, 1: 7, 2: 130})
    assert pfo.multi_refusal(fb) is None
    kids = pfo.build_children_multi_k(fb, [64, 128])
    assert [c.batch_size for c in kids] == [1, 1, 3]
    assert _held(kids) == {50: (690, (628, 700)), 51: (7, (0, 30)), 52: (130, (90, 130))}


def test_the_longest_request_in_front_keeps_everyones_anchor():
    fb = _batch([(0, 30), (500, 200), (90, 40)], {0: 7, 1: 540, 2: 130})
    cuts, front = pfo.multi_choose(fb, [64, 128], 64)
    assert cuts == [64, 128] and front[0] == 1
    kids = pfo.build_children_multi_k(front[1], cuts)
    assert _held(kids) == {50: (7, (0, 30)), 51: (540, (500, 564)), 52: (130, (90, 130))}
    t = fb.pdflip_turn_tracks
    assert not t.complete()
    for c in kids:
        if len(c.pdflip_turn_tracks):
            c.pdflip_turn_tracks.done.add("gdn")
    assert t.complete()
    pfo.turn_whole(fb)                                                              # it runs whole after all: its own mark counts again
    assert not t.complete() and t.parts == ()


def test_a_batch_the_plan_does_not_match_writes_nothing_in_pieces_either():
    fb = _batch([(0, 200)], {0: 10})
    fb.pdflip_turn_tracks.prefixes = [1]
    assert _held(pfo.build_children_k(fb, [64])) == {} and not fb.pdflip_turn_tracks.complete()


def test_what_is_refused_as_before(monkeypatch):
    fb = _batch([(0, 200)], {0: 10})
    for change in (lambda: monkeypatch.setitem(pfo._TURN_CUT, "backend", False), lambda: monkeypatch.setitem(pfo._TURN_CUT, "off", "a state differs"),
                   lambda: monkeypatch.setenv(pfo.TURN_ENV, "0"), lambda: fb.pdflip_turn_tracks.need.add("ple_conv")):
        assert pfo.batch_refusal(fb) is None
        change()
        assert pfo.batch_refusal(fb) == "field:pdflip_turn_tracks"
        with pytest.raises(pfo.ForwardBatchSplitRefused):
            pfo.build_children(fb, 64)
        pfo._TURN_CUT.update(backend=True, off=None)
        monkeypatch.setenv(pfo.TURN_ENV, "1")


def _req(salt):
    from types import SimpleNamespace

    return SimpleNamespace(extra_key=salt)


def test_until_the_acceptance_has_read_one_only_probes_write_an_anchor_this_way(monkeypatch):
    """The switch starts at ``probe`` -- a real turn keeps the old way, and so does a pass it shares with a probe."""
    from flliper.srt.formhp_pdv100_adopt import PROBE_SALT

    monkeypatch.setenv(pfo.TURN_ENV, "probe")
    probe, real, other = _req(PROBE_SALT + "D-1f3a"), _req(None), _req("a-users-salt")
    reqs3 = [(500, 200), (0, 30), (90, 40)]
    for reqs, ok in (([probe], True), ([real], False), ([other], False), (None, False), ([], False)):
        fb = _batch([(0, 200)], {0: 10})
        fb.reqs = reqs
        assert (pfo.batch_refusal(fb) is None) is ok, reqs
    for reqs, ok in (([probe] * 3, True), ([probe, real, probe], False), ([real, probe, probe], False), ([probe, probe, other], False), ([probe], False)):
        fb = _batch(reqs3, {0: 690})
        fb.reqs = reqs
        assert (pfo.multi_refusal(fb) is None) is ok, reqs
    fb = _batch(reqs3, {0: 690, 1: 7, 2: 130})                                       # three ranges: the piece that is cut again still knows its requests
    fb.reqs = [probe] * 3
    assert _held(pfo.build_children_multi_k(fb, [64, 128])) == {50: (690, (628, 700)), 51: (7, (0, 30)), 52: (130, (90, 130))}
    fb = _batch([(0, 200)], {0: 129})
    fb.reqs = [probe]
    assert _held(pfo.build_children_k(fb, [64, 128])) == {50: (129, (128, 200))}
    fb = _batch([(0, 200)], {})                                                      # a pass without an anchor asks for no salt
    fb.reqs = [real]
    assert pfo.batch_refusal(fb) is None
    monkeypatch.setenv(pfo.TURN_ENV, "1")
    fb = _batch([(0, 200)], {0: 10})
    fb.reqs = [real]
    assert pfo.batch_refusal(fb) is None


def test_the_verdict_of_the_self_test_does_not_depend_on_the_switch(monkeypatch):
    for v in ("0", "probe", "1"):
        monkeypatch.setenv(pfo.TURN_ENV, v)
        assert pfo.turn_cut_tested() and pfo.turn_cut_on() is (v != "0")
    pfo.turn_cut_off("a state differs")
    assert not pfo.turn_cut_tested() and not pfo.turn_cut_on()
    import inspect

    from flliper.srt.models import mistral_large_5 as M

    assert "if _pfo_t.turn_cut_tested():" in inspect.getsource(M)


def test_a_cut_that_puts_an_entry_outside_its_rows_is_refused(monkeypatch):
    orig = TurnTracks.cut

    def wrong(self, m):
        a, b = orig(self, m)
        b.prefixes = [p - m for p in b.prefixes]
        return a, b

    monkeypatch.setattr(TurnTracks, "cut", wrong)
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="meta:turn"):
        pfo.build_children(_batch([(0, 200)], {0: 150}), 64)


def test_the_boots_self_test_runs_the_rule_and_turns_the_overlap_off_when_it_fails(monkeypatch, caplog):
    """On the CPU with a small mixer in its fp32 form: the bound holds; with a rule that is one row off it does not, and the passes run as before."""
    import sys

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "models"))
    import nc_ref as R
    import test_mistral_large_5_1219 as ML5T

    from flliper.srt.models import mistral_large_5 as M

    params = R.small_params(pattern="M-*E")
    _cfg, model, _ = ML5T.build(params, R.random_weights(params, seed=11), torch.bfloat16)
    gdp = next(b.mixer for b in model.blocks.values() if isinstance(b.mixer, M.GDPMixer))
    monkeypatch.setattr(M, "CUT_ONCE_TOL", 5e-2)                                    # bf16 sums of a tiny model on the CPU
    txt = M.gdp_range_cut_selftest(gdp, "cpu", rows=40, chunk=16)
    assert pfo.turn_cut_on(), txt
    orig = TurnTracks.cut

    def off_by_one(self, m):
        a, b = orig(self, m)
        b.targets = [min(t + 1, p + e) for t, p, e in zip(b.targets, b.prefixes, b.ext_lens)]
        return a, b

    monkeypatch.setattr(TurnTracks, "cut", off_by_one)
    M.gdp_range_cut_selftest(gdp, "cpu", rows=40, chunk=16)
    assert not pfo.turn_cut_on() and "GDP-RANGE-CUT SELFTEST FAILED" in caplog.text
