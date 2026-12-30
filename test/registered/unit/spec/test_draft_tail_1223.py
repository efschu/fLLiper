# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (FORMHP-DRAFT-TAIL): of a prompt the draft is told only the rows it will ever read.

Pinned, CPU only: which rows of which piece; the layer loop captures exactly those, whole or as a wavefront's ranges; the production finish (DFlashWorkerV2.prefill_after_target) against the real
mapper writes them, takes no slot and reclaims none for the others, and leaves the request's next draft window as the way before leaves it -- slot by slot the same rows, whatever the pieces."""
from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

import test_dflash_window_pool_long_prefill_1023 as lp  # noqa: E402
from flliper.srt.speculative import formhp_draft_tail as dt  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

W = lp.W


def batch_of(prefix, n, total, reqs=1):
    b, out = lp._chunk(prefix, n, 0)
    b.reqs = [types.SimpleNamespace(origin_input_ids=range(total))] * reqs
    return b, out


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv(dt.ENV, raising=False)
    monkeypatch.setattr(dt, "STATS", {"passes": 0, "rows": 0, "handed": 0, "said": 0})


@pytest.mark.parametrize("prefix,n,total,want", [
    (0, 14336, 71601, (14336, 14336)), (57344, 14257, 71601, (14257 - 2 * W, 14257)), (43008, 14336, 58000, (14336 - (57344 - (58000 - 2 * W)), 14336)),
    (0, 3000, 3000, None), (0, 4096, 4096, None), (0, 4097, 4097, (1, 4097)), (71601, 900, 72501, None), (0, 14336, 14336 + 2 * W, (14336, 14336)), (0, 14336, 14335 + 2 * W, (14335, 14336)),
    (57344, 14336, 60000, (14336 - 2 * W, 14336)),                                                # a request with an answer behind its prompt is read again: the piece's own end counts
])
def test_which_rows(prefix, n, total, want):
    assert dt.span(batch_of(prefix, n, total)[0], W) == want


def test_who_hands_over_every_row(monkeypatch):
    b = batch_of(0, 14336, 71601)[0]
    assert dt.span(b, 0) is None                                                                  # no window pool
    two = batch_of(0, 14336, 71601, reqs=2)[0]
    two.extend_lens, two.prefix_lens = [8000, 6336], [0, 0]
    assert dt.span(two, W) == (14336, 14336)                                                     # qwen-1224: neither prompt ends here
    two.reqs = [types.SimpleNamespace(origin_input_ids=range(8000)), two.reqs[1]]
    assert dt.span(two, W) == (8000 - 2 * W, 14336)                                              # the first one does: from its last windows on, the second one's rows with them
    two.reqs = [types.SimpleNamespace(origin_input_ids=range(4000)), two.reqs[1]]
    two.extend_lens = [4000, 10336]
    assert dt.span(two, W) is None                                                               # a short one in front: every row
    monkeypatch.setenv(dt.ENV, "0")
    assert dt.span(b, W) is None and dt.note(b, W) is None and b._draft_rows is None
    monkeypatch.setenv(dt.ENV, "1")
    assert dt.span(batch_of(57344, 14257, 71601)[0], W) == (14257 - W, 14257)
    monkeypatch.delenv(dt.ENV)
    assert dt.note(b, W) == (14336, 14336) == dt.of(b) and dt.STATS["rows"] == 14336 and dt.STATS["handed"] == 0


def test_a_wavefronts_ranges_get_their_own_part():
    for rows, want in (((14336, 14336), [(6144, 6144), (8192, 8192)]), ((10240, 14336), [(6144, 6144), (4096, 8192)]), ((5000, 14336), [(5000, 6144), (0, 8192)]), (None, [None, None])):
        kids = [types.SimpleNamespace(), types.SimpleNamespace()]
        dt.children(types.SimpleNamespace(_draft_rows=rows), kids, [0, 6144, 14336])
        assert [k._draft_rows for k in kids] == want
        if rows:
            assert sum(b - a for a, b in want) == rows[1] - rows[0]


def test_the_cut_of_a_forward_never_passes_the_parents_rows_on():
    from flliper.srt import formhp_pf_overlap as pfo

    assert pfo.field_class("_draft_rows") == "dropped"
    kid = pfo._child_copy(types.SimpleNamespace(_draft_rows=(3, 9), other=1))
    assert not hasattr(kid, "_draft_rows") and kid.other == 1


def test_select():
    h, loc, pos = torch.arange(10.0)[:, None], torch.arange(10), torch.arange(100, 110)
    assert [t.tolist() for t in dt.select((7, 10), h[7:], loc, pos)] == [[[7.0], [8.0], [9.0]], [7, 8, 9], [107, 108, 109]]
    assert [t.tolist() for t in dt.select((7, 10), h, loc, pos)] == [[[7.0], [8.0], [9.0]], [7, 8, 9], [107, 108, 109]]      # a recorded body gave every row
    assert [t.numel() for t in dt.select((10, 10), h[10:], loc, pos)] == [0, 0, 0] == [t.numel() for t in dt.select((10, 10), h, loc, pos)]
    assert dt.select(None, h, loc, pos)[0] is h
    with pytest.raises(RuntimeError, match="5 rows of features for the rows 7..10"):
        dt.select((7, 10), h[:5], loc, pos)


# ------------------------------------------------------------------------------------------------------------------------------------------------ the worker's finish
def finish_of(mapper, written):
    """The production finish over the real mapper; what it writes is kept per draft slot: the row's feature."""
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    slots = {}

    def append(target_hidden, cache_loc, positions):
        assert int(target_hidden.shape[0]) == int(cache_loc.numel()) == int(positions.numel()) > 0
        d = mapper.translate_write(cache_loc)
        written.append(int(cache_loc.numel()))
        for s, f, p in zip(d.tolist(), target_hidden[:, 0].tolist(), positions.tolist()):
            assert f == p, "a row's feature went to another row's place"
            slots[s] = f

    fake = types.SimpleNamespace(draft_window_size=W, _solo_pool_filter_prefill=lambda b, h, l, p: (h, l, p), _target_context_hidden=lambda lo: lo.hidden_states,
                                 _tp_sync=types.SimpleNamespace(sync=lambda *a: None), _solo_is_shadow=False, _solo_pool_mapper=mapper, _window_pool=True, _append_target_hidden_to_draft_kv_by_loc=append,
                                 model_runner=types.SimpleNamespace(server_args=types.SimpleNamespace(attention_backend="torch_native"),
                                                                    req_to_token_pool=types.SimpleNamespace(req_to_token=lp._req_to_token())),
                                 _release_target_context_hidden=lambda lo: None, _make_next_draft_input_prefill=lambda bonus_tokens, seq_lens: "next")
    fake._window_pool_mark_prefill_tails = lambda b, m: DFlashWorkerV2._window_pool_mark_prefill_tails(fake, b, m)
    return (lambda b, out: DFlashWorkerV2.prefill_after_target(fake, b, out)), slots


def read_a_prompt(total, pieces, captured, monkeypatch, tail="2"):
    """-> (the mapper, feature per draft slot, rows written a piece). ``captured``: "span" = the layer loop gave only the span, "all" = a recorded body gave every row."""
    monkeypatch.setenv(dt.ENV, tail)
    m, written = lp._mapper(True), []
    lp._warm_last_decode_round(m, 1800)
    finish, slots = finish_of(m, written)
    p = 0
    for n in pieces:
        b, out = batch_of(p, n, total)
        rows = dt.note(b, W)
        f = torch.arange(p, p + n, dtype=torch.float32)[:, None]
        out.logits_output.hidden_states = f if rows is None or captured == "all" else f[rows[0]: rows[1]]
        assert finish(b, out) == "next"
        p += n
    assert p == total
    return m, slots, written


@pytest.mark.parametrize("pieces", [[14336, 14336, 14336, 14336, 14257], [4096] * 5 + [1000], [14336, 700], [264] * 31, [3000], [2048, 2048, 2048, 1]])
@pytest.mark.parametrize("captured", ["span", "all"])
def test_the_next_draft_window_is_the_one_before(monkeypatch, pieces, captured):
    total = sum(pieces)
    old, old_slots, old_rows = read_a_prompt(total, pieces, "all", monkeypatch, tail="0")
    new, new_slots, new_rows = read_a_prompt(total, pieces, captured, monkeypatch)
    lo = max(0, total - W)
    window = torch.arange(lp._base(0) + lo, lp._base(0) + total)
    for m, slots in ((old, old_slots), (new, new_slots)):
        d = m.map[window]
        assert bool((d > 0).all()) and [slots[int(s)] for s in d] == [float(x) for x in range(lo, total)]
        assert int(m._slot_tail.sum()) == min(W, total)
    assert sum(old_rows) == total and sum(new_rows) == min(total, 2 * W) and all(n > 0 for n in new_rows)
    # the rows in front of the prompt's last two windows took no draft slot, and nobody's slot was reclaimed for them
    front = torch.arange(lp._base(0), lp._base(0) + max(0, total - 2 * W))
    assert int((new.map[front] > 0).sum()) == 0
    assert new.reclaim_events <= old.reclaim_events and (total < 30000 or (new.reclaim_events == 0 < old.reclaim_events))


# ------------------------------------------------------------------------------------------------------------------------------------------------ the layer loop
def test_the_layer_loop_captures_those_rows(monkeypatch):
    from flliper.srt.models import qwen4_exp as q

    H, HC = 3, 4

    class Layer:
        ple = None

        def __call__(self, positions, hidden_states, residual, forward_batch, ple_batch, captured_last_layer_outputs):
            return hidden_states + 1.0, None

    monkeypatch.setattr(q._pfgraph, "active", lambda: monkeypatch.active)
    monkeypatch.active = False
    model = types.SimpleNamespace(start_layer=0, end_layer=4, layers=[Layer() for _ in range(4)], hc_count=HC, hidden_size=H, pp_group=types.SimpleNamespace())
    x = torch.arange(10.0)[:, None].expand(10, H * HC).contiguous()

    def run(rows, pp=None):
        model.pp_group = pp or types.SimpleNamespace()
        fb, aux = types.SimpleNamespace(_draft_rows=rows), []
        out, _r = q.Qwen4ExpModel._qwen4_layer_loop(model, x, None, torch.arange(10), fb, None, aux, (1, 3), ple_prefetch=False)
        assert torch.equal(out, x + 4)
        return aux

    whole = run(None)
    assert [a.shape for a in whole] == [(10, H)] * 2
    for rows in ((6, 10), (10, 10), (0, 10)):
        got = run(rows)
        assert all(torch.equal(g, w[rows[0]: rows[1]]) for g, w in zip(got, whole))
    assert run((6, 10), types.SimpleNamespace(_pf2b_real=object()))[0].shape == (10, H)            # a PF2b stage hands every row on, as before
    monkeypatch.active = True
    assert run((6, 10))[0].shape == (10, H)                                                       # a recorded body as well


@pytest.mark.parametrize("rows", [(6, 10), (10, 10), (0, 10)])
def test_the_logits_step_never_looks_for_the_sampled_row_in_them(rows):
    """The production LogitsProcessor behind an extend of ten rows: the features it was given may be the span alone -- row 9 of them is no row, on a card a read past the end."""
    from flliper.srt.layers.logits_processor import LogitsMetadata, LogitsProcessor
    from flliper.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode

    hidden, layers = torch.arange(20.0).view(10, 2), [torch.arange(30.0).view(10, 3) + 100 * i for i in range(2)]
    given = [t[rows[0]: rows[1]] for t in layers]
    for mode, features in ((CaptureHiddenMode.FULL, given), (CaptureHiddenMode.FULL, layers), (CaptureHiddenMode.LAST, layers)):
        md = LogitsMetadata(forward_mode=ForwardMode.EXTEND, capture_hidden_mode=mode, extend_seq_lens=torch.tensor([10]), extend_seq_lens_cpu=[10])
        pruned, before, aux_last, *_rest = LogitsProcessor._get_pruned_states(None, hidden, None, features, md)
        kept = LogitsProcessor._get_hidden_states_to_store(None, hidden, None, features, pruned, before, aux_last, None, md)
        assert pruned.tolist() == [[18.0, 19.0]] and torch.equal(kept, torch.cat([t[9:10] for t in layers] if mode.is_last() else features, dim=-1))


def test_the_forward_batch_carries_it_and_only_there():
    """ForwardBatch.init_new takes the span from an extend that captures; the source is read (the constructor needs a model runner)."""
    import inspect

    from flliper.srt.model_executor.forward_batch_info import ForwardBatch
    from flliper.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    src = inspect.getsource(ForwardBatch.init_new)
    assert 'draft_rows = getattr(batch, "_draft_rows", None) if capture_hidden_mode is not None and batch.forward_mode.is_extend() else None' in src and "ret._draft_rows = draft_rows" in src
    assert src.index("draft_rows = getattr") < src.index("if capture_hidden_mode is None:")        # the caller's own word, not the default that follows
    seen = []
    w = types.SimpleNamespace(draft_window_size=W, _solo_pool_mapper=object(), _window_pool=True, _cross_dual_capture=False)
    b = batch_of(0, 14336, 71601)[0]
    DFlashWorkerV2._extend_note_and_capture(w, b)
    seen.append(b._draft_rows)
    for change in (dict(_window_pool=False), dict(_solo_pool_mapper=None), dict(_cross_dual_capture=True)):
        DFlashWorkerV2._extend_note_and_capture(types.SimpleNamespace(**{**w.__dict__, **change}), b)
        seen.append(b._draft_rows)
    assert seen == [(14336, 14336), None, None, None]


def test_the_switch_is_registered():
    from flliper.srt import environ
    from flliper.srt import formhp_pf2b_switches as sw

    assert environ.envs.FLLIPER_FORMHP_DRAFT_TAIL.get() == 2 and "FLLIPER_FORMHP_DRAFT_TAIL" in sw.NAMES
