# SPDX-License-Identifier: Apache-2.0
"""qwen-uebertrag-1223 (q3): Qwen3.8-Flash-Next's prefill passes that anchor a turn run as overlapping ranges.

Measured, Qwen, 7.-18.12. (FORMHP-PFOVERLAP, D log 1207_202210): 1327 passes of 4097 rows or more, none overlapped: 661 x ``field:mamba_track_mask_cpu`` (the cut
knew the field since 14.11. on another branch; on this line since cce97fd32a), 665 x ``field:pdflip_turn_tracks`` -- the second track of the turn anchor, which the
cut let through for a backend with a snapshot at every row and nothing but its recurrent state (Mistral's GDP). Qwen's linear layers (GDN) leave a state every 64 rows, and its
PLE layer has two side states: the short conv's window and the n-gram history.

Here the REAL code of all of them runs on the CPU -- the cut (formhp_pf_overlap.build_children*, the PLE batch cuts, the rotation), the GDN backend's metadata and
``forward_extend`` around stand-ins of its two kernels, the PLE layer's ``_short_conv``, ``_commit_ple_batch`` -- over states that name their (request, position). A pass
in ranges must leave exactly what the whole pass leaves: in every working slot, every track slot, every turn slot; and count as written exactly then.

MUTANTS: the state behind a range's last row read from ``h``; a range without a track of its own writes no turn row; the anchor at the cut given to the range behind it;
the n-gram mark of the whole batch not counted.
"""

from __future__ import annotations

import inspect
import os
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf_overlap as pfo  # noqa: E402
from flliper.srt.layers.attention.linear import gdn_backend as G  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardBatch, ForwardMode  # noqa: E402
from flliper.srt.model_executor.forward_context import ForwardContext, forward_context  # noqa: E402
from flliper.srt.models import qwen4_exp as q  # noqa: E402
from flliper.srt.pdflip.turn_anchor import TurnTracks, insert_verdict  # noqa: E402
from flliper.srt.server_args import set_global_server_args_for_scheduler  # noqa: E402
from flliper.srt.server_args import ServerArgs  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=40, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

GRID = 64
CONV = 4 - 1          # GDN's conv window
PLE_S = 5             # the PLE short conv's window
NGRAM = 3
SLOTS = 40
DT = torch.float64


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    sa = ServerArgs(model_path="dummy", page_size=GRID)
    sa._mamba_cache_chunk_size = GRID
    set_global_server_args_for_scheduler(sa)
    monkeypatch.setattr(pfo, "_TURN_CUT", {"backend": False, "off": None})
    monkeypatch.delenv(pfo.TURN_ENV, raising=False)
    monkeypatch.setattr(q._ple_handoff, "enabled", lambda: False)
    pfo.note_turn_cut_backend(grid=GRID)
    pfo.note_turn_cut_kinds("ple_conv", "ple_ngram")


# ---- a world whose states name themselves: the input at position x of request r is ``val(r, x)``, the state after it ``st(r, x + 1)`` ------------------------------
def val(r, x):
    return float((r + 1) * 1_000_000 + x + 1)


def st(r, n):
    return float((r + 1) * 10_000_000 + n)


class Pool:
    """The hybrid pool's rows: GDN conv / recurrent state, the PLE conv window, the n-gram history. Request r's working slot is ``5 + r``."""

    def __init__(self, reqs):
        self.conv = torch.zeros(SLOTS, 1, CONV, dtype=DT)
        self.ssm = torch.zeros(SLOTS, 1, dtype=DT)
        self.ple = torch.zeros(SLOTS, 1, PLE_S, dtype=DT)
        self.ngram = torch.zeros(SLOTS, NGRAM - 1, dtype=torch.int64)
        for r, (p, _n) in enumerate(reqs):
            s = 5 + r
            self.conv[s, 0] = torch.tensor([val(r, p - CONV + i) if p - CONV + i >= 0 else 0.0 for i in range(CONV)], dtype=DT)
            self.ple[s, 0] = torch.tensor([val(r, p - PLE_S + i) if p - PLE_S + i >= 0 else 0.0 for i in range(PLE_S)], dtype=DT)
            self.ngram[s] = torch.tensor([int(val(r, p - NGRAM + 1 + i)) if p - NGRAM + 1 + i >= 0 else 0 for i in range(NGRAM - 1)])
            self.ssm[s] = st(r, p)
        self.ple_window_cache = None
        self.mamba_pool = None

    def get_mamba_indices(self, rpi):
        return rpi.to(torch.int64) + 5

    def translate_mamba_indices(self, x):
        return x

    def mamba2_layer_cache(self, _layer):
        return types.SimpleNamespace(conv=[self.conv], temporal=self.ssm)

    def short_conv_layer_cache(self, _layer):
        return self.ple

    def get_ngram_context(self, idx):
        return self.ngram.index_select(0, idx)

    def set_ngram_context(self, idx, ctx):
        self.ngram[idx.long()] = ctx.to(self.ngram.dtype)

    def everything(self):
        return {"conv": self.conv.clone(), "ssm": self.ssm.clone(), "ple": self.ple.clone(), "ngram": self.ngram.clone()}


def _backend(pool):
    be = object.__new__(G.GDNAttnBackend)
    be.device = torch.device("cpu")
    be.conv_states_shape = pool.conv.shape
    be.req_to_token_pool = pool
    be.replayssm_write_pos_list = None
    be.enable_unified_memory = False
    be.token_to_kv_pool = None
    be.kernel_dispatcher = types.SimpleNamespace(extend=lambda **kw: _extend(be, **kw))
    return be


def _extend(be, *, q, ssm_states, cache_indices, query_start_loc, **_kw):
    """The chunk kernel's stand-in: ``h`` = the state before every 64-row chunk of every row, the last state into the working slot."""
    h = []
    for i, s in enumerate(cache_indices.tolist()):
        n0 = float(ssm_states[s, 0])
        rows = int(query_start_loc[i + 1] - query_start_loc[i])
        h += [n0 + GRID * k for k in range((rows - 1) // GRID + 1)]
        ssm_states[s, 0] = n0 + rows
    return q, None, torch.tensor(h, dtype=DT).view(1, -1, 1)


def _conv1d(x, _w, _b, *, conv_states, cache_indices, query_start_loc, **_kw):
    """The conv kernel's stand-in: the working slot's window becomes the last CONV inputs of its row."""
    for i, s in enumerate(cache_indices.tolist()):
        a, b = int(query_start_loc[i]), int(query_start_loc[i + 1])
        conv_states[s, 0] = torch.cat([conv_states[s, 0], x[0, a:b]])[-CONV:]
    return x


LAYER = types.SimpleNamespace(layer_id=0, conv_weights=None, bias=None, activation="silu", q_dim=1, k_dim=0, v_dim=0, num_q_heads=1, num_k_heads=1, num_v_heads=1,
                              head_q_dim=1, head_k_dim=0, head_v_dim=0, A_log=None, dt_bias=None)


def _ple_layer():
    me = types.SimpleNamespace(layer_id=2, short_conv_state_len=PLE_S, short_conv_dilation=1, conv_channels=1,
                               conv1d=types.SimpleNamespace(weight=torch.ones(1, 1, PLE_S + 1, dtype=DT)))
    me._short_conv_packed = types.MethodType(q.Qwen4ExpPLELayer._short_conv_packed, me)
    return me


def _batch(reqs, turns, track):
    """The EXTEND the scheduler hands over: ``reqs`` = [(prefix, rows)], ``turns`` = [(request, absolute target)], ``track`` = [bool]: the row's own track at the last
    boundary (unaligned length, ``_force_track_h``'s +1)."""
    n = [r for _p, r in reqs]
    bs, T, starts = len(reqs), sum(n), [sum(n[:i]) for i in range(len(n))]
    toks = torch.cat([torch.tensor([int(val(r, x)) for x in range(p, p + m)]) for r, (p, m) in enumerate(reqs)])
    fb = ForwardBatch(forward_mode=ForwardMode.EXTEND, batch_size=bs, input_ids=toks, req_pool_indices=torch.arange(bs), seq_lens=torch.tensor([p + r for p, r in reqs]),
                      out_cache_loc=torch.arange(T) + 1000, seq_lens_sum=sum(p + r for p, r in reqs))
    fb.positions = torch.cat([torch.arange(p, p + r) for p, r in reqs])
    fb.extend_num_tokens = T
    fb.extend_seq_lens, fb.extend_prefix_lens = torch.tensor(n), torch.tensor([p for p, _ in reqs])
    fb.extend_seq_lens_cpu, fb.extend_prefix_lens_cpu = list(n), [p for p, _ in reqs]
    fb.extend_start_loc = torch.tensor(starts)
    fb.seq_lens_cpu = torch.tensor([p + r for p, r in reqs])
    if any(track):
        ends = [p + (r // GRID) * GRID + (1 if r % GRID else 0) for p, r in reqs]           # the last boundary, forced onto ``h`` when it is inside
        fb.mamba_track_mask = torch.tensor(list(track))
        fb.mamba_track_indices = torch.arange(20, 20 + bs)
        fb.mamba_track_seqlens = torch.tensor(ends)
        fb.mamba_track_mask_cpu, fb.mamba_track_seqlens_cpu = list(track), list(ends)
    if turns:
        t = TurnTracks(bs, need=("ple_conv", "ple_ngram"))
        for k, (r, x) in enumerate(turns):
            t.add(r, torch.tensor([30 + k]), x, *reqs[r])
        fb.pdflip_turn_tracks = t
    return fb


def _layers(be, fb, pleb):
    """What the pass leaves in the pool: one GDN layer and the PLE layer over the batch's inputs."""
    x = fb.input_ids.to(DT).unsqueeze(1)
    be.forward_extend(LAYER, fb, x, None, None)
    q.Qwen4ExpPLELayer._short_conv(_ple_layer(), x, fb, pleb)


def _run(monkeypatch, reqs, turns, track, cuts, rotate=None):
    """The pass whole (``cuts`` = []) or as ranges, as ``Qwen4ExpModel.forward`` runs it. -> (what the pool holds, the turn descriptor)."""
    monkeypatch.setattr(G, "causal_conv1d_fn", _conv1d)
    monkeypatch.setattr(G, "fused_gdn_gating", lambda *a: (None, None))
    pool = Pool(reqs)
    parent_be = _backend(pool)
    fb = _batch(reqs, turns, track)
    ctx = ForwardContext(attn_backend=parent_be)
    with forward_context(ctx):
        parent_be.init_forward_metadata(fb)                                                 # the runner, before the model's forward
        ple = q._prepare_ple_batch(fb.input_ids, fb, ngram_size=NGRAM, ngram_eos_token_id=0)
        if not cuts:
            _layers(parent_be, fb, ple)
        else:
            run_fb, run_ple = fb, ple
            multi = len(reqs) > 1
            if rotate:
                run_fb, _base = pfo.rotate_requests(fb, rotate)
                run_ple = q._rotate_ple_batch(ple, rotate, [int(x) for x in fb.extend_seq_lens_cpu])
            build = pfo.build_children_multi_k if multi else pfo.build_children_k
            kids = build(run_fb, cuts, track_chunk=GRID if any(track) else None)
            ples, rest, base, lens = [], run_ple, 0, [int(x) for x in run_fb.extend_seq_lens_cpu]
            for c in cuts:
                if multi:
                    a, rest = q._split_ple_batch_multi(rest, c - base, lens)
                    lens = [lens[0] - (c - base)] + lens[1:]
                else:
                    a, rest = q._split_ple_batch_for_wavefront(rest, c - base)
                ples.append(a)
                base = c
            ples.append(rest)
            bes = [_backend(pool) for _ in kids]
            for b, k in zip(bes, kids):
                b.init_forward_metadata(k)
            for b, k, p in zip(bes, kids, ples):
                _layers(b, k, p)
        q._commit_ple_batch(ple, fb)                                                         # once, behind the layers
    return pool.everything(), getattr(fb, "pdflip_turn_tracks", None)


def _same(a, b):
    """Every slot but 0: the pools' reserved one takes what a masked-off row writes (``_ple_track_targets``)."""
    for k in a:
        assert torch.equal(a[k][1:], b[k][1:]), (k, torch.nonzero(a[k] != b[k])[:4].tolist())


def _names(pool, slot, r, t):
    """``slot`` holds request r's state after its first ``t`` tokens, in every kind."""
    assert float(pool["ssm"][slot, 0]) == st(r, t)
    assert pool["conv"][slot, 0].tolist() == [val(r, t - CONV + i) for i in range(CONV)]
    assert pool["ple"][slot, 0].tolist() == [val(r, t - PLE_S + i) for i in range(PLE_S)]
    assert pool["ngram"][slot].tolist() == [int(val(r, t - NGRAM + 1 + i)) for i in range(NGRAM - 1)]


# ---- one request ---------------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("track", [True, False])
@pytest.mark.parametrize("t", [128, 192, 256, 320, 384, 448, 512, 576])
def test_one_request_an_anchor_before_at_and_behind_every_cut(monkeypatch, t, track):
    p, T = 64, 600
    whole, w_turn = _run(monkeypatch, [(p, T)], [(0, t)], [track], [])
    _names(whole, 30, 0, t)
    assert w_turn.complete()
    for cuts in ([192], [384], [192, 384], [64, 128, 192]):
        got, turn = _run(monkeypatch, [(p, T)], [(0, t)], [track], cuts)
        _same(whole, got)
        assert turn.complete() and insert_verdict((t, 30, turn, p, p + T)) == (True, "ok"), (cuts, turn.written())


def test_several_anchors_of_one_pass(monkeypatch):
    turns = [(0, 128), (0, 256), (0, 320), (0, 640)]
    whole, w_turn = _run(monkeypatch, [(64, 700)], turns, [True], [])
    for k, (r, t) in enumerate(turns):
        _names(whole, 30 + k, r, t)
    for cuts in ([256], [192, 448]):
        got, turn = _run(monkeypatch, [(64, 700)], turns, [True], cuts)
        _same(whole, got)
        assert turn.complete() and w_turn.complete()


# ---- several requests ----------------------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("track", [(True, True, True), (True, False, True), (False, True, False)])
def test_several_requests_cut_inside_the_first_and_with_the_longest_in_front(monkeypatch, track):
    reqs = [(128, 500), (0, 130), (192, 90)]
    turns = [(0, 320), (0, 576), (1, 64), (2, 256)]
    whole, w_turn = _run(monkeypatch, reqs, turns, list(track), [])
    for k, (r, t) in enumerate(turns):
        _names(whole, 30 + k, r, t)
    assert w_turn.complete()
    for cuts in ([192], [192, 384]):
        got, turn = _run(monkeypatch, reqs, turns, list(track), cuts)
        _same(whole, got)
        assert turn.complete(), (cuts, turn.written())
    reqs = [(0, 130), (192, 90), (128, 500)]                                                 # the long one stands last: rotated to the front
    turns = [(0, 64), (1, 256), (2, 320), (2, 576)]
    whole, _ = _run(monkeypatch, reqs, turns, list(track), [])
    got, turn = _run(monkeypatch, reqs, turns, list(track), [192, 384], rotate=2)
    _same(whole, got)
    assert turn.complete(), turn.written()


def test_random_passes(monkeypatch):
    g = torch.Generator().manual_seed(1223)

    def ri(a, b):
        return int(torch.randint(a, b + 1, (1,), generator=g))

    n_multi = n_anchor = 0
    for _ in range(60):
        bs = ri(1, 4)
        reqs = [(GRID * ri(0, 5), ri(1, 260)) for _ in range(bs)]
        reqs[0] = (reqs[0][0], ri(200, 700))
        turns = []
        for r, (p, n) in enumerate(reqs):
            for t in sorted({p + GRID * ri(1, max(1, n // GRID)) for _ in range(ri(0, 2))}):
                if p + PLE_S <= t < p + n:                                                   # (the scheduler plans none closer to the prefix)
                    turns.append((r, t))
        track = [True] + [bool(ri(0, 1)) for _ in range(bs - 1)]
        k = [GRID * x for x in sorted({ri(1, (reqs[0][1] - 1) // GRID) for _ in range(ri(1, 3))})]
        whole, w_turn = _run(monkeypatch, reqs, turns, track, [])
        got, turn = _run(monkeypatch, reqs, turns, track, k)
        _same(whole, got)
        if turns:
            n_anchor += 1
            assert w_turn.complete() and turn.complete()
        n_multi += bs > 1
    assert n_multi >= 20 and n_anchor >= 20


# ---- what stays refused, and the descriptor ------------------------------------------------------------------------------------------------------------------------
def test_a_cut_off_the_grid_is_refused_by_name():
    fb = _batch([(0, 600)], [(0, 320)], [False])
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="meta:turn_grid"):
        pfo.build_children(fb, 100)
    pfo._TURN_CUT["grid"] = 1                                                                # a backend with a state behind every row takes any cut
    assert pfo.build_children(_batch([(0, 600)], [(0, 320)], [False]), 100)


def test_a_kind_the_model_did_not_name_keeps_the_pass_sequential():
    fb = _batch([(0, 600)], [(0, 320)], [True])
    assert pfo.batch_refusal(fb) is None
    fb.pdflip_turn_tracks.need.add("something_new")
    assert pfo.batch_refusal(fb) == "field:pdflip_turn_tracks"
    pfo._TURN_CUT.pop("kinds")
    assert pfo.batch_refusal(_batch([(0, 600)], [(0, 320)], [True])) == "field:pdflip_turn_tracks"      # before q3: every Qwen pass with an anchor


def test_the_backend_and_the_model_register_themselves(monkeypatch):
    monkeypatch.setattr(pfo, "_TURN_CUT", {"backend": False, "off": None})
    assert not pfo.turn_cut_on()
    src = inspect.getsource(G.GDNAttnBackend.__init__)
    assert "note_turn_cut_backend(grid=_turn_grid(model_runner))" in src
    assert G._turn_grid(types.SimpleNamespace(server_args=types.SimpleNamespace(mamba_cache_chunk_size=128))) == 128
    assert G._turn_grid(types.SimpleNamespace()) == 64
    assert 'note_turn_cut_kinds("ple_conv", "ple_ngram")' in inspect.getsource(q.Qwen4ExpModel.__init__)
    assert "turn_whole(forward_batch)" in inspect.getsource(q.Qwen4ExpModel.forward)


def test_a_refusal_behind_the_cut_gives_the_pass_its_own_marks_back(monkeypatch):
    fb = _batch([(0, 600)], [(0, 320)], [True])
    t = fb.pdflip_turn_tracks
    t.done.add("gdn")
    pfo.build_children(fb, 192, track_chunk=GRID)
    t.done.add("ple_conv")
    t.wrote_whole("ple_ngram")
    assert not t.complete()                                                                  # the pieces did not run
    pfo.turn_whole(fb)
    assert t.complete()


# ---- mutants -------------------------------------------------------------------------------------------------------------------------------------------------------
def _differs(monkeypatch, t=256, cuts=(192,)):
    whole, _ = _run(monkeypatch, [(64, 600)], [(0, t)], [True], [])
    try:
        got, turn = _run(monkeypatch, [(64, 600)], [(0, t)], [True], list(cuts))
    except (IndexError, RuntimeError):
        return True
    return not turn.complete() or any(not torch.equal(whole[k][1:], got[k][1:]) for k in whole)


def test_mutant_the_state_behind_the_last_row_is_read_from_h(monkeypatch):
    assert not _differs(monkeypatch)                                                         # the anchor lies exactly at the cut: 64 + 192
    _mutate(monkeypatch, "_pdflip_turn_rows", "int(t) - int(p) == int(ext[r])", "False")
    assert _differs(monkeypatch)


def _mutate(monkeypatch, name, old, new):
    """The backend's method with ``old`` replaced by ``new`` in its source."""
    src = textwrap.dedent(inspect.getsource(getattr(G.GDNAttnBackend, name)))
    assert src.count(old) == 1, (name, old)
    ns = {}
    exec(compile("from __future__ import annotations\n" + src.replace(old, new).replace("super()", "super(GDNAttnBackend, self)"), name, "exec"), G.__dict__, ns)
    monkeypatch.setattr(G.GDNAttnBackend, name, ns[name])


def test_mutant_a_range_without_its_own_track_writes_no_turn_row(monkeypatch):
    assert not _differs(monkeypatch, t=128)                                                  # A holds the anchor, B the row's own track
    _mutate(monkeypatch, "init_forward_metadata", 'getattr(forward_batch, "pdflip_turn_tracks", None) is not None',
            "self.forward_metadata.has_mamba_track_mask and forward_batch.pdflip_turn_tracks is not None")
    assert _differs(monkeypatch, t=128)


def test_mutant_the_anchor_at_the_cut_goes_to_the_range_behind_it(monkeypatch):
    def cut(self, m):
        a, b = TurnTracks(1, self.need), TurnTracks(self.bs, self.need)
        for r, s, t, p, e in zip(self.rows, self.slots, self.targets, self.prefixes, self.ext_lens):
            (a.add(0, s, t, p, m) if t - p < m else b.add(0, s, t, p + m, e - m))
        a.piece = b.piece = True
        self.parts = (a, b)
        return a, b

    monkeypatch.setattr(TurnTracks, "cut", cut)
    assert _differs(monkeypatch)                                                             # its conv window lies in the rows of the range before


def test_mutant_the_whole_batchs_ngram_mark_is_not_counted(monkeypatch):
    monkeypatch.setattr(TurnTracks, "wrote_whole", lambda self, kind: self.done.add(kind))
    got, turn = _run(monkeypatch, [(64, 600)], [(0, 256)], [True], [192])
    assert not turn.complete() and insert_verdict((256, 30, turn, 64, 664)) == (False, "unmarked:ple_ngram")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
