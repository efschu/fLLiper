# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-PASS-SKETCH and debug_utils/formhp_pass_compare): a few numbers a row of every step of a prompt pass, and what the reader makes of them -- does a pass add up by itself, where do equal
passes part first. CPU only, one file, plain pytest.

The passes run through the server's own windows (host, two partners, their cold share: the rig of test_v100_pass_tally_1225; the short window: the one of test_formhp_graph_window_v1025) and, for the states,
through the small Qwen on the server's own runner."""
from __future__ import annotations

import os
import sys
import threading
import time
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

import formhp_wp11_kit as kit  # noqa: E402
from test_formhp_graph_window_v1025 import attach, world  # noqa: E402,F401
from test_v100_pass_tally_1225 import ROWS, rig, unexpected  # noqa: E402,F401

from flliper.srt import formhp_pass_sketch as S  # noqa: E402
from flliper.srt import formhp_pass_tally as T  # noqa: E402
from flliper.srt.debug_utils import formhp_pass_compare as C  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")


@pytest.fixture
def files(monkeypatch, tmp_path):
    """Every pass leaves its files -> a function that waits for so many of them and gives the passes."""
    folder = tmp_path / "pass-sketch"
    monkeypatch.setenv(S.ENV, "1")
    monkeypatch.setenv(T.ENV, "0")
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(S, "_home", lambda: str(folder))
    monkeypatch.setattr(S, "_STATE", {"files": 0})
    monkeypatch.setattr(T, "_STATE", {"thread": None, "said": set(), "silent": {}, "passes": 0, "windows": 0, "lookups": 0, "wrong": 0})
    monkeypatch.setattr(T, "_JOBS", T.queue.SimpleQueue())
    monkeypatch.setattr(T, "WAIT_S", 1.0)
    monkeypatch.setattr(T, "AGAIN_S", 1.0)
    T._HERE.p = T._HERE.batch = None

    def there():
        return len([f for f in os.listdir(folder) if f.endswith(".tly")] if folder.exists() else ())

    def got(n):
        until = time.time() + 20
        while there() < n and time.time() < until:
            time.sleep(0.01)
        assert there() >= n, f"{there()} files where {n} passes were run"
        return C.load(str(folder))

    got.folder = str(folder)
    yield got
    T._HERE.p = T._HERE.batch = None


def run(rig, rows=ROWS, like=0):
    """A pass over the same rows whenever ``like`` is the same."""
    for layer in range(kit.L):
        h = kit.make_h(like, layer, rows)
        ids, w = kit.make_route(like, layer, rows)
        rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))


# -- one pass ---------------------------------------------------------------------------------------------------------------------------
def test_a_pass_adds_up_card_by_card(rig, files):
    run(rig)
    (p,) = files(3)
    assert sorted(p.partners) == [1, 2] and p.rows == ROWS and p.layers == list(range(kit.L)) and not p.short and not p.failed
    assert [(step, at) for step in ("in", "mid", "shared", "out") for at in p.layers if p.sums(step, at) is None] == [], "a step nobody noted"
    assert C.adds_up(p) == []
    h, layer = kit.make_h(0, 1, ROWS), 1
    assert np.allclose(p.sums("in", layer), h.float().view(ROWS, 4, -1).sum(-1).numpy())
    ids, w = kit.make_route(0, layer, ROWS)
    want = kit.dense_reference(rig.W, layer, h, ids, w).float().view(ROWS, 4, -1).sum(-1).numpy()
    assert np.allclose(p.sums("out", layer), want, rtol=1e-2, atol=1e-2)
    assert any(p.sums("cold", at) is not None for at in p.layers)
    assert T._STATE["passes"] == 0 or T._STATE["wrong"] == 0                     # (the counts of the same pass are judged, too)


@pytest.mark.parametrize("kappa", [3.0, 0.005])
def test_a_pass_with_unexpected_experts_adds_up(rig, files, kappa):
    unexpected(rig, kappa)
    run(rig, like=1)
    p = files(6)[-1]
    name = "cpu.some_sums" if kappa == 3.0 else "rescued.sums"
    assert p.host["x"].get(name) and C.adds_up(p) == []


def test_a_pass_in_two_ranges_adds_up(rig, files):
    import test_formhp_pfovl_1026 as ov

    rows = 40
    ov.wavefront(rig, ov.make_toy(rig), ov.tokens(rows), rig.host.a_rows(rows))
    (p,) = files(3)
    assert p.rows == rows and C.adds_up(p) == []


def test_an_answer_that_changed_on_its_way_is_seen_in_one_pass(rig, files, capsys):
    ex = rig.ex[kit.P1]
    send = ex.send_partial

    def other(partial, round_no, layer, k, *a, **kw):
        if layer == 2 and k == 1:
            partial = partial.clone()
            partial[1] = 7.0
        return send(partial, round_no, layer, k, *a, **kw)

    ex.send_partial = other
    run(rig)
    (p,) = files(3)
    (line,) = C.adds_up(p)
    assert line.startswith("layer 2: the answers added are not those the partners sent: 1 rows, rows 9,")
    assert C.main([files.folder]) == 1 and "DOES NOT ADD UP" in capsys.readouterr().out


def test_rows_that_arrived_other_than_sent_are_seen_in_one_pass(rig, files):
    ex = rig.ex[kit.P2]
    take = ex.await_request

    def other(round_no, layer, k, *a, **kw):
        h, ids, w, n = take(round_no, layer, k, *a, **kw)
        if layer == 1 and k == 0:
            h = h.clone()
            h[3:5] = h[5:7] + 1.0
        return h, ids, w, n

    ex.await_request = other
    run(rig)
    (p,) = files(3)
    assert C.adds_up(p)[0].startswith("layer 1: rows arrived at rank 2 other than they were sent: 2 rows, rows 3-4,")


def test_a_card_without_a_file_is_what_is_left_over(rig, files):
    """What it gave is not known; rows that asked it for nothing have to come out all the same."""
    run(rig)
    (p,) = files(3)
    del p.partners[2]
    assert C.adds_up(p) == []
    mid = p.host["x"]["mid.sums"][1][0][1]
    asked = p.asked(2, 1)
    mid.setflags(write=True) if not mid.flags.writeable else None
    r = int(np.flatnonzero(~asked)[0])
    mid[r] += 5.0
    assert any("the answers added" in x and f"rows {r}," in x for x in C.adds_up(p))


# -- equal passes -------------------------------------------------------------------------------------------------------------------------
def wrong_once(rig, tier, layer, passes):
    """One expert of ``tier`` computed from other weights in the given passes over the rig. -> its number"""
    owner, name = (rig.host, "host_experts") if tier == TIER_HOST else (rig.peers[1], "experts")
    real = getattr(owner, name)
    tiers, slots, _ram = (t[layer].numpy() for t in rig.tmap.host_tables())
    ids, _w = kit.make_route(0, layer, ROWS)
    e = next(e for e in range(kit.E) if tiers[e] == tier and 2 <= int((ids == e).any(-1).sum()) <= ROWS - 3)

    def call(at, h, places, w):
        y = real(at, h, places, w)
        if at == layer and rig.host.round_no in passes:
            y = y + ((places == int(slots[e])) * w).sum(-1, keepdim=True) * 3.0 * y.abs().max()
        return y

    setattr(owner, name, call)
    return e


@pytest.mark.parametrize("tier", [TIER_HOST, TIER_PEER1])
def test_the_pass_with_a_wrong_expert_is_named_with_the_expert(rig, files, capsys, tier):
    e = wrong_once(rig, tier, 2, (3,))
    for _ in range(5):
        run(rig)
    passes = files(15)
    assert len(passes) == 5 and all(C.adds_up(p) == [] for p in passes)          # (nothing is missing, nothing changed on its way)
    (group,) = C.equal(passes)
    steps = C.first_steps(group, 8.0)
    assert [bool(s) for s in steps] == [False, False, False, True, False]
    ids, _w = kit.make_route(0, 2, ROWS)
    has = np.flatnonzero((ids == e).any(-1).numpy())
    assert (steps[3][0]["layer"], steps[3][0]["step"]) == (2, "out") and set(steps[3][0]["rows"]) <= set(has) and len(steps[3][0]["rows"]) >= 2
    C.report(passes, 8.0)
    said = capsys.readouterr().out
    assert f"expert {e}: tier {tier}, slot" in said and "first at" in said and said.count("no row off") == 4
    assert f"computed by {'own' if tier == TIER_HOST else 'r1.own'} ({len(steps[3][0]['rows'])} rows)" in said


def blank_once(rig, who, layer, rows, passes):
    """In the given passes the sum one card's own experts give has no number in ``rows`` of a layer (memory that nobody wrote, filled for a search)."""
    owner, name = (rig.host, "host_experts") if who == 0 else (rig.peers[who], "experts")
    real, piece = getattr(owner, name), {}

    def call(at, h, places, w):
        y = real(at, h, places, w)
        k = piece[(rig.host.round_no, at)] = piece.get((rig.host.round_no, at), -1) + 1
        if at == layer and rig.host.round_no in passes and k == 0:
            y = y.clone()
            y[list(rows)] = float("nan")
        return y

    setattr(owner, name, call)


@pytest.mark.parametrize("who,words", [(0, "the host's own experts"), (1, "rank 1's own experts")])
def test_the_first_sum_that_is_no_number_is_named_and_hides_nobody_else(rig, files, capsys, who, words):
    """Pass 3 is wrong as in the test above, pass 1 is no number from layer 1 on: both are found, each at its place."""
    e = wrong_once(rig, TIER_HOST, 2, (3,))
    blank_once(rig, who, 1, (2, 3), (1,))
    for _ in range(6):
        run(rig)
    passes = files(18)
    bad = [C.adds_up(p) for p in passes]
    assert [bool(b) for b in bad] == [False, True, False, False, False, False]
    assert bad[1] == [f"layer 1: no number: {words}: 2 rows, rows 2-3"], "where it begins, and not every sum it goes into"
    (group,) = C.equal(passes)
    assert C.measures(group).tolist() == [True, False, True, True, True, True]
    steps = C.first_steps(group, 8.0)
    assert [bool(s) for s in steps] == [False, True, False, True, False, False]
    assert (steps[1][0]["layer"], steps[1][0]["step"], steps[1][0]["rows"].tolist()) == (1, "out", [2, 3]) and np.isinf(steps[1][0]["far"])
    assert (steps[3][0]["layer"], steps[3][0]["step"]) == (2, "out")
    assert C.report(passes, 8.0) == 1
    said = capsys.readouterr().out
    assert "each one adds up by itself" not in said and "1 of them hold sums that are no numbers" in said and "no numbers among them" in said and f"expert {e}: tier {TIER_HOST}" in said


def test_with_every_pass_no_number_nothing_is_compared_and_each_is_named(rig, files, capsys):
    blank_once(rig, 0, 0, (1,), range(9))
    for _ in range(3):
        run(rig)
    assert C.main([(files(9), files.folder)[1]]) == 1
    said = capsys.readouterr().out
    assert said.count("layer 0: no number: the host's own experts: 1 rows, rows 1") == 3 and "too few to compare with" in said


def test_a_state_that_is_no_number_is_named_and_two_equal_ones_are_no_change():
    head = dict(rank=0, round=1, rows=2, t=0.0, rids=["a"])
    nan = np.array([[1.0, np.nan]])
    one = lambda s0, s1: C.Pass(dict(head=head, x={"in.sums": {0: [(0, np.ones((2, 4)))]}, "state0.conv0": {4: [(0, s0)]}, "state1.conv0": {4: [(0, s1)]}}), {})  # noqa: E731
    fine = np.array([[1.0, 2.0]])
    assert C.no_numbers(one(fine, fine)) == []
    assert C.no_numbers(one(nan, nan)) == ["the state the pass begins with is no number: conv0 of layer 4"]
    assert C.no_numbers(one(fine, nan)) == ["the state the pass leaves is no number: conv0 of layer 4"]
    s = lambda v: {("conv0", 4): v}  # noqa: E731
    assert C.far_states(s(nan), s(nan.copy()))[0][0] == 0.0 and C.far_states(s(nan), s(fine))[0][0] == C.far_states(s(fine), s(nan))[0][0] == float("inf")


def test_a_row_that_chose_other_experts_is_no_witness(rig, files, capsys):
    for k in range(4):
        for layer in range(kit.L):
            h = kit.make_h(0, layer, ROWS)
            ids, w = kit.make_route(0, layer, ROWS)
            if k == 1 and layer == 1:
                ids = ids.clone()
                ids[4] = torch.tensor([x for x in range(kit.E) if x not in ids[4].tolist()][:kit.K], dtype=ids.dtype)
            rig.host.moe_forward(layer, h, ids, w, shared_out=kit.shared_out(rig.W, h))
    C.report(files(12), 8.0)
    said = capsys.readouterr().out
    assert "1 of them chose other experts than the same row" in said and "have expert" not in said


def test_passes_over_other_rows_are_not_compared(rig, files):
    for like in (0, 0, 1, 0, 1):
        run(rig, like=like)
    assert sorted(len(g) for g in C.equal(files(15))) == [2, 3]


# -- a piece no longer than a decode round -------------------------------------------------------------------------------------------------
def test_a_short_piece_is_seen_on_the_host(world, files, capsys):  # noqa: F811
    w = world()
    graph, _be = attach(w)
    real, rows = w.host.host_experts, 3

    def once():
        for layer in range(kit.L):
            h = kit.make_h(0, layer, rows)
            ids, wt = kit.make_route(0, layer, rows)
            graph.moe_forward(layer, h, ids, wt, shared_out=kit.shared_out(w.W, h))

    for k in range(4):
        w.host.host_experts = (lambda at, *a: real(at, *a) * (3.0 if at == 1 else 1.0)) if k == 2 else real
        once()
    passes = files(4)
    assert len(passes) == 4 and all(p.short and not p.partners and not p.failed for p in passes)
    assert {"in.sums", "own.sums", "mid.sums", "out.sums", "want.tally,own.tally,door.tally".split(",")[0]} - {"want.tally"} <= set(passes[0].host["x"])
    seen = []
    for layer in range(kit.L):                                                  # the processor's part is what comes on top of the partners' answers (the result is rounded to BF16)
        out, ids = passes[0].sums("out", layer), kit.make_route(0, layer, rows)[0].numpy()
        cold = (w.host.tier_map.host_tables()[0][layer].numpy()[ids] == TIER_CPU).any(-1)
        assert ((C.size(out - passes[0].sums("mid", layer)) > 0.02 * C.size(out)) == cold).all(), layer
        seen += cold.tolist()
    assert any(seen) and not all(seen)
    steps = C.first_steps(passes, 8.0)
    assert [bool(s) for s in steps] == [False, False, True, False] and (steps[2][0]["layer"], steps[2][0]["step"]) == (1, "out")
    assert C.report(passes, 8.0) == 0 and "a short piece" in capsys.readouterr().out
    through = threading.Event()                                                # (the thread behind the passes has finished with all four)
    T._JOBS.put((types.SimpleNamespace(done=through.set, blocks=[], round=-1), None))
    assert through.wait(20)
    assert T._STATE["passes"] == 0 and not T._STATE["silent"], "the partners count nothing in a short piece: there is nothing for the host to judge or to wait for"


def test_a_row_that_went_off_is_named_where_it_began(monkeypatch):
    """What a layer gets counts as well as what it gives: row 2 of the second pass is off from the input of layer 1 on (what lies between two layers' experts), row 0 of the third from the output of layer 2 on. Each is
    named once, at its first step, though it stays off."""
    g = np.random.default_rng(3)
    same = {(step, layer): g.standard_normal((4, 16)) for layer in range(4) for step in ("in", "out")}
    order = [(step, layer) for layer in range(4) for step in ("in", "out")]

    def one(row=None, begin=None):
        x = {at: v.copy() for at, v in same.items()}
        for at in order[order.index(begin):] if begin else ():
            x[at][row] += 5.0
        return types.SimpleNamespace(rows=4, layers=[0, 1, 2, 3], sums=lambda step, layer: x[step, layer])

    monkeypatch.setattr(C, "measures", lambda group: np.ones(len(group), bool))
    steps = C.first_steps([one(), one(2, ("in", 1)), one(0, ("out", 2)), one(), one()], 8.0)
    assert [[(s["step"], s["layer"], s["rows"].tolist()) for s in of] for of in steps] == [[], [("in", 1, [2])], [("out", 2, [0])], [], []]


# -- the states ----------------------------------------------------------------------------------------------------------------------------
def test_the_states_a_pass_begins_with_and_leaves(monkeypatch, files):
    """The small Qwen on the server's own runner: a prompt, then a longer one behind it out of the tree. The runner tells whose pass it is and what lies in the request's slot."""
    from test_qwen_conversation_1224 import TEXT, Talk

    told = []
    real = S.batch
    monkeypatch.setattr(S, "batch", lambda runner, fb: (real(runner, fb), told.append(getattr(T._HERE, "batch", None))))
    talk = Talk(monkeypatch)
    first = talk.ask("a", TEXT[:128], "pass")
    at = next((x for x in told if x is not None), None)
    assert at is not None, "the runner tells nobody whose pass it is"
    assert at["head"] == dict(rids=["a"], prefix_lens=[0], extend_lens=[128])
    kinds = {name for name, _layer, _x in at["states"]}
    assert {"conv0", "recurrent", "side0"} <= kinds and all(float(x.abs().max()) == 0 for _n, _l, x in at["states"])           # (a fresh slot)
    left = {(n, layer): x for n, layer, x in S.state_sums(at["pool"], at["slots"])}
    assert first.cached == 0 and float(left[("recurrent", 0)].abs().max()) > 0
    told.clear()
    monkeypatch.setenv(S.ENV, "0")
    talk.ask("b", TEXT[1:100], "pass")
    assert told and all(x is None for x in told)


def fake(states, slots):
    cache = types.SimpleNamespace(conv=[states[:, :, :64]], temporal=states)
    pool = types.SimpleNamespace(mamba_pool=types.SimpleNamespace(mamba_cache=cache, _slot_siblings=(types.SimpleNamespace(conv_state=states[:1, :, :70]), types.SimpleNamespace(context=slots))),
                                 translate_mamba_indices=lambda x: x, get_mamba_indices=lambda x: slots[x])
    mode = types.SimpleNamespace(is_plain_prefill=lambda: True)
    return types.SimpleNamespace(req_to_token_pool=pool), lambda rid, before: types.SimpleNamespace(forward_mode=mode, input_ids=torch.zeros(ROWS), rids=[rid], extend_prefix_lens_cpu=torch.tensor([before]), extend_seq_lens_cpu=[ROWS],
                                                                                                    req_pool_indices=torch.tensor([2]))


def test_a_state_that_changed_between_two_pieces_is_named(rig, files, capsys):
    states = torch.randn(3, 5, 256)                                             # layers, slots, numbers
    runner, fb = fake(states, torch.tensor([0, 0, 4]))
    for k, rid in enumerate(("x", "y", "z", "u")):
        states[:, 4] = 0.0
        for piece in (0, ROWS):
            S.batch(runner, fb(rid, piece))
            states[:, 4] += torch.arange(256.0) + piece                         # (what the pass makes of it)
            run(rig, like=piece)
            if rid == "z" and piece == 0:
                states[1, 4, 7] += 5e4
    passes = files(24)
    assert [p.rids for p in passes[:3]] == [["x"], ["x"], ["y"]] and passes[1].prefix == [ROWS]
    assert C.report(passes, 8.0) == 1
    said = capsys.readouterr().out
    assert "THE STATE CHANGED BETWEEN TWO PIECES z:" in said and "recurrent of layer 1" in said
    assert "begins with another state: " in said and said.count("leaves another state") == 1


def test_what_a_pass_leaves_in_its_requests_slots_is_kept_behind_it(files, monkeypatch):
    """The states are read twice: as they are when the pass begins, and again when its last window is done -- by then the slots hold what the pass has made of them."""
    states, end = torch.randn(3, 5, 256), []
    runner, fb = fake(states, torch.tensor([0, 0, 4]))
    before = states.clone()
    S.batch(runner, fb("x", 0))
    p = T.window(True, 0, 0, 0, ROWS, 2)
    states[:, 4] += torch.arange(256.0)
    states[:, 0] = 7.0                                                          # (another request's slot)
    monkeypatch.setattr(T.Pass, "end", lambda self: end.append(self))
    p.end()
    kept = {(name, layer): x for name, layer, _c, x in T._entries(p)}
    for layer in range(3):
        for name, whole in (("state0.recurrent", before), ("state1.recurrent", states)):
            assert np.allclose(np.asarray(kept[name, layer]), whole[layer, 4].view(1, 64, 4).sum(-1).numpy(), rtol=1e-5, atol=1e-4), (name, layer)
    assert end == [p] and T._HERE.batch is None and not p.failed


def test_a_decode_rounds_batch_is_no_passs(files):
    """A round of the decode, or a pass of fewer rows than asked for: the next sketch knows of no requests, and not of those of the pass before either."""
    runner, fb = fake(torch.randn(3, 5, 256), torch.tensor([0, 0, 4]))
    S.batch(runner, fb("x", 0))
    assert T._HERE.batch is not None
    round_ = fb("y", 0)
    round_.forward_mode = types.SimpleNamespace(is_plain_prefill=lambda: False)
    S.batch(runner, round_)
    assert T._HERE.batch is None


# -- a part in several calls -----------------------------------------------------------------------------------------------------------------
def test_a_part_that_computes_in_several_calls_adds_up_and_ends_with_its_window(files):
    """The cold experts of a window come in batches, each over the rows (or a stretch of them) that need one of it: a row's sums are those of all its calls. And a window that was never closed leaves nothing
    to the next one."""
    g = torch.Generator().manual_seed(3)
    h, ids, w, out = torch.randn(8, 16, generator=g), torch.zeros((8, 2), dtype=torch.int32), torch.ones(8, 2), torch.randn(8, 16, generator=g)
    y = [torch.randn(n, 16, generator=g) for n in (8, 5, 4)]
    p = T.window(False, 1, 0, 0, 8, 2)
    p.open(0, 0, h, ids, w)
    p.part("cold", None, ids, w, y[0])
    p.part("cold", h[2:7], ids[2:7], w[2:7], y[1])
    p.part("cold", h[4:], ids[4:], w[4:], y[2])
    p.shut(out)
    p.open(1, 0, h, ids, w)
    p.part("cold", None, ids, w, y[0])                                          # (this one is not closed)
    p.open(2, 0, h, ids, w)
    p.part("own", None, ids, w, y[0])
    p.shut(out)
    kept = {(name, layer): x for name, layer, _c, x in T._entries(p)}
    want = y[0].clone()
    want[2:7] += y[1]
    want[4:] += y[2]
    assert not p.failed and np.allclose(np.asarray(kept["cold.sums", 0]), S.quarters(want).numpy(), atol=1e-5)
    assert ("own.sums", 2) in kept and ("cold.sums", 2) not in kept and ("cold.sums", 1) not in kept


# -- the sparse layers' choice --------------------------------------------------------------------------------------------------------------
def test_the_blocks_a_row_chose_count_the_same_in_any_order(files):
    from flliper.srt.layers.attention.qsa.qsa_indexer import QSAIndexer

    p = T.window(True, 0, 0, 0, ROWS, 2)
    a = torch.tensor([[5, 9, 700, -1], [1, 2, 3, 4]])
    p.chosen(3, a)
    p.chosen(7, a[:, [2, 0, 3, 1]])
    p.chosen(11, torch.tensor([[5, 9, 701, -1], [1, 2, 3, 4]]))
    kept = {layer: x for name, layer, _c, x in T._entries(p) if name == "set"}
    assert (kept[3] == kept[7]).all() and kept[3][0] != kept[11][0] and kept[3][1] == kept[11][1]
    g = torch.Generator().manual_seed(1)
    me = types.SimpleNamespace(token_topk=2048, compress_ratio=4, block_topk=512, layer_id=15)
    q, k = torch.randn(3, 4, 16, generator=g), torch.randn(20, 1, 16, generator=g)
    out = QSAIndexer.select_prefill_tokens(me, q, k, torch.zeros(3, dtype=torch.int32), torch.tensor([20, 7, 0], dtype=torch.int32), torch.tensor([81, 30, 1]), torch.tensor([84, 84, 84]))
    assert out.shape == (3, 2051) and not p.failed
    chosen = [x for name, layer, _c, x in T._entries(p) if name == "set" and layer == 15]
    table = S.halves(torch.device("cpu"))
    assert len(chosen) == 1 and chosen[0].tolist() == [int(table[1:21].sum()), int(table[1:8].sum()), 0]


def test_passes_of_fewer_rows_and_more_files_than_asked_for(files, monkeypatch, caplog):
    monkeypatch.setenv(S.ENV, "100")
    assert T.window(True, 0, 0, 0, 99, 1) is None
    assert isinstance(T.window(True, 0, 1, 0, 100, 1), S.Sketch) and isinstance(T.window(False, 1, 2, 0, 8, 2), S.Sketch)       # (of several pieces: always, a partner does not know the rows)
    monkeypatch.setenv(S.FILES_ENV, "2")
    with caplog.at_level("WARNING"):
        assert T.window(True, 0, 3, 0, 100, 1) is None
    assert any("asks for no more" in r.getMessage() for r in caplog.records)
    monkeypatch.setenv(T.ENV, "1")
    assert type(T.window(True, 0, 4, 0, 100, 1)) is T.Pass                      # (counted all the same)
    assert T.window(True, 0, 5, 0, 3, 1, short=True) is None


def test_the_switches_are_live():
    from flliper.srt import formhp_pf2b_switches as W

    assert S.ENV in W.NAMES and S.FILES_ENV in W.NAMES


def test_the_reader_stands_alone():
    """It runs where neither torch nor the server is: nothing of either is imported."""
    import subprocess

    code = f"import runpy, sys; runpy.run_path({C.__file__!r}); assert 'torch' not in sys.modules and 'flliper' not in sys.modules"
    subprocess.run([sys.executable, "-I", "-c", code], check=True)
    assert C.MAGIC == T.MAGIC
