# SPDX-License-Identifier: Apache-2.0
"""v100-1225 (FORMHP-PASS-TALLY): a prompt pass counts who computed which expert of which row, and says so where a lookup was computed not once. CPU only, one file, plain pytest.

The pass runs through the server's own window: the host's runtime, two partners in threads of their own with their cold share, the exchange between them (the rig of test_formhp_worker_forward_wp11). The
faults are put where they would happen: into what an experts' kernel is handed."""
from __future__ import annotations

import os
import sys
import types
import weakref

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(__file__))

from test_v100_round_tally_1225 import lib  # noqa: E402, F401  (the exchange library's own source, for the processor)

from flliper.srt import formhp_pass_tally as T  # noqa: E402
from flliper.srt import formhp_worker_forward as fw  # noqa: E402
from flliper.srt import formhp_wrong_sum as WS  # noqa: E402
from flliper.srt.formhp_placement import TIER_CPU, TIER_HOST, TIER_PEER1, TIER_PEER2  # noqa: E402
from flliper.srt.layers.moe import formhp_peer_cold as PC  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=40, suite="base-a-test-cpu")

ROWS = 12


@pytest.fixture(params=["calls", "kernel"])
def counted(monkeypatch, tmp_path, request):
    """Every pass is counted; the host's verdicts are collected as they are made -> a function that waits for the next one: (pass, wrong rows, figures). Both ways to count a window: some calls from Python,
    the exchange library's kernel (its own source, on the processor)."""
    monkeypatch.setattr(T._rt, "_LIB", None)
    if request.param == "kernel":
        T._rt.remember(request.getfixturevalue("lib"))
        monkeypatch.setattr(T, "KERNEL_THREADS", 3)
        real, by = T.Pass._by_kernel, []
        monkeypatch.setattr(T.Pass, "_by_kernel", lambda self, win: (by.append(real(self, win) or not win.rows), by[-1] and bool(win.rows))[1])
    monkeypatch.setenv(T.ENV, "1")
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
    monkeypatch.setattr(T, "WAIT_S", 3.0)
    monkeypatch.setattr(T, "AGAIN_S", 3.0)
    monkeypatch.setattr(T, "_STATE", {"thread": None, "said": set(), "silent": {}, "passes": 0, "windows": 0, "lookups": 0, "wrong": 0})
    monkeypatch.setattr(T, "_JOBS", T.queue.SimpleQueue())
    seen, judge = T.queue.SimpleQueue(), T._look

    def look(p):
        p.names = {name for name, *_ in T.apart(T._entries(p))}                 # (its memory goes to the next pass afterwards)
        real = T.verdict
        got = []
        monkeypatch.setattr(T, "verdict", lambda p_, files: got.append(real(p_, files)) or got[0])
        try:
            judge(p)
        finally:
            monkeypatch.setattr(T, "verdict", real)
        seen.put((p, *(got[0] if got else (None, None))))

    def verdict():
        try:
            return seen.get(timeout=20.0)
        except T.queue.Empty:
            raise AssertionError("the pass was not judged") from None

    monkeypatch.setattr(T, "_look", look)
    yield verdict
    WS.reset_for_tests()                                                        # (a wrong sum holds the disk until a scheduler takes it up: there is none here)
    T._HERE.p = None
    if request.param == "kernel":
        assert T._STATE["windows"] == 0 or by, "nobody asked the kernel"
        assert all(by), "a window was not counted by the kernel"


class Cold:
    """The host's cold stream: the reference partial of the CPU arena, through ``tier_fn`` as GpuStreamColdWave calls it. ``also``: rows it streams although they are not its own."""

    stream_all_min = 1 << 30

    def __init__(self, rig, n_rows):
        self.arenas = {layer: [types.SimpleNamespace(sg=1.0, su=1.0, sd=1.0) for _ in range(n_rows)] for layer in range(4)}
        self.tier_fn = lambda layer, h, slots, w: fw.reference_masked_partial(rig.arenas[TIER_CPU].apply, layer, h, slots, w)
        self.stats, self.also = {"experts": 0, "bytes": 0}, ()

    def __call__(self, layer, h, slots, w, rows=None):
        if rows is not None:
            slots, w = PC.restrict_slots(slots, w, sorted({*rows, *self.also}), len(self.arenas[layer]))
        out = torch.zeros((h.shape[0], h.shape[1]), dtype=torch.float32)
        for a in range(0, h.shape[0], 8):                                       # (a call a sub-chunk, slices of the window's rows)
            out[a:a + 8] += self.tier_fn(layer, h[a:a + 8], slots[a:a + 8], w[a:a + 8])
        return out

    def take_times(self):
        return {"cold_h2d": 0.0, "cold_convert": 0.0, "cold_compute": 0.0}


@pytest.fixture
def rig():
    """Host and two partners; the experts in host RAM are split over all three."""
    import formhp_wp11_kit as kit
    import test_formhp_worker_forward_wp11 as wp11

    r = wp11.Rig()
    n = kit.COUNTS[TIER_CPU]
    r.host.cold_stream = Cold(r, n)
    board = PC.create_local({"layers": kit.L, "rows": n, "gu_shape": (1,), "down_shape": (1,), "size": 4 << 20, "expert_bytes": 128})
    board.offs[:], board.rows[:] = 0, n
    board.header[3] = 1
    r.host.peer_cold = PC.HostPeerCold(board, layers=kit.L, stream_all_min=1 << 30)
    r.host.peer_cold.stream_all_host_only = False
    r.host.prefillclock.emit = lambda line: None
    for rank, peer in r.peers.items():
        call = types.SimpleNamespace(tier_fn=lambda layer, h, slots, w: fw.reference_masked_partial(r.arenas[TIER_CPU].apply, layer, h, slots, w))

        def stager(layer, rows, call=call):
            return (lambda h, slots, w: call.tier_fn(layer, h, *PC.restrict_slots(slots, w, rows, n))), len(rows), len(rows) << 20

        peer.cold = PC.PeerColdExecutor(board, rank - 1, device="cpu", wave=8, stager=stager, rank=rank, emit=lambda line: None, deadline_s=5.0)
        peer.cold._stream = call
    yield r
    r.stop.set()
    for t in r.threads:
        t.join(10.0)


def lookups(kit):
    return ROWS * kit.K * kit.L


# -- one row ---------------------------------------------------------------------------------------------------------------------
def test_a_row_says_which_of_its_lookups_were_computed_and_their_weight():
    slots = torch.tensor([[4, -1, 0], [-1, -1, -1], [2, 2, 2]])
    w = torch.tensor([[0.5, 0.25, 0.125], [0.5, 0.25, 0.25], [0.5, 0.25, 0.25]])
    t = T.tally(slots, w)
    assert t.dtype == torch.float64
    assert [T.digits(float(x), 3) for x in t] == [[1, 0, 1], [0, 0, 0], [1, 1, 1]]
    assert (t % 4.0).tolist() == [0.625, 0.0, 1.0]
    twice = T.tally(slots[:1], w[:1]) + T.tally(torch.tensor([[-1, -1, 7]]), w[:1])
    assert T.digits(float(twice[0]), 3) == [1, 0, 2] and float(twice[0]) % 4.0 == 0.75


def test_ten_lookups_with_weights_of_every_size_keep_their_digits():
    w = torch.rand(500, 10)
    w = w / w.sum(-1, keepdim=True)
    slots = torch.where(torch.rand(500, 10) < 0.7, 3, -1)
    t = T.tally(slots, w)
    assert [T.digits(float(x), 10) for x in t] == (slots >= 0).int().tolist()
    assert torch.allclose(t % 4.0, (w.double() * (slots >= 0)).sum(-1), atol=1e-9)


# -- the server's own window --------------------------------------------------------------------------------------------------------
def test_a_pass_over_three_cards_comes_out_at_one_computation_a_lookup(rig, counted, caplog):
    import formhp_wp11_kit as kit

    with caplog.at_level("INFO"):
        rig.forward(ROWS)                                                       # (the rig itself holds the result against the dense reference)
        p, wrong, n = counted()
    assert not p.failed and wrong == [] and n == dict(windows=kit.L, lookups=lookups(kit), taken=[])
    assert p.names == {"want.tally", "ids", "own.tally", "cold.tally"}
    said = [r.getMessage() for r in caplog.records if T.MARK in r.getMessage()]
    assert len(said) == 1 and "every lookup computed once" in said[0] and "not counted: nobody" in said[0]
    rig.forward(3)                                                              # a decode round is not looked at
    rig.forward(ROWS)
    p2, wrong, _n = counted()
    assert p2.round == p.round + 2 and wrong == []
    assert os.listdir(os.path.join(os.environ["FLLIPER_FORMHP_SHM_DIR"], "formhp-pass-tally")) == []


def faulty(experts, layer, row, lookup, value):
    """The experts' call, once handed another place for one lookup of one row of one layer (in place, as a wrong table would)."""
    left = [1]

    def call(at, h, slots, w):
        if at == layer and left:
            left.pop()
            slots[row, lookup] = value
        return experts(at, h, slots, w)
    return call


@pytest.mark.parametrize("tier", [TIER_HOST, TIER_PEER1, TIER_PEER2])
def test_a_lookup_nobody_computed_is_named_with_its_expert_and_its_place(rig, counted, caplog, tier):
    import formhp_wp11_kit as kit

    layer = 2
    ids, _w = kit.make_route(rig.host.round_no, layer, ROWS)
    where = rig.tmap.host_tables()[0][layer].numpy()
    row, lookup = next((r, j) for r in range(8) for j in range(kit.K) if where[int(ids[r, j])] == tier)
    owner = rig.host if tier == TIER_HOST else rig.peers[1 if tier == TIER_PEER1 else 2]
    name = "host_experts" if tier == TIER_HOST else "experts"
    setattr(owner, name, faulty(getattr(owner, name), layer, row, lookup, -1))
    with caplog.at_level("ERROR"):
        rig.forward(ROWS, check=False)
        _p, wrong, _n = counted()
    assert [(x["layer"], x["row"]) for x in wrong] == [(layer, row)]
    got, need = T.digits(wrong[0]["total"], kit.K), T.digits(wrong[0]["need"], kit.K)
    assert [a - b for a, b in zip(need, got)] == [int(j == lookup) for j in range(kit.K)]
    (line,) = [r.getMessage() for r in caplog.records if r.levelname == "ERROR"]
    expert = int(ids[row, lookup])
    slot = int(rig.tmap.host_tables()[1][layer][expert])
    assert f"layer={layer} row={row} counted={kit.K - 1} expected={kit.K}" in line
    assert f"lookup {lookup} (expert {expert}, tier {tier} slot {slot}" in line and "0 times" in line
    assert "own=" in line and "r1.own=" in line and "r2.own=" in line


def test_a_cold_expert_two_cards_computed_is_counted_twice(rig, counted):
    import formhp_wp11_kit as kit

    rig.host.cold_stream.also = range(kit.COUNTS[TIER_CPU])                     # the host streams the partners' rows, too
    rig.forward(ROWS, check=False)
    _p, wrong, _n = counted()
    split = rig.host.peer_cold.last
    theirs = {layer: {r for card, rows in split[layer].items() if card != PC.CARD_HOST for r in rows} if split[layer][PC.CARD_HOST] else set() for layer in range(kit.L)}       # (a layer without a row
    # of the host's own is not streamed at all)
    assert any(theirs.values())
    cpu_row = rig.tmap.host_tables()[2]
    for layer in range(kit.L):
        ids, _w = kit.make_route(0, layer, ROWS)
        bad = {r for r in range(ROWS) if any(int(cpu_row[layer][int(e)]) in theirs[layer] and rig.tmap.host_tables()[0][layer][int(e)] == TIER_CPU for e in ids[r])}
        assert {x["row"] for x in wrong if x["layer"] == layer} == bad
    assert all(max(T.digits(x["total"], kit.K)) == 2 for x in wrong)


def test_a_weight_that_changed_on_its_way_is_seen(rig, counted):
    import formhp_wp11_kit as kit

    own = rig.peers[1].experts

    def call(layer, h, slots, w):
        if layer == 1:
            w[0] *= 1.01
        return own(layer, h, slots, w)

    rig.peers[1].experts = call
    ids, _w = kit.make_route(rig.host.round_no, 1, ROWS)
    has = any(int(rig.tmap.host_tables()[0][1][int(e)]) == TIER_PEER1 for e in ids[0])
    rig.forward(ROWS, check=False)
    _p, wrong, _n = counted()
    rows = {x["row"] for x in wrong}
    assert all(x["layer"] == 1 and x["total"] == np.floor(x["need"] / 4) * 4 for x in wrong)
    assert (0 in rows) == has and rows <= {0, 8} and rows


def test_a_partner_without_counts_is_named_and_the_others_are_still_judged(rig, counted, monkeypatch, caplog):
    import formhp_wp11_kit as kit

    real = T.window
    monkeypatch.setattr(T, "window", lambda host, rank, *a: None if rank == 2 else real(host, rank, *a))       # (it runs from a recorded body)
    monkeypatch.setattr(T, "WAIT_S", 0.2)
    with caplog.at_level("INFO"):
        rig.forward(ROWS)
        _p, wrong, n = counted()
    assert n["taken"] == [2] and wrong == []                                    # (its own experts and its share of the cold ones)
    assert any(rig.host.peer_cold.last[layer].get(2) for layer in range(kit.L))
    said = [r.getMessage() for r in caplog.records if "every lookup computed once" in r.getMessage()]
    assert len(said) == 1 and "not counted: rank 2" in said[0]
    own = rig.host.host_experts
    ids, _w = kit.make_route(rig.host.round_no, 3, ROWS)
    where = rig.tmap.host_tables()[0][3].numpy()
    row, lookup = next((r, j) for r in range(8) for j in range(kit.K) if where[int(ids[r, j])] == TIER_HOST)
    rig.host.host_experts = faulty(own, 3, row, lookup, -1)
    assert T._STATE["silent"] == {(1, ROWS.bit_length()): 0, (2, ROWS.bit_length()): 1}
    monkeypatch.setattr(T, "WAIT_S", 60.0)                                      # (it is not waited for again)
    rig.forward(ROWS, check=False)
    _p, wrong, _n = counted()
    assert any(x["layer"] == 3 and x["row"] == row and T.digits(x["total"], kit.K)[lookup] == 0 for x in wrong)


class Late:
    """The host's look at one pass after the other, on a clock of its own. ``comes``: (rank, rows) -> so many seconds behind the host's this card lays its counts down, None = it serves such a pass recorded."""

    def __init__(self, mp, tmp_path, comes, peers=(1, 2, 3, 4)):
        self.now, self.comes, self.peers, self.due, self.round, self.judged = 0.0, comes, peers, [], 0, []
        mp.setenv("FLLIPER_FORMHP_SHM_DIR", str(tmp_path))
        mp.setattr(T, "_STATE", {"thread": None, "said": set(), "silent": {}, "passes": 0, "windows": 0, "lookups": 0, "wrong": 0})
        mp.setattr(T, "time", types.SimpleNamespace(time=lambda: 1.8e9 + self.now, perf_counter=lambda: self.now, sleep=self.sleep))
        mp.setattr(T, "verdict", lambda p, files: (self.judged.append(sorted(files)) or [], {"windows": 1, "lookups": 1, "taken": []}))

    def sleep(self, seconds):
        self.now += seconds
        for t, name, p in [x for x in self.due if x[0] <= self.now]:
            self.due.remove((t, name, p))
            path = os.path.join(T._folder(), name)
            os.makedirs(T._folder(), exist_ok=True)
            T.write(path, p)
            os.utime(path, (1.8e9 + t,) * 2)

    def looks(self, rows, pause=0.5):
        """-> (the seconds the host stood for this pass, the cards whose counts it had)"""
        self.round += 1
        p = T.Pass(True, 0, self.round, rows, 1)
        p.peers = self.peers
        for rank in self.peers:
            if (after := self.comes(rank, rows)) is not None:
                self.due.append((self.now + after, f"{self.round:08d}_r{rank}", T.Pass(False, rank, self.round, rows, 1)))
        self.sleep(0.0)
        t0 = self.now
        T._look(p)
        stood = self.now - t0
        self.sleep(pause)
        return stood, self.judged[-1]


def test_nobody_waits_for_counts_that_never_come(monkeypatch, tmp_path):
    """The partner cards count the wide passes of a prompt and serve the narrow ones recorded. The disk takes nothing before a pass has been judged. RED before: each narrow pass behind a wide one stood 5 s for each card, one after the
    other, and one narrow pass in 64 did as well."""
    x = Late(monkeypatch, tmp_path, lambda rank, rows: 0.03 if rows > 4096 else None)
    assert x.looks(1452)[0] == pytest.approx(T.WAIT_S, abs=0.02), "the first pass of a start, for all of them at once"
    first = [x.looks(rows) for rows in (16384, 1452)]
    assert first[0][0] < 0.05 and first[0][1] == [1, 2, 3, 4] and first[1][0] < 0.07 and first[1][1] == []
    assert x.looks(90)[0] == pytest.approx(T.AGAIN_S, abs=0.02), "the first one of this width"
    stood = [x.looks(rows) for _ in range(50) for rows in (14408, 1452, 90, 1126)]
    assert max(s for s, _files in stood) < 0.07 and [len(files) for _s, files in stood] == [4, 0, 0, 0] * 50


def test_a_card_that_begins_to_count_is_waited_for_again(monkeypatch, tmp_path):
    """Its counts come later than the host looks for one that laid down none. They lie there at the next look. MUTANT: nobody looks whose they are."""
    late = {}
    x = Late(monkeypatch, tmp_path, lambda rank, rows: late.get(rank), peers=(1, 2))
    for _ in range(3):
        x.looks(1452)
    late[2] = 0.2
    assert x.looks(1452) == (pytest.approx(T.SILENT_S, abs=0.01), [])
    stood, files = x.looks(1452)
    assert files == [2] and 0.19 < stood < 0.3 and x.looks(1452)[1] == [2] and os.listdir(T._folder()) == [] and T._STATE["late"] == 1


def test_counts_another_start_left_behind_are_not_taken(rig, counted, tmp_path):
    """The rounds of a new start have the numbers of the old one's; what a server that is gone left in the shared folder is not this pass's."""
    import time

    home = tmp_path / "formhp-pass-tally"
    home.mkdir()
    old = T.Pass(False, 1, rig.host.round_no, ROWS, 2)
    old.head["t"] -= 3600.0
    for name in (f"{rig.host.round_no:08d}_r1", "00000099_r2"):
        T.write(str(home / name), old)
        os.utime(home / name, (time.time() - 3600.0,) * 2)
    real, own = T.Pass.done, []
    try:
        T.Pass.done = lambda p: (own.append(p), time.sleep(0.2), real(p))       # (the host is there first, the old file with it)
        rig.forward(ROWS)
        p, wrong, n = counted()
    finally:
        T.Pass.done = real
    assert not p.failed and wrong == [] and n["taken"] == [] and os.listdir(home) == []


def test_every_nth_round_and_none_at_all(rig, counted, monkeypatch):
    monkeypatch.setenv(T.ENV, "3")
    rounds = []
    for _ in range(6):
        if rig.host.round_no % 3 == 0:
            rounds.append(rig.host.round_no)
        rig.forward(ROWS)
    assert [counted()[0].round for _ in rounds] == rounds and len(rounds) == 2
    for off in ("0", "off", "no"):
        monkeypatch.setenv(T.ENV, off)
        assert T.window(True, 0, 0, 0, ROWS, 2) is None
    monkeypatch.delenv(T.ENV)                                                   # (it runs unless somebody turned it off)
    assert T.window(True, 0, 7, 0, ROWS, 2) is not None
    T._HERE.p = None
    monkeypatch.setenv("FLLIPER_FORMHP_SHM_DIR", "")
    assert T.window(True, 0, 0, 0, ROWS, 2) is None


def test_an_error_in_here_ends_the_count_and_not_the_pass(rig, counted, monkeypatch, caplog):
    monkeypatch.setattr(T, "tally", lambda slots, w: (_ for _ in ()).throw(RuntimeError("no memory")))
    if T.KERNEL_THREADS:
        monkeypatch.setattr(T.Pass, "_by_kernel", lambda self, win: (_ for _ in ()).throw(RuntimeError("no memory")))
    with caplog.at_level("WARNING"):
        try:
            rig.forward(ROWS)                                                   # still the reference's result
        except RuntimeError as exc:
            raise AssertionError(f"the pass ended with the count's error: {exc}") from exc
        p, wrong, _n = counted()
    assert wrong is None and "no memory" in p.failed
    assert any("not judged" in r.getMessage() and "no memory" in r.getMessage() for r in caplog.records)


def test_nothing_is_counted_while_a_graph_is_recorded(rig, counted, monkeypatch):
    monkeypatch.setattr(T, "recording", lambda: True)
    rig.forward(ROWS)
    assert T.now() is None and T._STATE["thread"] is None
    monkeypatch.setattr(T, "recording", lambda: False)
    with torch.inference_mode():                                                # (as the server runs it: the memory of one pass is the next one's)
        rig.forward(ROWS)
        rig.forward(ROWS)
    for _ in range(2):
        p, wrong, _n = counted()
        assert not p.failed and wrong == []


def test_a_pass_that_ended_in_the_middle_is_not_judged(counted):
    h = torch.zeros(ROWS, 16)
    ids, w = torch.zeros(ROWS, 3, dtype=torch.int32), torch.ones(ROWS, 3)
    first = T.window(True, 0, 5, 0, ROWS, 2)
    first.open(0, 0, h, ids, w)
    assert T.window(True, 0, 5, 1, ROWS, 2) is first and T.window(True, 0, 6, 1, ROWS, 2) is None
    second = T.window(True, 0, 6, 0, ROWS, 2)
    assert second is not first and T.now() is second
    p, wrong, _n = counted()
    assert p is first and wrong is None and "before its last window" in p.failed


def unexpected(rig, kappa):
    """A prompt the heat did not foresee: every expert in host RAM is left out of the stream, the router asks for them all the same. ``kappa``: how dear a lookup on the processor may be; dearer ones are
    streamed after all."""
    from flliper.srt.layers.moe import formhp_pfhyb as HY
    from flliper.srt.layers.moe.formhp_prefill_cpu_split import PrefillCpuSplit

    host, pc, apply = rig.host, rig.host.peer_cold, rig.arenas[TIER_CPU].apply
    host.cold_stream.stream_all_min = pc.stream_all_min = 1
    pc.arenas, host.prefill_nosync, host.pfpy = host.cold_stream.arenas, True, None
    host.cpu_split = PrefillCpuSplit(lambda layer, h, slots, w: fw.reference_masked_partial(apply, layer, h.to(torch.float32), slots, w), cpu_per_expert_us=1.0, cpu_per_row_us=0.1,
                                     rates=lambda: (0.1, 0.01, 0.0))
    rows = host.tier_map.host_cpu_rows
    pc.hyb = HY.HybridColdSet(heat_fn=lambda: np.where(rows() >= 0, 1e-6, 100.0), rows_fn=rows, cpu_costs_fn=lambda: (1.0, 0.1, 1.0), expert_bytes=2_764_824, emit=lambda line: None, kappa=kappa)
    pc.hyb.min_stream_ms = 0.0
    rig.forward(ROWS)                                                           # (the first such pass streams every one of them and measures the cards)
    return pc.hyb


@pytest.mark.parametrize("kappa, parts", [(3.0, {"cpu.rows", "cpu.some"}), (0.005, {"rescued.tally"})])
def test_experts_nobody_expected_are_counted_where_they_are_computed(rig, counted, kappa, parts):
    hyb = unexpected(rig, kappa)
    assert counted()[1] == []
    rig.forward(ROWS)
    p, wrong, _n = counted()
    assert not p.failed and wrong == []
    assert hyb.total["dropped"] > 0 and {x for x in p.names if x.split(".")[0] in ("cpu", "rescued")} == parts


def test_a_row_the_processor_left_out_is_found(rig, counted):
    unexpected(rig, 3.0)
    assert counted()[1] == []
    split, left = rig.host.cpu_split, [1]
    run = split.run

    def once(layer, h, slots, w, *a):
        if left:
            left.pop()
            slots[0] = -1
        return run(layer, h, slots, w, *a)

    split.run = once
    rig.forward(ROWS, check=False)
    _p, wrong, _n = counted()
    assert len(wrong) == 1 and min(T.digits(wrong[0]["total"], len(wrong[0]["ids"]))) == 0


def test_a_pass_in_two_ranges_comes_out(rig, counted):
    """The front range's requests leave early, its rows go on before the window is over: counted once all the same."""
    import test_formhp_pfovl_1026 as ov

    rows = 40
    front = rig.host.a_rows(rows)
    assert front > 0
    ov.wavefront(rig, ov.make_toy(rig), ov.tokens(rows), front)
    p, wrong, n = counted()
    assert not p.failed and wrong == [] and n["windows"] == 4 and n["taken"] == [] and p.head["rows"] == rows


@pytest.fixture
def four():
    """Host and four partners, the last of them behind a slow link: it gets only the rows with an expert of its own (test_formhp_pfcompact_1106). -> a pass over ``rows`` rows, the partners' runtimes, the table"""
    import threading

    import test_formhp_pfcompact_1106 as X

    from flliper.srt.formhp_placement import peer_tier

    tmap, geo, stop = X._tier_map4(), X._geo(sub=3, max_dec=2), threading.Event()
    arenas, (_f, ex) = X._arenas(tmap), X._world(geo)
    ex[0].set_compact_peers({X.X4: X.CODE[X.X4]}, lambda: tmap)
    ex[X.X4].request_compact = True
    cpu = arenas[TIER_CPU].apply
    host = fw.FormhpHostRuntime(ex[0], tmap, fw.ReferenceTierExperts(arenas[TIER_HOST].apply), cpu_tier=types.SimpleNamespace(max_rows=2),
                                cold_wave=lambda layer, h, slots, w: fw.reference_masked_partial(cpu, layer, h, slots, w))
    peers = {r: fw.FormhpPeerRuntime(ex[r], tmap, peer_tier(geo.seat_of(r)), fw.ReferenceTierExperts(arenas[peer_tier(geo.seat_of(r))].apply), deadline_s=10.0) for r in X.PEERS}
    threads = [threading.Thread(target=rt.serve_forever, args=(stop.is_set,), daemon=True) for rt in peers.values()]
    for t in threads:
        t.start()

    def run(rows, mode="random"):
        import formhp_wp11_kit as kit

        for layer in range(kit.L):
            h = kit.make_h(0, layer, rows)
            ids, w = X._route(layer, rows, tmap, mode, 0)
            host.moe_forward(layer, h, ids, w)
        return kit.L * rows * kit.K

    yield run, peers, tmap, X
    stop.set()
    for t in threads:
        t.join(10.0)


@pytest.mark.parametrize("mode", ["random", "none", "all"])
def test_a_seat_that_gets_only_its_own_rows_through_the_servers_window(four, counted, mode):
    run, _peers, _tmap, _X = four
    asked = run(8, mode)                                                        # (pieces of 3, 3 and 2 rows)
    p, wrong, n = counted()
    assert not p.failed and wrong == [] and n["taken"] == [] and n["lookups"] == asked and len(p.peers) == 4


def test_a_lookup_that_seat_left_out_is_named_with_the_row_of_the_pass(four, counted):
    run, peers, tmap, X = four
    own, rows, code = peers[X.X4].experts, 8, X.CODE[X.X4]
    has = {layer: [[int(tmap.tier_of[layer, int(e)]) == code for e in row] for row in X._route(layer, rows, tmap, "random", 0)[0]] for layer in range(4)}
    layer, row, lookup = next((at, r, j) for at in has for r in range(3, rows) for j, x in enumerate(has[at][r]) if x)      # (behind the first piece)
    calls = [[r for r in range(a, min(rows, a + 3)) if any(has[layer][r])] for a in (0, 3, 6)]                                # the rows of each piece it gets
    calls = [c for c in calls if c]

    def call(at, h, slots, w):
        if at == layer:
            mine = calls.pop(0)
            assert len(mine) == slots.shape[0]
            if row in mine:
                slots[mine.index(row), lookup] = -1
        return own(at, h, slots, w)

    peers[X.X4].experts = call
    run(rows)
    _p, wrong, _n = counted()
    assert [(x["layer"], x["row"]) for x in wrong] == [(layer, row)] and T.digits(wrong[0]["total"], len(has[layer][row]))[lookup] == 0


def window_of(host, rows, k, parts, ids, w):
    p = T.Pass(host, 0, 5, rows, 1)
    p.open(3, 1, torch.zeros(rows, 8), ids, w)
    for who, at, slots, ww in parts:
        p.part(who, p.open_.h[at:at + len(slots)], slots, ww)
    p.shut(torch.zeros(rows, 8))
    assert not p.failed, p.failed
    return {(name, layer, chunk): x for name, layer, chunk, x in T.apart(T._entries(p))}


@pytest.fixture
def kernel(lib, monkeypatch):  # noqa: F811
    monkeypatch.setattr(T._rt, "_LIB", None)
    T._rt.remember(lib)
    return lambda threads: monkeypatch.setattr(T, "KERNEL_THREADS", threads)


@pytest.mark.parametrize("host", [True, False])
@pytest.mark.parametrize("k", [3, 10, 16])
def test_the_kernel_and_the_calls_count_alike(kernel, k, host):
    """Whole tables, slices, slices that lie over one another, a part without a single place, rows nobody has: the same numbers a row, the same experts."""
    g, rows = torch.Generator().manual_seed(k), 37
    ids, w = torch.randint(-1, 900, (rows, k), generator=g).to(torch.int32), torch.rand((rows, k), generator=g)
    some = lambda n, share=0.4: torch.where(torch.rand((n, k), generator=g) < share, 5, -1).to(torch.int32)  # noqa: E731
    parts = [("own", 0, some(rows), w), ("cold", 0, some(16), w[:16]), ("cold", 16, some(21), w[16:]), ("cold", 4, some(9), w[4:13].clone()), ("rescued", 30, some(7), w[30:]), ("relief", 0, some(rows, 0.0), w)]
    calls = window_of(host, rows, k, parts, ids, w)
    for threads in (1, 3):
        kernel(threads)
        got = window_of(host, rows, k, parts, ids, w)
        assert set(got) == set(calls) and len(got) == 4 + 2 * host
        for name, x in calls.items():
            assert np.allclose(np.asarray(got[name], np.float64), np.asarray(x, np.float64), rtol=1e-13, atol=1e-6), name


def test_what_the_kernel_cannot_take_goes_the_old_way(kernel):
    rows, k = 12, 4
    ids, w = torch.randint(0, 9, (rows, k)).to(torch.int32), torch.rand(rows, k)
    kernel(2)
    asked = []
    real = T.Pass._by_kernel
    odd = {"weights of another kind": [("own", 0, ids, w.bfloat16())], "places of another kind": [("own", 0, ids.long(), w)], "a table with gaps": [("own", 0, ids.repeat(1, 2)[:, :k], w)],
           "too many calls": [("cold", i % rows, ids[:1].clone(), w[:1]) for i in range(T._rt.PASS_CALLS)]}
    try:
        T.Pass._by_kernel = lambda self, win: (asked.append(real(self, win)), asked[-1])[1]
        for what, parts in odd.items():
            got = window_of(True, rows, k, parts, ids, w)
            assert asked.pop() is False and any(name[0].startswith(parts[0][0]) for name in got), what
        window_of(True, rows, k, [("own", 0, ids, w)], ids, w)
        assert asked.pop() is True
    finally:
        T.Pass._by_kernel = real


def test_a_refused_launch_ends_the_count_and_a_library_from_before_is_not_asked(kernel, monkeypatch):
    kernel(2)
    p = T.Pass(True, 0, 5, 4, 1)
    monkeypatch.setattr(T._rt, "_LIB", types.SimpleNamespace(formhp_pass_tally_launch=lambda *a: 9))
    p.open(0, 0, torch.zeros(4, 8), torch.zeros((4, 3), dtype=torch.int32), torch.ones(4, 3))
    p.shut(torch.zeros(4, 8))
    assert "refused: 9" in p.failed
    monkeypatch.setattr(T._rt, "_LIB", None)
    T._rt.remember(types.SimpleNamespace(formhp_round_tally_launch=None))
    T._rt.remember(None)
    other = types.SimpleNamespace(formhp_pass_tally_launch=types.SimpleNamespace(), formhp_pass_tally_abi=type("F", (), {"__call__": lambda self, out, n: 3})())       # (its three figures stay 0)
    T._rt.remember(other)
    assert T._rt.pass_kernel() is None


def test_a_table_handed_over_piece_by_piece_is_one_table():
    slots, w = torch.arange(24).view(8, 3), torch.rand(8, 3)
    cut = lambda x, y, *at: [(a, x[a:b], y[a:b]) for a, b in zip(at, at[1:])]  # noqa: E731
    (one,) = T.joined(cut(slots, w, 0, 3, 6, 8))
    assert one[0] == 0 and torch.equal(one[1], slots) and torch.equal(one[2], w)
    other = slots.clone()
    calls = cut(slots, w, 0, 3) + cut(other, w, 3, 8)                           # the places of the second lie elsewhere
    assert [(a, x.shape[0]) for a, x, _w in T.joined(calls)] == [(0, 3), (3, 5)]
    calls = cut(slots, w, 0, 3) + cut(slots, w.clone(), 3, 8)
    assert len(T.joined(calls)) == 2
    calls = [(0, slots[0:3], w[0:3]), (5, slots[3:6], w[3:6])]                  # a table of fewer rows than the window's
    assert len(T.joined(calls)) == 2
    calls = [(0, slots[:4, :2], w[:4, :2]), (4, slots[4:, :2], w[4:, :2])]      # not every column
    assert len(T.joined(calls)) == 2


# -- the judge on what the rig does not have -----------------------------------------------------------------------------------------
E = 8


def table(tier, slot=None, ram=None):
    one = lambda x: torch.tensor([x if x is not None else list(range(E))])  # noqa: E731
    return types.SimpleNamespace(version=1, host_tables=lambda: (one(tier).to(torch.uint8), one(slot).to(torch.int16), one(ram).to(torch.int32)))


def host_pass(ids, w, tiers, codes, plan=None, cold=None):
    p = T.Pass(True, 0, 7, len(ids), 1)
    h = torch.zeros(len(ids), 16)
    p.open(0, 0, h, ids, w)
    p.who(0, tiers, tuple(codes), {rank: (code, rank) for rank, code in codes.items()}, types.SimpleNamespace(staged=types.SimpleNamespace(plan=plan)), cold or {}, ())
    return p, h


def partner(tmp_path, rank, pieces):
    """A partner's file from its pieces: (rows before the ones without an expert of its own were left out or None, {who: (places, weights)})."""
    p = T.Pass(False, rank, 7, 0, len(pieces))
    for k, (dense, parts) in enumerate(pieces):
        n = len(next(iter(parts.values()))[0])
        p.open(0, k, torch.zeros(n, 16), torch.zeros(n, 2, dtype=torch.int32), torch.zeros(n, 2), dense)
        for who, (slots, w) in parts.items():
            p.part(who, None, slots, w)
        p.shut(None)
    assert not p.failed, p.failed
    path = str(tmp_path / f"r{rank}")
    T.write(path, p, lambda name: name.endswith(".tally"))
    return T.read(path)


IDS = torch.tensor([[0, 4], [1, 2], [4, 5], [3, -1], [5, 0]], dtype=torch.int32)
W = torch.tensor([[0.75, 0.25], [0.5, 0.5], [0.625, 0.375], [1.0, 0.0], [0.5, 0.5]])


def places(who):
    """The lookups of ``IDS`` whose expert is in ``who``."""
    return torch.where(torch.isin(IDS, torch.tensor(sorted(who))), 9, -1)


def test_a_seat_that_gets_only_its_own_rows_is_added_where_they_belong(tmp_path):
    codes = {1: 4, 2: 5}
    p, h = host_pass(IDS, W, table([0, 0, 0, 0, 4, 5, 0, 0]), codes)
    p.part("own", None, places({0, 1, 2, 3}), W)
    p.shut(None)
    hits = {rank: (IDS == e).any(-1) for rank, e in ((1, 4), (2, 5))}
    files = {rank: partner(tmp_path, rank, [(5, {"own": (places({e})[hits[rank]], W[hits[rank]])})]) for rank, e in ((1, 4), (2, 5))}
    assert T.verdict(p, files)[0] == []
    files[1] = partner(tmp_path, 1, [(5, {"own": (places({4})[hits[1]][:1], W[hits[1]][:1])})])                  # a row did not arrive
    wrong, _n = T.verdict(p, files)
    assert "1 rows arrived where the table gives 2" in wrong[0]["why"] and [x["row"] for x in wrong[1:]] == [2]
    assert "rank 1" in T._told(p, wrong[0])


@pytest.mark.parametrize("confirmed", [False, True])
def test_a_switch_that_went_out_at_the_end_of_a_run_is_in_the_pass_behind_it(confirmed):
    """A RUN ends while a switch is announced: it goes out there, the 5090's table and the partners' have it from the pass behind on. The host's copies of the table get it when every card has answered, and that is in the
    middle of the pass or behind it. The pass is held against the table it is summed with, for the partners that lay down no counts, too."""
    from flliper.srt.layers.moe import formhp_control as FC
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    tier = torch.tensor([[TIER_HOST] * 4 + [TIER_PEER1, TIER_PEER2, TIER_HOST, TIER_HOST]] * 2, dtype=torch.uint8)
    slot = torch.tensor([[0, 1, 2, 3, 0, 0, 4, 5]] * 2, dtype=torch.int16)
    tm = ExpertTierMap(tier, slot, torch.full((2, E), -1, dtype=torch.int32), device="cpu")
    cells = np.array([[layer, *x] for layer in (0, 1) for x in ((0, TIER_PEER1, 0, -1), (4, TIER_HOST, 0, -1))], np.int32)      # experts 0 and 4 change places
    assert FC.post_open(tm, 1, cells)
    for layer, e, t, s, _r in cells.tolist():                                   # (the post's own edit of the card's table)
        tm.tier_of[layer, e], tm.slot_of[layer, e] = t, s

    def answered():
        tm.note_cells(cells)
        FC.post_close(tm)

    if confirmed:
        answered()
    codes = {1: (TIER_PEER1, 1), 2: (TIER_PEER2, 2)}
    p, h = T.Pass(True, 0, 7, len(IDS), 1), torch.zeros(len(IDS), 16)
    for layer in (0, 1):
        p.open(layer, 0, h, IDS, W)
        p.who(layer, tm, (1, 2), codes, types.SimpleNamespace(staged=None), {}, ())
        p.part("own", None, places({4, 1, 2, 3}), W)
        p.shut(None)
        if layer == 0 and not confirmed:
            assert [int(x[0]) for x in tm.host_tables()[0]] == [TIER_HOST] * 2 and p.table(0)[0][0] == TIER_PEER1
            answered()                                                          # .. between two windows
    assert not p.failed, p.failed
    wrong, n = T.verdict(p, {})
    assert wrong == [] and n["taken"] == [1, 2]
    assert all((a == b).all() for a, b in zip(p.table(0), p.table(1)))


def test_a_card_that_kept_the_old_table_is_still_found():
    """The same switch, but the 5090 summed the pass with the table from before: expert 0 is computed twice, expert 4 by nobody."""
    from flliper.srt.layers.moe import formhp_control as FC
    from flliper.srt.layers.moe.formhp_tier_map import ExpertTierMap

    tier = torch.tensor([[TIER_HOST] * 4 + [TIER_PEER1, TIER_PEER2, TIER_HOST, TIER_HOST]], dtype=torch.uint8)
    tm = ExpertTierMap(tier, torch.tensor([[0, 1, 2, 3, 0, 0, 4, 5]], dtype=torch.int16), torch.full((1, E), -1, dtype=torch.int32), device="cpu")
    FC.post_open(tm, 1, np.array([[0, 0, TIER_PEER1, 0, -1], [0, 4, TIER_HOST, 0, -1]], np.int32))
    p, _h = host_pass(IDS, W, tm, {1: TIER_PEER1, 2: TIER_PEER2})
    p.part("own", None, places({0, 1, 2, 3}), W)
    p.shut(None)
    wrong, _n = T.verdict(p, {})
    assert {x["row"]: T.digits(x["total"], 2) for x in wrong} == {0: [2, 0], 2: [0, 1], 4: [1, 2]}


def test_a_seat_that_gets_only_its_own_rows_gets_those_of_the_cold_experts_it_streams_too(tmp_path):
    p, _h = host_pass(IDS, W, table([0, 0, 0, 0, 4, TIER_CPU, 0, 0]), {1: 4}, cold={0: [], 1: [5]})
    p.part("own", None, places({0, 1, 2, 3}), W)
    p.shut(None)
    hit = torch.isin(IDS, torch.tensor([4, 5])).any(-1)
    f = partner(tmp_path, 1, [(5, {"own": (places({4})[hit], W[hit]), "cold": (places({5})[hit], W[hit])})])
    assert T.verdict(p, {1: f})[0] == []


def test_pieces_with_and_without_rows_for_a_seat_follow_one_another(tmp_path):
    p, _h = host_pass(IDS, W, table([0, 0, 0, 0, 4, 0, 0, 0]), {1: 4})
    p.part("own", None, places({0, 1, 2, 3, 5}), W)
    p.shut(None)
    hit = (IDS == 4).any(-1)
    none = (torch.zeros((0, 2), dtype=torch.int64), torch.zeros((0, 2)))
    pieces = [(a.shape[0], {"own": (places({4})[a.start_:a.start_ + a.shape[0]][a], W[a.start_:a.start_ + a.shape[0]][a])} if a.any() else {"own": none})
              for a in (_piece(hit, 0, 2), _piece(hit, 2, 3), _piece(hit, 3, 5))]
    assert T.verdict(p, {1: partner(tmp_path, 1, pieces)})[0] == []


def _piece(hit, a, b):
    x = hit[a:b].clone()
    x.start_ = a
    return x


def test_experts_a_partner_took_over_are_not_their_seats(tmp_path):
    """The relief: a seat's experts computed by another card, the seat's request does not name them -- also where the seat lays down no counts."""
    plan = types.SimpleNamespace(experts=(4,), cpu_experts=(), owners=(1,))
    p, _h = host_pass(IDS, W, table([0, 0, 0, 0, 5, 5, 0, 0]), {1: 4, 2: 5}, plan)
    p.part("own", None, places({0, 1, 2, 3}), W)
    p.shut(None)
    relief = partner(tmp_path, 1, [(None, {"own": (places(set()), W), "relief": (places({4}), W)})])
    seat = partner(tmp_path, 2, [(5, {"own": (places({5})[(IDS == 5).any(-1)], W[(IDS == 5).any(-1)])})])
    assert T.verdict(p, {1: relief, 2: seat})[0] == []
    assert T.verdict(p, {1: relief})[0] == [] and T.verdict(p, {1: relief})[1]["taken"] == [2]
    assert T.verdict(p, {2: seat})[0] == [] and T.verdict(p, {2: seat})[1]["taken"] == [1]
    short = partner(tmp_path, 1, [(None, {"own": (places(set()), W), "relief": (places(set()), W)})])
    assert [(x["row"], T.digits(x["total"], 2)) for x in T.verdict(p, {1: short, 2: seat})[0]] == [(0, [1, 0]), (2, [0, 1])]


def test_experts_the_host_lent_for_the_pass_are_the_borrowers(tmp_path):
    """FORMHP-PF-OWN: the tier table goes on calling them the host's. Whoever borrowed them computes them, also where it lays down no counts -- the way its recorded bodies run."""
    plan = types.SimpleNamespace(experts=(4,), cpu_experts=(5,), owners=(1, 2, 2), own_experts=(2,))
    p, _h = host_pass(IDS, W, table([0, 0, 0, 0, 6, TIER_CPU, 0, 0]), {1: 4, 2: 5}, plan)
    p.part("own", None, places({0, 1, 3}), W)                                       # (the lent one's place is out of the host's own inputs)
    p.shut(None)
    one, two = (partner(tmp_path, rank, [(None, {"own": (places(set()), W), "relief": (places(who), W)})]) for rank, who in ((1, {4}), (2, {5, 2})))
    assert T.verdict(p, {1: one, 2: two})[0] == []
    assert T.verdict(p, {1: one})[0] == [] and T.verdict(p, {1: one})[1]["taken"] == [2]
    lost = partner(tmp_path, 2, [(None, {"own": (places(set()), W), "relief": (places({5}), W)})])
    assert [(x["row"], T.digits(x["total"], 2)) for x in T.verdict(p, {1: one, 2: lost})[0]] == [(1, [1, 0])]
    assert T.taken_over(plan) == [4, 5, 2] and len(T.taken_over(plan)) == len(plan.owners)


def test_the_processors_rows_are_added_by_their_numbers():
    p, _h = host_pass(IDS, W, table([0] * E), {})
    p.part("own", None, places({0, 1, 2, 3}), W)
    p.shut(None)
    tok = torch.tensor([0, 2, 4])
    p.rows_of("cpu", tok, places({4, 5})[tok], W[tok], None, 0)
    assert T.verdict(p, {})[0] == []
    p.rows_of("cpu", torch.tensor([4]), places({5})[4:], W[4:], None, 0)
    assert [(x["row"], T.digits(x["total"], 2)) for x in T.verdict(p, {})[0]] == [(4, [2, 1])]


class _Locked(torch.Tensor):
    """Page-locked memory, where there is no card to ask."""

    def is_pinned(self, *_a):
        return True


class _OnCard(torch.Tensor):
    """What lies on the card."""

    is_cuda = property(lambda self: True)


@pytest.fixture
def card(monkeypatch):
    """A process with a card. ``launched``: the addresses the counting kernel was to write to, launch after launch; ``locked``: every page-locked block given out; ``pool`` False: there is none left, an ordinary
    tensor comes back (formhp_pin_fallback); ``event``: the one a pass's end records. The thread behind does not run: ``_JOBS`` has what it would get."""
    from flliper.srt import formhp_capture_gate as CG

    T.tally(torch.zeros((1, 2), dtype=torch.int32), torch.ones(1, 2))                   # (its table is there before anybody believes in a card)
    c = types.SimpleNamespace(launched=[], locked=[], pool=True, event=types.SimpleNamespace(record=lambda: None, query=lambda: True))

    def pin(ctor, *a, what="", **kw):
        x = ctor(*a, **kw)
        if c.pool:
            c.locked.append(x)
            x = x.as_subclass(_Locked)
        return x

    def launch(t, _calls, _threads, _stream):
        t = T._rt.PassC.from_address(t)
        c.launched.append((t.out, t.ids))
        return 0

    c.holds = lambda at: any(x.data_ptr() <= at < x.data_ptr() + x.numel() for x in c.locked)
    monkeypatch.setattr(CG, "gated_pin", pin)
    monkeypatch.setattr(T._rt, "_LIB", types.SimpleNamespace(formhp_pass_tally_launch=launch))
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *_a: types.SimpleNamespace(cuda_stream=0))
    monkeypatch.setattr(torch.cuda, "Event", lambda *_a, **_kw: c.event)
    monkeypatch.setattr(T, "_FREE", [])
    monkeypatch.setattr(T, "_HELD", [], raising=False)
    monkeypatch.setattr(T, "_JOBS", T.queue.SimpleQueue())
    monkeypatch.setattr(T, "_STATE", {"thread": object(), "said": set(), "silent": {}, "passes": 0, "windows": 0, "lookups": 0, "wrong": 0})
    return c


def _a_window(p, layer=0, processor=True):
    """One window of ``p`` as a prompt's pass has it that asks for its experts: the processor's part is counted by its own thread before the card counts the window."""
    h, ids, w = (x.as_subclass(_OnCard) for x in (torch.zeros(ROWS, 4), torch.zeros((ROWS, 2), dtype=torch.int32), torch.ones(ROWS, 2)))
    p.open(layer, 0, h, ids, w)
    if processor:
        p.rows_of("cpu", torch.arange(3), torch.zeros((3, 2), dtype=torch.int32), torch.ones(3, 2), None, layer)
    p.shut(h)


def _behind_once(monkeypatch, job):
    """The thread behind, for one job."""
    jobs = iter([job])

    def get():
        for x in jobs:
            return x
        raise SystemExit

    monkeypatch.setattr(T, "_JOBS", types.SimpleNamespace(get=get))
    with pytest.raises(SystemExit):
        T._behind()


def test_the_card_writes_into_page_locked_memory_when_the_processor_was_first(card):
    p = T.Pass(True, 0, 1, ROWS, 1)
    for layer in range(3):
        _a_window(p, layer)
    assert not p.failed and len(card.launched) == 3
    assert all(card.holds(at) for launch in card.launched for at in launch)


def test_a_pass_the_processor_began_waits_for_the_card_at_its_end(card):
    p = T.Pass(True, 0, 1, ROWS, 1)
    _a_window(p)
    p.end()
    assert T._JOBS.get_nowait() == (p, card.event)


def test_a_pass_that_begins_while_every_block_is_still_with_the_thread_behind(card):
    """The first pass left page-locked blocks, but they are not back yet: the next one, begun by the processor, must not make do with an ordinary block."""
    p, q = T.Pass(True, 0, 1, ROWS, 1), T.Pass(True, 0, 2, ROWS, 1)
    _a_window(p, processor=False)
    p.end()
    before = card.launched.pop()
    assert all(card.holds(at) for at in before) and not T._FREE
    _a_window(q)
    assert not q.failed and len(card.launched) == 1
    assert all(card.holds(at) for at in card.launched[0]) and not set(before) & set(card.launched[0])


def test_without_page_locked_memory_the_kernel_is_not_started_and_it_is_said_once(card, caplog):
    card.pool = False
    for n in (1, 2):
        p = T.Pass(True, 0, n, ROWS, 1)
        for layer in range(2):
            _a_window(p, layer)
        p.end()
        T._look(T._JOBS.get_nowait()[0])
    assert not card.launched
    assert sum("page-locked" in r.getMessage() for r in caplog.records) == 1
    card.pool = True                                                                    # there is some again: so is the count
    p = T.Pass(True, 0, 3, ROWS, 1)
    _a_window(p)
    assert not p.failed and all(card.holds(at) for at in card.launched[0])


@pytest.mark.parametrize("what", ["record", "query"])
def test_blocks_the_card_was_not_seen_through_with_are_never_used_again(card, monkeypatch, what):
    """An event that cannot be recorded, or not be asked: the card may still write. The blocks go neither to the next pass nor back to the allocator."""
    def fails():
        raise RuntimeError("the card does not answer")

    setattr(card.event, what, fails)
    p = T.Pass(True, 0, 1, ROWS, 1)
    _a_window(p, processor=False)
    block = weakref.ref(p.blocks[0])
    p.end()
    _behind_once(monkeypatch, T._JOBS.get_nowait())
    assert not T._FREE and block() is not None


def test_masked_rows_ask_for_nothing():
    ids = IDS.clone()
    ids[3:] = -1
    p, _h = host_pass(ids, W, table([0] * E), {})
    p.part("own", None, torch.where(ids >= 0, 1, -1), W)
    p.shut(None)
    wrong, n = T.verdict(p, {})
    assert wrong == [] and n["lookups"] == 6


def test_rows_that_are_none_of_the_windows_are_refused():
    p, h = host_pass(IDS, W, table([0] * E), {})
    p.part("own", h[1:3], places({0, 1, 2})[1:3], W[1:3])
    assert not p.failed
    p.part("own", torch.zeros(2, 16), places({0})[:2], W[:2])
    assert "none of the window's" in p.failed


# -- the classes that call the kernels ------------------------------------------------------------------------------------------------
def test_the_cold_stream_is_counted_by_what_its_waves_were_handed(counted):
    """GpuStreamColdWave itself, five rows in waves of two: the calls of each wave and sub-chunk add up to the rows it was told to stream; the ones asked for behind it go by a name of their own."""
    from flliper.srt.layers.moe.formhp_cold_stream import GpuStreamColdWave

    rows = [types.SimpleNamespace(gu=torch.zeros(4, dtype=torch.uint8), down=torch.zeros(4, dtype=torch.uint8), sg=1.0, su=1.0, sd=1.0) for _ in range(5)]
    stream = GpuStreamColdWave({0: rows}, device="cpu", wave=2, convert=lambda a, b, sg, sd: len(a), tier_fn=lambda block, h, slots, w: torch.zeros(h.shape[0], h.shape[1]), sub_chunk_rows=3)
    slots, w = torch.tensor([[0, 4], [1, -1], [2, 3], [4, 0], [-1, -1], [3, 1], [2, 2]]), torch.full((7, 2), 0.5)
    p = T.window(True, 0, 0, 0, 7, 3)
    T.watch(stream, "tier_fn", "cold")
    T.watch(stream, "tier_fn", "again")                                         # (once is enough)
    h = torch.zeros(7, 16)
    p.open(0, 0, h, slots.int(), w)
    stream(0, h, slots, w, rows=[0, 2, 3, 4])
    with T.named("rescued"):
        stream(0, h, slots, w, rows=[1])
    assert not p.failed, p.failed
    on = {who: torch.isin(slots, torch.tensor(r)) for who, r in (("cold", [0, 2, 3, 4]), ("rescued", [1]))}
    assert {who: len(calls) for who, calls in p.open_.parts.items()} == {"want": 1, "cold": 2 * 3, "rescued": 3}
    p.shut(None)
    kept = {name: x for name, _l, _c, x in T.apart(T._entries(p))}
    for who, x in on.items():
        assert [T.digits(float(v), 2) for v in kept[who + ".tally"]] == x.int().tolist(), who
    p.end()
    _p, wrong, _n = counted()
    assert wrong == []


def test_the_switch_is_a_live_one():
    from flliper.srt import formhp_pf2b_switches as S

    assert T.ENV in S.NAMES
