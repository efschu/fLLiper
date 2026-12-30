# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1's rounds of up to twenty-four rows, beside the host's own card: the partner cards and the processor get the widths a round may have, and those alone; what a prompt leaves over is run at the next of them; and
what the recordings and buffers of wider rounds take of the host's card is in the plan. CPU only."""
import contextlib
import json
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("TRITON_INTERPRET", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch
import test_formhp_bs6_rows_1026 as b6

from flliper.srt import formhp_construct as fc
from flliper.srt import formhp_loader_plan
from flliper.srt import formhp_plan as FP
from flliper.srt import formhp_rows as fr
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.models import deepseek_v41_server as S
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

world, sim, _graph, _round, tpg = b6.world, b6.sim, b6._graph, b6._round, b6.tpg
fabric_window_pointers = b6.fabric_window_pointers
WIDTHS = (1, 2, 3, 4, 6, 8, 12, 16, 20, 24)
TEXT = dict(vocab_size=129280, hidden_size=5120, dspark_target_layer_ids=[37, 38, 39], engram_layer_ids=[1, 14], engram_max_ngram_size=4, engram_n_heads=8, engram_head_dim=256, head_dim=512, index_head_dim=128,
            compress_ratios=[0, 0] + [2] * 18 + [1] * 20, kv_source_layer_ids=[2, 8, 14, 20], sliding_window=128, num_hidden_layers=40, num_nextn_predict_layers=3, dspark_n_routed_experts=128, dspark_block_size=5,
            moe_intermediate_size=2304, num_experts_per_tok=6, num_attention_heads=64, q_lora_rank=1280, o_lora_rank=1024, o_groups=8)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    from flliper.srt.environ import envs

    monkeypatch.setattr(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS, "get", lambda: 0)
    monkeypatch.setattr(envs.FLLIPER_FORMHP_PEER_GRAPH_ROWS, "get", lambda: "")
    monkeypatch.setattr(tpg.SimHostBackend, "DONE_NS", 60_000_000_000)
    for name in (fr.THIN_ENV, S.ENV_ROWS, S.ENV_WIDE, S.ENV_DRAFTS, S.ENV_TWO_SETS):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(S.ENV_READ, "0")                          # (the answers' widths; those for prompts have tests of their own)
    yield
    fr.note_rungs(()), fr.note_pass_above(0)


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["DeepseekV41ForCausalLM"], "text_config": TEXT}))
    return str(tmp_path)


def launch(path, seats=4, **kw):
    return types.SimpleNamespace(**{**dict(model_path=path, max_running_requests=seats, max_total_tokens=1 << 20, context_length=1 << 20, cuda_graph_bs_decode=[1], speculative_algorithm=None,
                                           speculative_num_draft_tokens=None, speculative_num_steps=None), **kw})


def everywhere(sa):
    """The rungs as the host, the 3080s and the V100s ask for them."""
    kw = fc.exchange_kw_for(sa)
    host = types.SimpleNamespace(geometry=types.SimpleNamespace(max_decode_rows=kw["max_decode_rows"], peers=(1, 2, 3, 4)))
    asked = {fr.ladder_for_seats(sa), fc.peer_graph_rows_for(sa, kw["max_decode_rows"]), tuple(kw["decode_buckets"]), tuple(vh.ladder_for_launch(host, sa))}
    assert len(asked) == 1, asked
    return kw["max_decode_rows"], asked.pop()


@pytest.mark.parametrize("seats", [1, 2, 4])
def test_every_card_records_the_widths_of_a_round(folder, seats, monkeypatch):
    sa = launch(folder, seats)
    most, mine = (16, WIDTHS[:8]) if seats == 1 else (24, WIDTHS)                                  # (a server for one conversation has no round of more than sixteen)
    assert everywhere(sa) == (most, mine) and S.round_widths(seats) == mine and S.round_widths() == WIDTHS
    assert fc.peer_ladder_rungs_for(fc.planned(sa, folder)) == len(mine), "the plan books what the partner cards make"
    monkeypatch.setenv(S.ENV_ROWS, "8")
    assert everywhere(sa) == (8, WIDTHS[:6])
    monkeypatch.setenv(S.ENV_ROWS, "10")
    with pytest.raises(ValueError, match="the widest round has one of"):
        fr.decode_rows(sa)


@pytest.mark.parametrize("seats", [1, 4])
def test_every_card_records_the_rounds_that_read_a_prompt(folder, seats, monkeypatch):
    """... behind the answers' widths, and calls a window by the same name: one of their rows is a round's, whatever lies between two of them is filled up, more rows are a prompt pass's."""
    monkeypatch.delenv(S.ENV_READ)
    sa, mine = launch(folder, seats), (WIDTHS[:8] if seats == 1 else WIDTHS) + (32, 64, 128)
    assert everywhere(sa) == (128, mine) and fc.peer_ladder_rungs_for(fc.planned(sa, folder)) == len(mine) and S.READ_TOKENS == (32, 64, 128)
    for rows, rung in ((25, 32), (33, 64), (65, 128), (128, 128), (129, 129)):
        assert fr.rung_for(rows, frozenset(mine)) == rung and fr.window_class(rung, 1, 128, mine) == ("decode" if rung <= 128 else "prefill")
    assert fr.window_class(64, 2, 128, mine) == "prefill"
    monkeypatch.setenv(S.ENV_READ, "64")
    assert everywhere(sa) == (64, mine[:-1])
    monkeypatch.setenv(S.ENV_READ, "100")
    with pytest.raises(ValueError, match="a round that reads a prompt has one of"):
        fr.decode_rows(sa)
    monkeypatch.delenv(S.ENV_READ), monkeypatch.setenv(S.ENV_TWO_SETS, "1")
    assert S.read_widths() == () and everywhere(sa)[1] == mine[:-3], "a start that compares two orders has none"
    monkeypatch.delenv(S.ENV_TWO_SETS), monkeypatch.setenv(S.ENV_DRAFTS, "0"), monkeypatch.setenv(S.ENV_WIDE, "1")
    assert S.read_widths() == ()


def test_the_plan_has_items_for_them(folder, monkeypatch):
    """What they take is booked on every card, at the phase that takes it, by the size of a round. MUTANTS: the partner cards' part left out (their experts stand where the recordings go); the products' places left out."""
    t = json.loads(open(folder + "/config.json").read())["text_config"]
    peers = lambda: {n: m for n, m, _p in fc.ds41_peer_items()}  # noqa: E731
    without, was = fc.ds41_round_items(folder, 4), peers()
    assert S.read_rounds_mib(t) == 0 and S.read_peer_mib() == 0.0
    monkeypatch.delenv(S.ENV_READ)
    row, places = 5120 * 4 * 4 + 2 * 3 * 8 * 256 * 4, 2 * (2 * (5120 + 2304) + 2 * (5120 + 1280) + 8 * (4096 + 1024))
    head = 24 * 4 * (129280 + 5120)                              # (of the answers that ride along: what it reads and what it makes, once)
    assert S.read_rounds_mib(t) == -(-int(128 * (2 ** 20 * S.READ_ROW_MIB + row) + (32 + 64 + 128) * places + head) // 2 ** 20) == 250
    assert fc.ds41_round_items(folder, 4) == {**without, fc.DS41_READS_ITEM: 250.0} and fc.DS41_READS_ITEM not in without
    assert peers() == {**was, fc.DS41_PEER_READS_ITEM: 64.0} and all(p in ("init", "load", "capture", "serve") for _n, _m, p in fc.ds41_peer_items())
    for name in ("v100a", "v100b"):                              # what a V100 takes more is a post of that card's own, by the number of its recordings: at least 80 with the 64
        assert sum(FP.v100_rank_graph_extra_mib(13, name).values()) - sum(FP.v100_rank_graph_extra_mib(10, name).values()) >= 16.0, name
    monkeypatch.setenv(S.ENV_READ, "32")
    assert S.read_peer_mib() == 16.0 and S.read_rounds_mib(t) < 90


def test_the_places_of_the_products_are_what_is_booked(monkeypatch):
    """Every bundle of a round of 32 rows, made as the recordings make it (:meth:`_Trunk._bundle`), on tensors that say how large they are."""
    made, trunk = [], object.__new__(S._Trunk)
    torch.nn.Module.__init__(trunk)
    of = lambda k, n: {w: torch.empty(s, device="meta") for w, s in (("trellis", (k // 16, n // 16, 80)), ("suh", (k,)), ("svh", (n,)))}  # noqa: E731
    p = "layers.2."
    trunk.packed = {p + "ffn.shared_experts.w1": of(5120, 2304), p + "ffn.shared_experts.w3": of(5120, 2304), p + "attn.wq_a": of(5120, 1280), p + "attn.wkv": of(5120, 512),
                    **{f"{p}attn.wo_a.slice.{g}": of(4096, 1024) for g in range(8)}}
    trunk.home, trunk._bundles, trunk._scratch = types.SimpleNamespace(type="cuda"), {}, {}
    real = torch.empty
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(S.torch, "empty", lambda *a, device=None, **kw: (made.append(real(*a, device="meta", **kw)), real(1))[1])
    monkeypatch.setattr(S.torch, "tensor", lambda *a, **kw: None), monkeypatch.setattr(S.torch, "arange", lambda *a, **kw: real(1))
    slices = tuple(f"{p}attn.wo_a.slice.{g}" for g in range(8))
    for names, apart in (((p + "ffn.shared_experts.w1", p + "ffn.shared_experts.w3"), False), ((p + "attn.wq_a", p + "attn.wkv"), False), (slices, True)):
        with contextlib.suppress(Exception):
            with S.D.few_rows(32):
                trunk._bundle(names, 32, apart)
    assert len(made) == 6 and sum(t.numel() * t.element_size() for t in made) == 32 * S._product_bytes(TEXT)


def test_a_pinned_slot_and_every_count(folder, monkeypatch):
    from flliper.srt.environ import envs

    sa = launch(folder)
    monkeypatch.setenv(fr.THIN_ENV, "0")
    assert everywhere(sa) == (24, tuple(range(1, 25)))
    monkeypatch.delenv(fr.THIN_ENV), monkeypatch.setattr(envs.FLLIPER_FORMHP_DOOR_MAX_ROWS, "get", lambda: 12)
    assert everywhere(sa) == (12, WIDTHS[:7])


def test_no_other_model_hears_of_it(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"architectures": ["Qwen4ForCausalLM"]}))
    for sa in (launch(str(tmp_path)), launch(None), launch("/nowhere"), types.SimpleNamespace(max_running_requests=4)):
        assert fr.own_widths(sa) == () and fr.decode_rows(sa) == 8 and fr.ladder_for_seats(sa) == tuple(range(1, 9))


def _counted(grs, replays, declined):
    """{card: (rounds it replayed, rounds it declined)}, as soon as they are the ones awaited: a card counts a round only when its thread has left the last kernel, and this one has the round's sums before that."""
    now = lambda: {k: (g.replays, g.declined) for k, g in grs.items()}  # noqa: E731
    tpg._settled(lambda: now() == {k: (replays, declined) for k in grs})
    return now()


def test_the_widest_round_and_a_rest_between_two_widths(sim, world):
    """Recorded on every partner card, and as exact as every other. MUTANT (a rest as it is): the cards decline the count and compute it in their slow loop."""
    w = world(max_decode_rows=24, door_rows=24, sub_chunk=64)
    geo = w.host.exchange.geometry
    object.__setattr__(geo, "decode_buckets", WIDTHS), object.__setattr__(geo, "_decode_rungs", frozenset(WIDTHS))
    grs = tpg.attach_peers(sim, w, rows=WIDTHS, triton=True)
    graph = _graph(w, backend=lambda rt, st: tpg.SimHostBackend(sim, rt.exchange, rt.cpu_tier, st))
    asked = (24, 5, 12, 7, 20, 9, 1, 16, 14, 22)
    for rnd, n in enumerate(asked):
        _round(w, graph, n, rnd)
    was = _counted(grs, len(asked), 0), graph.state.abort_word(), w.world.errors
    assert was == ({k: (len(asked), 0) for k in grs}, 0, []), was


def test_the_rounds_that_read_a_prompt(sim, world):
    """32, 64 and 128 rows through the partner cards' recordings and the processor's door, among an answer's rounds."""
    rungs = WIDTHS + (32, 64, 128)
    w = world(max_decode_rows=128, door_rows=128, sub_chunk=256)
    geo = w.host.exchange.geometry
    object.__setattr__(geo, "decode_buckets", rungs), object.__setattr__(geo, "_decode_rungs", frozenset(rungs))
    grs = tpg.attach_peers(sim, w, rows=rungs, triton=True)
    graph = _graph(w, backend=lambda rt, st: tpg.SimHostBackend(sim, rt.exchange, rt.cpu_tier, st))
    asked = (128, 4, 64, 32, 1, 128, 20)
    for rnd, n in enumerate(asked):
        _round(w, graph, n, rnd)
    was = _counted(grs, len(asked), 0), graph.state.abort_word(), w.world.errors
    assert was == ({k: (len(asked), 0) for k in grs}, 0, []), was


PASSES = {25: 65, 32: 65, 57: 65, 64: 65, 65: 65, 100: 100, 127: 127, 128: 129}


def test_a_pass_of_as_few_rows_stays_a_pass(sim, world):
    """What must not go through those recordings (a prompt's own log probabilities, an image, the switch) takes the way it took before there were any: the prefill runtime on this card, a prompt's window on the partner cards, by
    the rows both sides see. MUTANT (the slot alone says what a round is): this card takes 100 rows for a round's and hands them to a door that no pass from Python may use, the others take them for a prompt's."""
    rungs = WIDTHS + (32, 64, 128)
    fr.note_pass_above(24)
    w = world(max_decode_rows=128, door_rows=128, sub_chunk=256)
    geo = w.host.exchange.geometry
    object.__setattr__(geo, "decode_buckets", rungs), object.__setattr__(geo, "_decode_rungs", frozenset(rungs))
    grs = tpg.attach_peers(sim, w, rows=rungs, triton=True)
    graph, went, real = _graph(w, backend=lambda rt, st: tpg.SimHostBackend(sim, rt.exchange, rt.cpu_tier, st)), [], w.host.moe_forward
    w.host.moe_forward = lambda layer, h, *a, **kw: (went.append(int(h.shape[0])) if layer == 0 else None, real(layer, h, *a, **kw))[1]
    assert w.host.cpu_tier.max_rows == 24 and graph.max_rows == 128 and graph.eligible(128) and not graph.eligible(100)
    asked = (8, 57, 24, *PASSES)
    for rnd, n in enumerate(asked):
        _round(w, graph, n, rnd)
    assert went == [PASSES[n] for n in asked if n > 24] and all(geo.is_prefill_window(n, 1) for n in went)
    assert _counted(grs, 2, len(went)) == {k: (2, len(went)) for k in grs} and graph.state.abort_word() == 0 and not w.world.errors


@pytest.mark.parametrize("seats", [1, 4])
def test_where_a_pass_begins(folder, seats, monkeypatch):
    few = 16 if seats == 1 else 24
    monkeypatch.delenv(S.ENV_READ)
    sa = launch(folder, seats)
    rungs = frozenset(fr.ladder_for_seats(sa))
    assert (fr.decode_rows(sa), fr.pass_above(sa)) == (128, few) and {n: fr.pass_rows(n, 128, rungs) for n in PASSES} == PASSES
    for n in range(few + 1, 400):
        assert fr.window_class(fr.pass_rows(n, 128, rungs), 1, 128, rungs) == "prefill" and fr.pass_rows(n, 128, rungs) - n <= 65 - few
    fr.note_pass_above(few)
    assert fr.few_rows(128) == few and fr.few_rows(8) == 8
    monkeypatch.setenv(S.ENV_READ, "0")
    assert fr.pass_above(sa) == fr.decode_rows(sa) == few, "nothing changes where no such rounds are recorded"
    other = launch(None)
    assert fr.pass_above(other) == fr.decode_rows(other)


# ---- the plan
def test_the_room_of_wider_rounds(monkeypatch):
    row = 129280 * 4 + 5120 * 4 * 4 + 2 * 3 * 8 * 256 * 4
    assert S.wider_rounds_mib(TEXT, 4) == S.wider_rounds_mib(TEXT, 2) == -(-(16 * (100 * 2 ** 20 // 8 + row)) // 2 ** 20) == 210
    assert S.wider_rounds_mib(TEXT, 1) == -(-(8 * (100 * 2 ** 20 // 8 + row)) // 2 ** 20) == 105, "a conversation alone has rounds of sixteen"
    monkeypatch.setenv(S.ENV_WIDE, "8")
    assert S.wider_rounds_mib(TEXT, 1) == 0 and S.wider_rounds_mib({}, 1) == 0 and S.wider_rounds_mib(TEXT, 4) == 210, "a conversation alone has rounds of eight, as they were"


def test_the_plan_has_an_item_for_them(folder, monkeypatch):
    """MUTANTS: the item without the post it is a part of (then nothing is taken from the experts); a start for one conversation pays."""
    monkeypatch.setattr(FP, "_MODEL_PROFILE", {})
    monkeypatch.setattr(formhp_loader_plan, "read_tensor_table", lambda path: [("head.weight", 1 << 20, "a"), ("embed.weight", 1 << 20, "a"), ("layers.0.attn.wq_a.trellis", 1 << 20, "a")])
    monkeypatch.setattr(fc, "ds41_passes", lambda path: fc.DS41_PASSES_SEEN)
    from flliper.srt.models import deepseek_v41_draft_experts as DE

    monkeypatch.setattr(DE, "chosen", lambda t, path: ([], "none")), monkeypatch.setattr(DE, "beside_bytes", lambda t, standing: 0)
    base = FP.FormHPPosts.measured_formb(mtp_gib=2.51, host_total_mib=32607, peer_total_mib=20480)
    took = {}
    monkeypatch.setenv(S.ENV_WIDE, "8")                          # (one conversation has rounds of eight: nothing to book for it)
    for talks in (None, 4):
        fc._ml5_plan_profile(fc.BootInputs(budgets_mib=(32607, 20480, 20480), card_names=("host", "peer1", "peer2"), drafter="mtp", model_dir=folder, seats=1, talks=talks))
        posts, _how = fc._measure_posts_ds41(base, folder)
        items = FP.host_runtime_items_gib(posts)
        took[talks] = posts.host_runtime_gib * 1024, *(items.get(n, 0.0) * 1024 for n in (fc.DS41_ROUNDS_ITEM, fc.DS41_DRAWS_ITEM, fc.DS41_TWOS_ITEM))
    mib, twos, block = S.wider_rounds_mib(TEXT, 4), 20, int(TEXT.get("dspark_block_size", 0))
    draws = [talks * block * TEXT["vocab_size"] * 4 / 2 ** 20 for talks in (1, 4)]                # (a row of sums a draft; the drafter with two conversations a launch, beside the one for all)
    assert took[None] == (pytest.approx(base.host_runtime_gib * 1024 + draws[0]), 0.0, pytest.approx(draws[0]), 0.0)
    assert took[4] == (pytest.approx(base.host_runtime_gib * 1024 + mib + draws[1] + twos), pytest.approx(mib), pytest.approx(draws[1]), twos)
    phases = dict(FP.model_profile()["host_item_phases"])
    assert phases == {fc.DS41_ROUNDS_ITEM: "capture", fc.DS41_READS_ITEM: "capture", fc.DS41_DRAWS_ITEM: "pools", fc.DS41_TWOS_ITEM: "capture"} and set(phases.values()) <= set(FP.PROFILE_PHASES)


@pytest.mark.parametrize("kept", [None, {2: 14.2, 3: 15.4, 4: 17.0, 6: 20.2, 8: 21.7}])
def test_a_width_nobody_has_timed_yet_is_taken_as_soon_as_it_pays(kept):
    """Rounds of twelve and sixteen have no time of their own at first, nor one kept from the last start: the line through the others' stands for them. MUTANT (a width without a time is left out): it never gets one."""
    pace = S.Pace([1, 2, 3, 4, 6, 8, 12, 16], start=S.Pace.GGUF if kept is None else S.Pace.by(kept, S.Pace.GGUF)[0])
    assert pace.best([0.98] * 15)[1] == 16 and pace.best([0.5] * 15)[1] <= 4
    for _ in range(80):
        for n, ms in (kept or {2: 14.2, 3: 15.4, 4: 17.0, 6: 20.2, 8: 21.7}).items():
            pace.took(n, ms)
    assert pace.best([0.98] * 15)[1] == 16 and 25.0 < pace.ms(12) < 30.0 < pace.ms(16) < 36.0
    for _ in range(60):
        pace.took(16, 30.0)
    assert 28.0 < pace.ms(16) < 34.0 and S.Pace.by({**{2: 14.2, 8: 21.7}, 16: 30.0}, S.Pace.GGUF)[1], "what the next start takes over knows the width, too"
