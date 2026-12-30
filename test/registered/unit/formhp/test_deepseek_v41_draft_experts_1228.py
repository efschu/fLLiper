"""DeepSeek-V4.1's drafter with a part of its experts (models/deepseek_v41_draft_experts): which stay, that its router picks among them alone, that the count behind the rounds' line is of all, and that the plan gives
what the others took to the text model's experts."""
import copy
import types

import pytest
import torch
from test_deepseek_v41_ahead_1227 import make_toy
from test_deepseek_v41_step_1227 import DEV, HID, VOCAB

from flliper.srt.models import deepseek_v41_draft_experts as DE
from flliper.srt.models.deepseek_v41_dspark import Drafter
from flliper.srt.models.deepseek_v41_server import DeepseekV41ForCausalLM as M

MODEL = {"num_nextn_predict_layers": 3, "dspark_n_routed_experts": 128, "dspark_num_experts_per_tok": 3}


def test_what_stays_without_a_count(monkeypatch):
    """The first list: what start 56 missed, then Basalt's order; more of them than the count will ask for. A checkpoint nobody has a list of keeps all until it is counted."""
    assert [sorted(r) for r in DE.RANKING] == [list(range(128))] * 3 and all(len(set(s)) == len(s) and not set(s) & set(r[:32]) for s, r in zip(DE.SEEN, DE.RANKING))
    monkeypatch.delenv(DE.ENV, raising=False)
    keep, why = DE.kept(MODEL)
    assert [len(k) for k in keep] == list(DE.FIRST) and all(set(s) | set(r[:32]) <= set(k) and list(k) == sorted(k) for k, s, r in zip(keep, DE.SEEN, DE.RANKING)) and "99%" in why and "too few" in why
    for asked, n in (("64", 64), ("1", 3), ("0", 128), ("128", 128), ("500", 128), ("100%", 128)):
        monkeypatch.setenv(DE.ENV, asked)
        assert [len(k) for k in DE.kept(MODEL)[0]] == [n] * 3
    monkeypatch.setenv(DE.ENV, "32")
    assert DE.kept({**MODEL, "dspark_n_routed_experts": 64})[0] == (tuple(range(64)),) * 3 and DE.kept({"num_nextn_predict_layers": 3})[0] == ((),) * 3
    keep, e = DE.kept(MODEL)[0], DE.SEEN[1]
    assert DE.stays(f"mtp.1.ffn.experts.{e[0]}.w1.trellis", keep) and not DE.stays(f"mtp.1.ffn.experts.{DE.RANKING[1][31]}.w1.trellis", keep)
    assert all(DE.stays(n, keep) for n in ("mtp.1.ffn.gate.weight", "mtp.1.ffn.shared_experts.w1.trellis", "mtp.2.markov_head.markov_w1.weight", "mtp.0.attn.wo_a.slice.3.suh"))


def test_every_block_keeps_what_holds_its_picks(monkeypatch):
    """The least experts with 99 % of a block's picks, as many as that takes; a number asked for holds for every block."""
    monkeypatch.delenv(DE.ENV, raising=False)
    flat, steep = [0.0] * 28 + [DE.ENOUGH / 100.0] * 100, [0.0] * 128
    steep[7], steep[90], steep[3], steep[1] = 0.9 * DE.ENOUGH, 0.08 * DE.ENOUGH, 0.015 * DE.ENOUGH, 0.005 * DE.ENOUGH
    lone = [0.0] * 128
    lone[5] = 2.0 * DE.ENOUGH
    keep, why = DE.kept(MODEL, [flat, steep, lone])
    assert [len(k) for k in keep] == [99, 3, 3] and set(keep[0]) < set(range(28, 128)) and keep[1] == (3, 7, 90) and 5 in keep[2] and f"by {DE.ENOUGH} picks" in why
    assert DE.kept({**MODEL, "num_nextn_predict_layers": 2}, [flat, steep])[0] == keep[:2]                              # (counted: no list needed)
    assert [len(k) for k in DE.kept(MODEL, [flat, [0.99 * v for v in steep], lone])[0]] == list(DE.FIRST)              # (one block has too few)
    monkeypatch.setenv(DE.ENV, "4")
    assert [len(k) for k in DE.kept(MODEL, [flat, steep, lone])[0]] == [4] * 3 and DE.kept(MODEL, [flat, steep, lone])[0][1] == (1, 3, 7, 90)


def test_the_next_start_chooses_by_what_this_one_counted(monkeypatch, tmp_path):
    """Through the file, under the checkpoint's name; nobody else's entry is touched, a broken file is no file, and the plan and the loader of one start read the same."""
    import json

    monkeypatch.delenv(DE.ENV, raising=False), monkeypatch.setenv("FLLIPER_PDFLIP_EVIDENCE_DIR", str(tmp_path / "e")), monkeypatch.setattr(DE, "_CHOSEN", {})
    dirs = [tmp_path / n for n in ("one", "two")]
    for d in dirs:
        d.mkdir(), (d / "config.json").write_text(json.dumps({"text_config": MODEL, "name": d.name})), (d / "model.safetensors.index.json").write_text("{}")
    first = DE.chosen(MODEL, str(dirs[0]))
    assert [len(k) for k in first[0]] == list(DE.FIRST)

    def serve(d, texts, rounds=4):
        sh = DE.shelf(str(d))
        monkeypatch.setattr(sh, "_timer", object())                                                                      # (written below, not by a thread)
        picks, count = DE.Picks(first[0], 128, 3, [None] * 3, "cpu", sh), torch.zeros((3, 128))
        for text, experts in enumerate(texts):
            for _ in range(rounds):
                count[:, experts] += 3840 / len(experts)
                picks.learn(count.flatten().double().tolist(), text)
        assert sh.write()
        return picks.picks

    one = serve(dirs[0], [[1, 2, 3, 4]], rounds=40)[0]
    assert 2 * DE.TEXT < sum(one) < DE.ENOUGH and DE.chosen(MODEL, str(dirs[0])) is first                              # (20 texts' worth of one text: counted like less than four)
    monkeypatch.setattr(DE, "_CHOSEN", {})
    assert [len(k) for k in DE.chosen(MODEL, str(dirs[0]))[0]] == list(DE.FIRST)
    serve(dirs[1], [[9, 10, 11]])
    got = serve(dirs[0], [[1, 2, 3, 4], [5, 6], [100, 2, 7]])
    monkeypatch.setattr(DE, "_CHOSEN", {})
    assert DE.chosen(MODEL, str(dirs[0]))[0] == ((1, 2, 3, 4, 5, 6, 7, 100),) * 3 and [len(k) for k in DE.chosen(MODEL, str(dirs[1]))[0]] == list(DE.FIRST)
    assert DE.learned(DE.shelf(str(dirs[0])), 3, 128) == [[round(v, 1) for v in r] for r in got] and DE.learned(DE.shelf(str(dirs[0])), 3, 64) == [[0.0] * 64] * 3
    many = serve(dirs[0], [[t] for t in range(100)])[0]
    assert abs(sum(many) - DE.FULL) < 1.0 and many[99] > 1.05 * many[40] > 0                                            # (the old ones fade)
    (tmp_path / "e" / "ds41-draft-experts.json").write_text("{")
    monkeypatch.setattr(DE, "_CHOSEN", {})
    assert [len(k) for k in DE.chosen(MODEL, str(dirs[0]))[0]] == list(DE.FIRST) and DE.shelf("") is None and DE.shelf(str(tmp_path / "none")) is None


@pytest.mark.parametrize("few", [True, False])
def test_what_would_be_picked_is_counted_by_a_router_in_16_bits(monkeypatch, few):
    """The whole router as the checkpoint has it, for a round's rows and for more of them (or with a round's kernels switched off)."""
    from flliper.srt.models import deepseek_v41 as D
    from flliper.srt.models import deepseek_v41_kernels as K

    monkeypatch.setattr(D, "small", lambda x: few), monkeypatch.setattr(K, "score", lambda x, w: x @ w.float().T), monkeypatch.setattr(K, "route", lambda s, b, k, scale: (s.topk(k, -1).indices, None))
    g = torch.Generator().manual_seed(4)
    w, x = torch.randn((8, 16), generator=g, dtype=torch.float32).half(), torch.randn((20, 16), generator=g, dtype=torch.float32)
    picks = DE.Picks([(1, 2)], 8, 2, [w], "cpu")
    picks.hear(0, x, torch.zeros((20, 2), dtype=torch.int64))
    want = torch.zeros(8).scatter_add_(0, (x @ w.float().T).topk(2, -1).indices.flatten(), torch.ones(40))
    assert picks.count[0].tolist() == want.tolist()


@pytest.mark.skipif(DEV != "cpu", reason="torch's own arithmetic against itself")
def test_the_router_picks_among_those_that_stay(monkeypatch):
    """The drafter with three of a block's experts proposes what one with all of them would whose router never picks the others; what is counted is what the router would pick if all were there."""
    toy = make_toy()
    text, emb, w = toy
    N, k, blocks = text.cfg.experts, 2, 2
    monkeypatch.setattr(DE, "RANKING", (tuple(reversed(range(N))), (1, 0, *range(2, N)))), monkeypatch.setattr(DE, "SEEN", ((),) * 2), monkeypatch.setenv(DE.ENV, "3")
    set_ = dict(dspark_block_size=5, num_nextn_predict_layers=blocks, dspark_num_experts_per_tok=k, dspark_n_routed_experts=N, dspark_target_layer_ids=[5, 6, 7], dspark_noise_token_id=1)
    keep = DE.kept(set_)[0]
    assert N > 3 and keep == ((N - 3, N - 2, N - 1), (0, 1, 2))
    ex = torch.randn((blocks, N, HID, HID), generator=torch.Generator().manual_seed(8)) / HID ** 0.5
    run = lambda e, x, ids, p: torch.einsum("tkh,tk->th", torch.einsum("th,tkho->tko", x.float(), e[ids]), p)  # noqa: E731
    gates = {f"mtp.{i}.ffn.gate.{p}": w.get(f"mtp.{i}.ffn.gate.{p}").clone() for i in range(blocks) for p in ("weight", "bias")}
    for i in range(blocks):
        gates[f"mtp.{i}.ffn.gate.bias"].zero_()                                   # (as in the checkpoint)
    never = {n: t.clone() for n, t in gates.items()}
    for i, there in enumerate(keep):
        never[f"mtp.{i}.ffn.gate.bias"][[e for e in range(N) if e not in there]] = -torch.inf
    cut = dict(gates)
    whole = DE.cut_routers(cut, keep)
    assert all(torch.equal(a, gates[f"mtp.{i}.ffn.gate.weight"]) for i, a in enumerate(whole)) and cut["mtp.0.ffn.gate.weight"].shape == (3, HID) and cut["mtp.1.ffn.gate.bias"].shape == (3,)

    def made(plain, keep, experts, routers):
        t = copy.copy(text)
        t.get = t.raw = lambda n: plain[n] if n in plain else w.get(n)
        picks = DE.Picks(keep, N, k, routers, DEV)

        def routed(i, x, ids, p):
            picks.hear(i, x, ids)
            return run(experts[i], x, ids, p)

        return Drafter(t, set_, routed, lambda ids: emb[ids], 6), picks

    all_ = (tuple(range(N)),) * blocks
    (a, pa), (b, pb), (c, pc) = made(never, all_, ex, whole), made(cut, keep, [ex[i][list(there)] for i, there in enumerate(keep)], whole), made(gates, all_, ex, whole)
    rows, other = torch.randn((60, 3 * HID), generator=torch.Generator().manual_seed(9)), 0
    for at in range(0, 56, 7):
        for d in (a, b, c):
            d.read(rows[at: at + 7], torch.arange(at, at + 7))
        x, y, z = (d.propose(torch.tensor([at % VOCAB]), torch.tensor([at + 7])) for d in (a, b, c))
        assert torch.equal(x[0], y[0]) and torch.allclose(x[1], y[1], atol=1e-6)
        other += int(not torch.equal(x[0], z[0]))
    assert other                                                                  # (the others do count for something in the toy)
    assert pb.count.sum() == pc.count.sum() == 8 * 5 * k * blocks and torch.equal(pb.count[0], pc.count[0])      # (the first block reads the same rows whoever stays)
    gone = [[e for e in range(N) if e not in there] for there in keep]
    assert all(not pa.count[i][gone[i]].any() for i in range(blocks)) and pb.count[0][gone[0]].any()
    line = pb.said(pb.count.flatten().double().tolist())
    share = 100.0 * float(pb.count[0][list(keep[0])].sum()) / float(pb.count[0].sum())
    assert line.startswith(f"of {8 * 5 * k * blocks} picks") and f"3/3 that stand here hold {share:.1f} / " in line
    need = [DE.places(r, 0.95) for r in pb.count.tolist()]
    assert f"95 % {need[0]}/{need[1]}," in line and all(sum(sorted(r)[-n:]) >= 0.95 * sum(r) > sum(sorted(r)[-n + 1:]) for r, n in zip(pb.count.tolist(), need) if n > 1)
    assert "hold 100.0 / 100.0 %" in pc.said(pc.count.flatten().double().tolist()) and pb.said([0.0] * (N * blocks)) == ""
    heard = pb.count.flatten().double().tolist()
    pb.learn(heard)
    assert f"hold {share:.1f} / " in pb.said(heard) and "of the 0 since the last line" in pb.said(heard)


def test_the_count_goes_with_the_proposals():
    """Behind the proposals' words, which are read as before."""
    d = types.SimpleNamespace(block=5, read=lambda *a: None, propose=lambda token, pos, talk: (torch.arange(5) + int(token), torch.full((5,), 0.25)))
    picks = types.SimpleNamespace(count=torch.arange(12).view(3, 4))
    me = types.SimpleNamespace(drafter=d, round_tapped=None, round_pos=None, round_talk=torch.zeros(6, dtype=torch.int64), next_token=torch.tensor([40]), next_pos=torch.tensor([3]), draft_ids=torch.zeros(5, dtype=torch.int64), fixed=types.SimpleNamespace(talks=1), draft_sure=torch.zeros(5),
                               _told=torch.zeros(11 + 12, dtype=torch.float64), draft_embeds=None, draft_lost=0, draft_picks=picks)
    me._tell, me.proposals_for = lambda: M._tell(me), lambda told, parts: M.proposals_for(me, told, parts)
    M._draft(me)
    assert M.proposals(me, me._told) == ([40, 41, 42, 43, 44], [0.25] * 5) and me._told[11:].tolist() == list(range(12))


def test_the_room_of_the_others_is_the_text_model_s(monkeypatch):
    """The plan books of the drafter what the loader reads, by the headers' bytes, and buys experts of the text model with all of the rest: less than one expert's bytes lie idle, no other card's share moves, and the
    processor's RAM holds so many fewer."""
    import flliper.srt.formhp_loader_plan as LP
    import flliper.srt.formhp_model_geometry as MG
    from flliper.srt import formhp_construct as FC
    from flliper.srt import formhp_plan as FP

    one = {"w1.trellis": 320 * 144 * 48 * 2, "w3.trellis": 320 * 144 * 48 * 2, "w2.trellis": 144 * 320 * 48 * 2, **{f"{w}.{p}": 2 * n for w, a, b in (("w1", 5120, 2304), ("w3", 5120, 2304), ("w2", 2304, 5120))
                                                                                                                    for p, n in (("suh", a), ("svh", b))}}      # (3 bits a weight, as in the checkpoint)
    table = [(f"mtp.{s}.ffn.experts.{e}.{n}", b, "x") for s in range(3) for e in range(128) for n, b in one.items()] + [(f"mtp.{s}.ffn.gate.weight", 1310720, "x") for s in range(3)]
    text = dict(num_hidden_layers=40, sliding_window=128, head_dim=512, index_head_dim=128, hidden_size=5120, compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3, kv_source_layer_ids=[2, 8, 14, 20], **MODEL)
    monkeypatch.setattr(LP, "read_tensor_table", lambda d: table), monkeypatch.setattr(MG, "read_config", lambda d: {"text_config": text})
    mib, geo = (32607, 20480, 20480, 16144, 16144), FP.FormHPExpertGeometry(num_experts=384, num_layers=40, expert_layer_bytes=11103744)
    cards = [FP.FormHPCard(rank=i, name=f"c{i}", budget_mib=m, role="peer" if i else "host") for i, m in enumerate(mib)]

    def plan(asked):
        monkeypatch.setenv(DE.ENV, asked)
        posts = FC._measure_posts_ds41(FP.FormHPPosts.section_2_3(mtp_gib=0.0), "a model")[0]
        return posts.mtp_gib * 2**30, FP.solve_form_hp(cards, posts, geo, drafter="mtp")

    (all_, a), (some, b) = plan("0"), plan("32")
    expert = sum(one.values())
    count, rows = 3 * 128 * 8, 3 * 32 * 5121 * 4                                    # (the routers' picks; the routers' rows of those that stay)
    assert expert == 13315584 and round(all_) == 384 * expert + 3 * 1310720 + count and round(all_ - some) == 3 * 96 * expert - rows
    more, room = b.expert_layers[0] - a.expert_layers[0], 3 * 96 * expert - rows
    assert 0 <= room + a.expert_bytes[0] % geo.expert_layer_bytes - more * geo.expert_layer_bytes < geo.expert_layer_bytes and more in (345, 346) and b.expert_bytes[0] - a.expert_bytes[0] in (room - 1, room, room + 1)
    assert a.expert_layers[1:] == b.expert_layers[1:]
    monkeypatch.setenv("FLLIPER_DS41_DRAFTS", "0")
    assert plan("32")[0] == 0.0
