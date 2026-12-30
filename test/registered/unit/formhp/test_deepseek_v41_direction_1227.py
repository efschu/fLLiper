"""deepseek_v41_direction: directions are made on the running server -- what a prompt leaves, new directions under a recorded round, the figures of the manifest -- and the projection behind the
experts (site ``ffn``), on the small model of test_deepseek_v41_projection_1227."""
import json

import pytest
import torch
from safetensors.torch import save_file

import test_deepseek_v41_projection_1227 as P
from flliper.srt import projection as prj
from flliper.srt.model_executor.forward_batch_info import ForwardMode
from flliper.srt.models import deepseek_v41_direction as DR
from flliper.srt.projection import artifact as art
from test_deepseek_v41_projection_1227 import _no_card_records_nothing, torch_forms  # noqa: F401


@pytest.fixture
def served(tmp_path, monkeypatch):
    m = P.weights()[0]
    monkeypatch.setenv(prj.MANIFEST_ENV, DR.placeholders(str(tmp_path / "start"), P.HID, m.cfg.layers))
    monkeypatch.setenv(DR.ENV, str(tmp_path / "bench"))
    prj.reset_for_tests()

    def make(**kw):
        me = P.Served(*P.weights(), **kw)
        me.trunk.packed.update({f"layers.{l}.ffn.shared_experts.w2": {"trellis": torch.empty((me.text.get(f"layers.{l}.ffn.shared_experts.w2").shape[0] // 16, P.HID // 16, 48), dtype=torch.int16)}
                                for l in range(m.cfg.layers)})
        me._bench = DR.bench(me)
        assert set(prj.attach_model(me).layers) == {(l, s) for l in range(m.cfg.layers) for s in ("mixer", "ffn")}
        return me

    yield make
    prj.reset_for_tests()


def _live(me, v):
    save_file({f"layer_{l:06d}": x.cpu().contiguous() for l, x in v.items()}, me._bench.dir + "/live.safetensors")


@pytest.mark.parametrize("wide", [1, 0], ids=["fixed round", "sequence form"])
def test_what_both_sublayers_write_loses_the_live_direction(served, wide):
    """MUTANT (the experts' site not asked for): what the ffn writes keeps it."""
    me, seen, real = served(wide=wide), [], None
    real = me.text.projected

    def watched(l, upd, site="mixer"):
        was = upd.clone()
        out = real(l, upd, site)
        seen.append((l, site, was, out.clone()))
        return out

    me.text.projected = watched
    where = [rt[0].data_ptr() for rt in prj.runtime().layers.values()]
    for v in ({}, {2: P.direction(2), 5: P.direction(5) * 0.5 ** 0.5}):                       # none; whole strength in block 2, half in block 5
        _live(me, v)
        del seen[:]
        me.answer(1.0, tokens=2)
        assert len(seen) == 3 * 2 * me.cfg.layers and [rt[0].data_ptr() for rt in prj.runtime().layers.values()] == where
        for l, site, was, got in seen:
            if l not in v:
                assert torch.equal(got, was), (l, site)
            else:
                d, g = P.direction(l), {2: 1.0, 5: 0.5}[l]
                assert torch.allclose(got, was - g * (was @ d)[:, None] * d, atol=1e-5 * float(was.norm(dim=-1).max())), (l, site)


def test_a_prompt_leaves_its_last_token_and_a_long_one_nothing(served, tmp_path, monkeypatch):
    me = served()
    want = []
    monkeypatch.setattr(me._bench, "_tap", lambda kind, l, x, old=me._bench._tap: (want.append(x[-1].to(torch.float16).cpu()) if kind == "h" else None, old(kind, l, x))[1])
    me.serve(ForwardMode.EXTEND, (0, 0.0, 0, P.IDS[:20]))
    got = torch.load(tmp_path / "bench" / "tap-00000.pt")
    assert got["ids"].tolist() == P.IDS[:20].tolist() and got["h"].shape == (me.cfg.layers, me.cfg.hc, P.HID) and torch.equal(got["h"], torch.stack(want)) and me.text.tap is None
    me.serve(ForwardMode.DECODE, (0, 0.0, 20, P.IDS[20:21]))                                   # a token of the answer
    monkeypatch.setattr(DR, "SHORT", 10)
    me.serve(ForwardMode.EXTEND, (1, 0.0, 0, P.IDS[:20]))
    assert len(list((tmp_path / "bench").glob("tap-*.pt"))) == 1


def test_the_artifact_of_the_live_directions_is_taken_by_a_start(served, tmp_path, monkeypatch):
    me = served()
    v = {l: P.direction(l) for l in (2, 5)}
    (tmp_path / "bench" / "norms.want").touch()
    _live(me, v)
    want = me.answer(1.0)
    norms = json.loads((tmp_path / "bench" / "norms.json").read_text())
    assert {(x["layer"], x["site"]) for x in norms} == {(l, s) for l in (2, 5) for s in ("mixer", "ffn")} and all(x["row_norms"] for x in norms)
    path = DR.write_artifact(str(tmp_path / "art"), {l: 3.0 * d.cpu() for l, d in v.items()}, 1.0, {"mixer": [2, 5], "ffn": [2, 5]}, P.HID, me.cfg.layers, {"source": "test"}, norms)
    assert len(art.read_manifest(path).layers) == 4
    monkeypatch.setenv(prj.MANIFEST_ENV, path)
    monkeypatch.delenv(DR.ENV)
    prj.reset_for_tests()
    again = P.Served(me.text, me.trunk.embed)                  # the same weights: the small model draws them in the order they are first asked for, a second one is another model
    again.trunk.packed.update({k: x for k, x in me.trunk.packed.items() if "shared_experts" in k})
    assert DR.bench(again) is None and prj.attach_model(again) is not None                     # the start's own check of |d.W| passes
    assert P._same(again.answer(1.0), want) or float(P._off(again.answer(1.0), want).median()) < 1e-5
