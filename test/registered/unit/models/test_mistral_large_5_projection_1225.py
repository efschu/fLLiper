# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PROJECTION on Mistral Large 5 (CPU): the published rank-1 edit of every weight that writes into the streams, as a strength per request.

The proof is a second model: the same random checkpoint with ``W' = W - s d d^T W`` written into ``wo``, ``w2``, ``shared_w2`` and ``up_proj`` must
compute what the unedited one computes at strength 1.0 -- block by block, through both ways a block can end (alone, or in one step with the next block's
reads) and through the forked mixer part. And the files: the author's two against each other, against the model's own numbers, and the loader against
the weights it finds."""
import copy
import json
import os
import sys
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import nc_ref as R  # noqa: E402

from flliper.srt import projection as prj  # noqa: E402
from flliper.srt.configs.mistral_large_5 import FFN_DENSE, FFN_MOE, FFN_NONE, mistral_large_5_config_from_params, parse_hybrid_layer_pattern  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.srt.models import mistral_large_5 as M  # noqa: E402
from flliper.srt.projection import artifact as art  # noqa: E402
from flliper.srt.projection import from_published_edit as fp  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

def _places(cfg):
    """A strength for every place but two: a block without an entry must stay as it is."""
    out = {}
    for b in parse_hybrid_layer_pattern(cfg.hybrid_layer_pattern):
        out[(b.idx, "mixer")] = 0.3 + 0.1 * b.idx
        if b.ffn != FFN_NONE:
            out[(b.idx, "ffn")] = 1.9 - 0.1 * b.idx
    out.pop((1, "mixer"))
    out.pop((2, "ffn"))
    return out


def _weights_of(blk, site):
    if site == "mixer":
        return {"wo": blk.mixer.wo}
    return {"w2": blk.mlp.w2} if blk.spec.ffn == FFN_DENSE else {"shared_w2": blk.moe.shared_w2, "up_proj": blk.moe.up_proj}


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    torch.manual_seed(0)
    torch.set_num_threads(2)
    params = R.small_params()
    cfg = mistral_large_5_config_from_params(params)
    model = M.MistralLarge5TextModel(cfg, dtype=torch.float32)
    M.load_checkpoint(model, R.random_weights(params, seed=11).items())
    d = torch.nn.functional.normalize(torch.randn(cfg.hidden_size, dtype=torch.float64, generator=torch.Generator().manual_seed(4)), dim=0)
    places, edited, layers = _places(cfg), copy.deepcopy(model), []
    for (b, site), s in sorted(places.items()):
        norms = {}
        for name, w in _weights_of(model.blocks[str(b)], site).items():
            norms[name] = float((d @ w.double()).norm())
            _weights_of(edited.blocks[str(b)], site)[name].data.copy_((w.double() - s * torch.outer(d, d @ w.double())).to(w.dtype))
        layers.append({"layer": b, "site": site, "tensor": "shared", "directions": 1, "reference_strength": s, "row_norms": norms})
    root = tmp_path_factory.mktemp("ml5prj")
    from safetensors.torch import save_file

    save_file({"shared": d.float()}, str(root / "directions.safetensors"))
    doc = {"format_version": 1, "projection": {"name": "abl", "tap_point": art.TAP_SUBLAYER, "compute_dtype": "float32", "max_scale": 1.5},
           "model": {"hidden_size": cfg.hidden_size, "layer_count": len(model.block_ids)}, "calibration": {"method": "published-rank-1-edit-v1"},
           "layers": layers, "artifacts": {"tensor_file": "directions.safetensors", "tensor_sha256": art.sha256_file(str(root / "directions.safetensors"))}}
    (root / "manifest.json").write_text(json.dumps(doc))
    return NS(cfg=cfg, model=model, edited=edited, places=places, manifest=str(root / "manifest.json"), doc=doc, d=d)


def _lm(made, body):
    """What the model runner hands over: the serving class, with the small body in it."""
    lm = NS(PROJECTION_TAP=M.MistralLarge5ForCausalLM.PROJECTION_TAP, model=body, config=made.cfg)
    lm.projection_weights = lambda: M.MistralLarge5ForCausalLM.projection_weights(lm)
    return lm


@pytest.fixture
def on(made, monkeypatch):
    monkeypatch.setenv(prj.MANIFEST_ENV, made.manifest)
    prj.reset_for_tests()
    prj.attach_model(_lm(made, made.model))
    yield made
    prj.reset_for_tests()


def _fb(*scales):
    return NS(forward_mode=ForwardMode.EXTEND, reqs=[NS(projection_scale=s) for s in scales], batch_size=len(scales))


def _run(body, fb, step=True, rows=9):
    ids = torch.randint(0, 97, (rows,), generator=torch.Generator().manual_seed(1))
    s = body.embed(ids)
    if not step:
        for i in body.block_ids:
            s = body.blocks[str(i)](s, forward_batch=fb)
        return s
    pre = None
    for j, i in enumerate(body.block_ids):
        nxt = body.blocks[str(body.block_ids[j + 1])] if j + 1 < len(body.block_ids) else None
        out = body.blocks[str(i)](s, nxt=nxt, pre=pre, forward_batch=fb)
        s, pre = (out, None) if nxt is None else out
    return s


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm())


@pytest.mark.parametrize("step", [True, False])
def test_strength_one_is_the_edited_checkpoint(on, step):
    want, plain = _run(on.edited, None, step), _run(on.model, None, step)
    got = _run(on.model, _fb(1.0), step)
    assert _rel(got, want) < 1e-4 and _rel(plain, want) > 0.05
    assert torch.equal(_run(on.model, _fb(0.0), step), plain)                       # strength 0: every bit
    assert 0.0 < _rel(_run(on.model, _fb(0.5), step), plain) < _rel(got, plain)


def test_the_forked_mixer_part_is_projected_too(on):
    rt, blk = prj.runtime(), next(on.model.blocks[str(i)] for i in on.model.block_ids if on.model.blocks[str(i)].spec.ffn == FFN_MOE and
                                  (on.model.blocks[str(i)].spec.idx, "mixer") in prj.runtime().layers)
    s = on.model.embed(torch.arange(5))
    x, _ = blk.start_reads(s)
    mixed = torch.randn_like(x)
    part = M._MixerPart(blk, s, x, lambda: mixed.clone(), _fb(1.0))
    part()
    d, g = rt.layers[(blk.spec.idx, "mixer")]
    by_hand = mixed - g * (mixed.float() @ d)[:, None] * d
    want = blk.mixer_conn.write_read_norm(s, by_hand, blk.ffn_conn, blk.ffn_norm, blk.eps, s.dtype)[0]
    assert _rel(part.out[0], want) < 1e-5
    assert _rel(part.out[0], blk.mixer_conn.write_read_norm(s, mixed, blk.ffn_conn, blk.ffn_norm, blk.eps, s.dtype)[0]) > 1e-3


def test_an_unsummed_update_is_projected_in_both_halves(on):
    idx = next(b for (b, site) in on.places if site == "ffn")
    blk, u, v = on.model.blocks[str(idx)], torch.randn(4, on.cfg.hidden_size), torch.randn(4, on.cfg.hidden_size)
    a, b = blk.projected((u.clone(), v.clone()), "ffn", _fb(1.0))
    one = blk.projected((u + v).clone(), "ffn", _fb(1.0))
    assert _rel(a + b, one) < 1e-5 and blk.projected((u, None), "ffn", _fb(0.0)) == (u, None)


def test_without_a_projection_the_block_does_not_look_at_the_batch(made):
    prj.reset_for_tests()
    assert torch.equal(_run(made.model, None), _run(made.model, NS()))


# ------------------------------------------------------------------------------------------------------------------------- the loader
def test_the_loader_asks_the_weights(made, monkeypatch):
    monkeypatch.setenv(prj.MANIFEST_ENV, made.manifest)
    prj.reset_for_tests()
    with pytest.raises(art.ArtifactError, match="edited already"):
        prj.attach_model(_lm(made, made.edited))
    other = copy.deepcopy(made.model)
    for b in other.blocks.values():
        b.mixer.wo.data.mul_(1.4)
    with pytest.raises(art.ArtifactError, match="another model"):
        prj.attach_model(_lm(made, other))
    assert prj.runtime() is None
    with pytest.raises(art.ArtifactError, match="does not apply"):
        prj.attach_model(NS(PROJECTION_TAP=art.TAP))
    rt = prj.attach_model(_lm(made, made.model))
    assert set(rt.layers) == set(made.places) and len({id(d) for d, _ in rt.layers.values()}) == 1       # one direction on the card, not one a place
    prj.reset_for_tests()


def test_a_partner_card_keeps_the_trunk_on_the_meta_device_and_has_no_projection(made, monkeypatch):
    monkeypatch.setenv(prj.MANIFEST_ENV, made.manifest)
    prj.reset_for_tests()
    with torch.device("meta"):
        peer = M.MistralLarge5TextModel(made.cfg, dtype=torch.float32)
    assert prj.attach_model(_lm(made, peer)) is None and prj.runtime() is None
    prj.reset_for_tests()


def test_a_weight_that_cannot_be_asked_yet_is_no_refusal(made, monkeypatch):
    monkeypatch.setenv(prj.MANIFEST_ENV, made.manifest)
    prj.reset_for_tests()
    lm = _lm(made, made.model)
    w, *rest = lm.projection_weights()

    def no(x):
        raise RuntimeError("not materialised")
    w[(0, "mixer")] = {"wo": (w[(0, "mixer")]["wo"][0], no)}
    assert prj.attach_sublayers(w, *rest) is prj.runtime() is not None
    del w[(0, "mixer")]
    with pytest.raises(art.ArtifactError, match="has no mixer"):
        prj.attach_sublayers(w, *rest)
    prj.reset_for_tests()


@pytest.mark.parametrize("change,why", [
    (lambda d: d["layers"][0].update(site="attn"), "site"),
    (lambda d: d["layers"].append(dict(d["layers"][0])), "twice"),
    (lambda d: d["layers"][0].update(tensor="other"), "tensor"),
    (lambda d: d["layers"][0].update(row_norms={"wo": 0.0}), "row_norms"),
    (lambda d: d["projection"].update(tap_point=art.TAP), "site"),
])
def test_a_broken_manifest_is_refused(made, tmp_path, change, why):
    import shutil

    shutil.copytree(os.path.dirname(made.manifest), tmp_path / "a")
    doc = json.loads(json.dumps(made.doc))
    change(doc)
    (tmp_path / "a" / "manifest.json").write_text(json.dumps(doc))
    with pytest.raises(art.ArtifactError, match=why):
        art.read_manifest(str(tmp_path / "a"))


# ------------------------------------------------------------------------------------------------------------------------- the author's files
PATTERN = "M-*EM*E"          # blocks: 0 dense (sublayers 0, 1), 1 MoE (2, 3), 2 no FFN (4), 3 MoE (5, 6)
LINES = ["layers.1.ffn.ffn.w2.weight s=1.5000 before=1.20000 after=0.60000 ideal=0.60000",
         "layers.2.shared_experts.w2.weight s=1.6000 before=0.80000 after=0.48000 ideal=0.48000",
         "layers.2.routed_expert_up_proj.weight s=1.6000 before=0.40000 after=0.24000 ideal=0.24000",
         "layers.4.attention.wo.weight s=0.7000 before=0.90000 after=0.27000 ideal=0.27000",
         "layers.5.attention.wo.weight s=0.8000 before=0.70000 after=0.14000 ideal=0.14000"]


def _edit(path, blocks=(0, 1, 2, 3), kinds=("ffn", "ffn", "mix", "mix"), scales=(1.5, 1.6, 0.7, 0.8), lines=LINES):
    q = np.random.default_rng(0).standard_normal((16, 1)).astype(np.float32)
    os.makedirs(path, exist_ok=True)
    np.savez(os.path.join(path, "abliteration-edit.npz"), Q=q / np.linalg.norm(q), blocks=np.array(blocks), kinds=np.array(kinds), scales=np.array(scales, dtype=np.float32))
    with open(os.path.join(path, "bake-stats.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    return str(path)


def test_the_authors_files_become_an_artifact(tmp_path):
    (tmp_path / "params.json").write_text(json.dumps({"dim": 16, "moe": {"hybrid_layer_pattern": PATTERN}}))
    assert fp.main(["--edit", _edit(tmp_path / "e"), "--params", str(tmp_path / "params.json"), "--out", str(tmp_path / "o")]) == 0
    m = art.read_manifest(str(tmp_path / "o"))
    assert [(x.layer, x.site, round(x.strength, 3), dict(x.row_norms)) for x in m.layers] == [
        (0, "ffn", 1.5, {"w2": 1.2}), (1, "ffn", 1.6, {"shared_w2": 0.8, "up_proj": 0.4}), (2, "mixer", 0.7, {"wo": 0.9}), (3, "mixer", 0.8, {"wo": 0.7})]
    assert m.layer_count == 4 and m.hidden_size == 16


@pytest.mark.parametrize("kw,why", [
    (dict(lines=LINES[:-1]), "without a weight's figure"),
    (dict(lines=[LINES[0], *LINES[2:]]), "only a part"),
    (dict(lines=[*LINES, "layers.3.shared_experts.w2.weight s=1.6000 before=0.80000 after=0.48000 ideal=0.48000"]), "no such weight"),
    (dict(scales=(1.5, 1.4, 0.7, 0.8)), "the edit says"),
    (dict(lines=[LINES[0].replace("ideal=0.60000", "ideal=0.90000"), *LINES[1:]]), "is not ideal"),
    (dict(blocks=(0, 1, 2, 2), kinds=("ffn", "ffn", "mix", "mix")), "twice"),
])
def test_files_that_disagree_are_refused(tmp_path, kw, why):
    with pytest.raises(ValueError, match=why):
        fp.read_edit(_edit(tmp_path / "e", **kw), PATTERN)
