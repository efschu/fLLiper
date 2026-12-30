# SPDX-License-Identifier: Apache-2.0
"""formhp-pf2bswmm-1110: every PF2b episode refused with "place swap refused: StageWeightMismatch: the host has no module at
'model.language_model.layers.0.attn'" (boot 7xc4d, 20 of 20 episodes).

Cause: the place swap's dense sources were collected at the CHECKPOINT-style prefixes the construction sites hand to ``skip_on_worker``
(``<layer>.attn`` for the hyper-connection, ``<layer>`` for the PLE, ``<layer>.self_attn.qkv_proj`` for a projection that sits directly on the
layer, ...) against ``inner`` (model_runner.model.model) -- not against the module paths the worker's shells have
(``model.named_modules()`` of ``model_runner.model``). Now the host resolves the paths from its own module tree (owner.<attr> identity).

Pinned here, CPU, over a scale model with the REAL names (the construction goes through the real ``skip_on_worker`` as host and as worker,
48 layers, full attention every 4th, QSA indexer, PLE on some layers, both hyper-connections, q/k norm):
  * the real construction sites (AST of qwen3_5.py / qwen4_exp.py) all pass owner=self + an attr that the class assigns -- and the site table
    below is exactly the sites in the source (a new stage site forces this test to be extended);
  * host paths == worker shell paths for ALL 48 layers; dense_need over the 3-card plan collects every site with tensors;
  * the worker materializes + loads what the host collected (StageEpisode.enter, stagesvc.load_dense_by_path), parameterless sites
    (RadixAttention) need no manifest entry, a module with tensors and no entry is a named mismatch;
  * MUTANTS (red): the old prefix paths ("fixed attn assumption"), the host tree taken at ``inner``.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import ast
import pathlib

import pytest
import torch
from torch import nn

from flliper.srt import form_a_construction as FA
from flliper.srt import formhp_pf2b_episode as EP
from flliper.srt import formhp_pf2b_shells as SH
from flliper.srt import formhp_pf2b_stagesvc as SV
from flliper.srt import formhp_pf2b_swapbuild as SB
from flliper.srt import formhp_pf2b_xfer as X

SRT = pathlib.Path(SB.__file__).parent
NL = 48
DT = torch.bfloat16
INTERVAL = 4
PLE_LAYERS = (0, 5, 17, 30, 47)

#: (class, kind, attr) of every stage site of the model sources; the AST test pins this table to the code
SITES = {
    ("Qwen3_5LinearDecoderLayer", "linear_attn", "linear_attn"),
    ("Qwen3_5AttentionDecoderLayer", "self_attn", "qkv_proj"),
    ("Qwen3_5AttentionDecoderLayer", "o_proj", "o_proj"),
    ("Qwen3_5AttentionDecoderLayer", "self_attn", "attn"),
    ("Qwen3_5AttentionDecoderLayer", "norm", "q_norm"),
    ("Qwen3_5AttentionDecoderLayer", "norm", "k_norm"),
    ("Qwen4ExpAttentionDecoderLayer", "self_attn", "indexer"),
    ("Qwen4ExpLayerExtensionMixin", "ple", "ple"),
    ("Qwen4ExpLayerExtensionMixin", "hyper_connection", "attn_hyper_connection"),
    ("Qwen4ExpLayerExtensionMixin", "hyper_connection", "mlp_hyper_connection"),
}


def _ast_sites():
    found, assigned = set(), set()
    for fn in ("models/qwen3_5.py", "models/qwen4_exp.py"):
        tree = ast.parse((SRT / fn).read_text())
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for n in ast.walk(cls):
                if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == "self":
                    assigned.add((cls.name, n.attr))
                if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "skip_on_worker"):
                    continue
                kind = n.args[0].value if n.args and isinstance(n.args[0], ast.Constant) else None
                prefix = n.args[1] if len(n.args) > 1 else None
                if kind not in SH.STAGE_KINDS or (isinstance(prefix, ast.Constant)):    # the model-level mixer (constant prefix) has no layer
                    continue
                kw = {k.arg: k.value for k in n.keywords}
                owner, attr = kw.get("owner"), kw.get("attr")
                assert isinstance(owner, ast.Name) and owner.id == "self", f"{fn}:{n.lineno}: {kind} site without owner=self"
                assert isinstance(attr, ast.Constant) and isinstance(attr.value, str), f"{fn}:{n.lineno}: {kind} site without attr"
                found.add((cls.name, kind, attr.value))
    return found, assigned


def test_the_real_construction_sites_pass_owner_and_attr():
    found, assigned = _ast_sites()
    assert found == SITES
    for cls, _kind, attr in found:
        assert (cls, attr) in assigned, f"{cls} never assigns self.{attr}: the site would not resolve"


# ---------------------------------------------------------------------------------------------------------------------------------------------
# a scale model with the real names
# ---------------------------------------------------------------------------------------------------------------------------------------------

def _is_attn(i: int) -> bool:
    return i % INTERVAL == INTERVAL - 1


def _mk(attr: str, i: int) -> nn.Module:
    m = nn.Module()
    if attr == "attn":                                   # the RadixAttention: no tensors
        return m
    g = torch.Generator().manual_seed(i * 31 + len(attr))
    m.weight = nn.Parameter(torch.randn(3, 4, generator=g))
    if attr in ("q_norm", "k_norm"):
        m.register_buffer("gemma_weight", torch.randn(3, generator=g), persistent=False)
    if attr == "linear_attn":
        m.conv = nn.Conv1d(2, 2, 3)
    return m


def _prefixes(i: int):
    L = f"model.language_model.layers.{i}"
    return {"linear_attn": f"{L}.linear_attn", "qkv_proj": f"{L}.self_attn.qkv_proj", "o_proj": f"{L}.self_attn.o_proj", "attn": f"{L}.self_attn.attn",
            "q_norm": f"{L}.self_attn.q_norm", "k_norm": f"{L}.self_attn.k_norm", "indexer": f"{L}.self_attn.indexer", "ple": L,
            "attn_hyper_connection": f"{L}.attn", "mlp_hyper_connection": f"{L}.mlp"}


class Layer(nn.Module):
    def __init__(self, i: int):
        super().__init__()
        self.layer_id = i
        cls = {"Qwen4ExpLayerExtensionMixin"} | ({"Qwen3_5AttentionDecoderLayer", "Qwen4ExpAttentionDecoderLayer"} if _is_attn(i) else {"Qwen3_5LinearDecoderLayer"})
        pre = _prefixes(i)
        for c, kind, attr in sorted(SITES):
            if c not in cls or (attr == "ple" and i not in PLE_LAYERS):
                continue
            ph = FA.skip_on_worker(kind, pre[attr], build=lambda a=attr: _mk(a, i), owner=self, attr=attr)
            setattr(self, attr, ph if ph is not None else _mk(attr, i))
        self.mlp = nn.Module()                           # the MoE block sits at <layer>.mlp, the same path the old hyper-connection prefix named
        self.mlp.experts = nn.Linear(2, 2)
        self.layer_comm = nn.Linear(2, 2)                # a built-for-real dense module that is no site


class Top(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Module()                         # Qwen4ExpVLModel
        self.model.language_model = nn.Module()          # Qwen4ExpModel
        self.model.language_model.layers = nn.ModuleList([Layer(i) for i in range(NL)])


def _build(monkeypatch, worker: bool) -> Top:
    monkeypatch.setattr(FA, "this_rank_is_form_a_worker", lambda: worker)
    monkeypatch.delenv(SH.ENV, raising=False)
    old = torch.get_default_dtype()
    torch.set_default_dtype(DT)                     # the model's own construction: set_default_torch_dtype(model_config.dtype)
    try:
        return Top()
    finally:
        torch.set_default_dtype(old)


@pytest.fixture
def pair(monkeypatch):
    SB.reset_for_tests()
    host = _build(monkeypatch, False)
    noted = dict(SB.HOST_STAGE_SITES)
    worker = _build(monkeypatch, True)
    SB.HOST_STAGE_SITES.clear()
    SB.HOST_STAGE_SITES.update(noted)
    yield host, worker
    SB.reset_for_tests()


def _shell_paths(worker: Top, layers=range(NL)):
    return EP.shell_paths(worker, layers)


def test_host_paths_equal_the_worker_shell_paths_for_all_48_layers(pair):
    host, worker = pair
    hp = SB.host_site_paths(host)
    wp = set(_shell_paths(worker))
    assert set(hp) == wp and set(hp.values()) == {k for _c, k, _a in SITES}
    # every layer, every type: attention layers carry qkv_proj/o_proj/attn/q_norm/k_norm/indexer, linear layers linear_attn; both the two hyper-connections
    for i in range(NL):
        mine = {p for p in wp if SH.layer_of(p) == i}
        names = {p.rsplit(".", 1)[1] for p in mine}
        base = {"attn_hyper_connection", "mlp_hyper_connection"} | ({"ple"} if i in PLE_LAYERS else set())
        want = base | ({"qkv_proj", "o_proj", "attn", "q_norm", "k_norm", "indexer"} if _is_attn(i) else {"linear_attn"})
        assert names == want, (i, sorted(names ^ want))
        assert all(p.startswith(f"model.language_model.layers.{i}.") for p in mine)
    assert not any(p.endswith(".attn") and not _is_attn(SH.layer_of(p)) for p in wp)   # layer 0 has no ``.attn`` module -- the old key was the hyper-connection's prefix
    assert all(hp[p] == m.kind for p, m in _shell_paths(worker).items())


def test_dense_need_collects_the_three_card_plan(pair):
    host, worker = pair
    SB.register_ingredients(model=host)
    by_card = {1: list(range(0, 13)), 2: list(range(13, 27))}
    need, srcs = SB.dense_need(host, by_card)
    got = {k.rsplit("/", 1)[0] for k in srcs}
    wp = _shell_paths(worker)
    for card, layers in by_card.items():
        for p in (p for p in wp if SH.layer_of(p) in set(layers)):
            tens = dict(host.get_submodule(p).named_parameters()) | dict(host.get_submodule(p).named_buffers())
            assert (p in got) == bool(tens), p                           # a site with tensors is collected; the RadixAttention is not
    assert all(k.split("/")[0] in wp for k in srcs)                       # nothing outside the shell set (the MoE block at <layer>.mlp, the non-site dense)
    assert not any(".mlp/" in k or "layer_comm" in k for k in srcs)
    assert {int(c) for c in need} == {1, 2} and all(sz > 0 for v in need.values() for _k, sz in v)
    with pytest.raises(X.XferRefused, match="no stage-site module in layers"):
        SB.dense_need(host, {1: [NL + 3]})


def test_worker_materializes_and_loads_what_the_host_collected(pair):
    host, worker = pair
    layers = list(range(13, 27))
    paths = _shell_paths(worker, layers)
    SB.register_ingredients(model=host)
    _need, srcs = SB.dense_need(host, {2: layers})
    weights = EP.collect_stage_weights(host, [p for p in paths if any(k.startswith(p + "/") for k in srcs)])
    ep = EP.StageEpisode(worker, layers, dtype=DT)
    assert ep.enter(weights) == len(paths) and not any(isinstance(m, SH.StageShell) for p, m in worker.named_modules() if SH.layer_of(p) in set(layers) and p in paths)
    for p, tens in weights.items():
        for n, t in tens.items():
            assert torch.equal(dict(worker.get_submodule(p).named_parameters(), **dict(worker.get_submodule(p).named_buffers()))[n], t)
    assert ep.leave() == len(paths)
    assert all(isinstance(worker.get_submodule(p), SH.StageShell) for p in paths)


def test_dense_manifest_load_by_path(pair):
    host, worker = pair
    layers = [3, 4]                                                      # an attention layer (RadixAttention, indexer, norms) and a linear one
    paths = _shell_paths(worker, layers)
    assert EP.materialize_by_path(worker, paths, {}, dtype=DT) == len(paths)
    raw = {}
    for p in paths:
        m = host.get_submodule(p)
        t = dict(m.named_parameters()) | dict(m.named_buffers())
        if t:
            raw[p] = {n: v.detach().contiguous().view(torch.uint8).flatten() for n, v in t.items()}
    attn_path = next(p for p in paths if p.endswith(".attn") and SH.layer_of(p) == 3)
    assert attn_path not in raw                                          # the host has no tensor there ...
    assert SV.load_dense_by_path(worker, paths, raw) == len(raw)         # ... and the worker takes that as "nothing to load"
    for p in raw:
        for n, v in {**dict(host.get_submodule(p).named_parameters()), **dict(host.get_submodule(p).named_buffers())}.items():
            got = {**dict(worker.get_submodule(p).named_parameters()), **dict(worker.get_submodule(p).named_buffers())}[n]
            assert torch.equal(got, v)
    dropped = next(p for p in raw)
    with pytest.raises(SH.StageWeightMismatch, match="names no tensor"):    # a module WITH tensors and no entry is a mismatch
        SV.load_dense_by_path(worker, paths, {k: v for k, v in raw.items() if k != dropped})


# ---------------------------------------------------------------------------------------------------------------------------------------------
# mutants: each of the old ways must be RED against the same scale model
# ---------------------------------------------------------------------------------------------------------------------------------------------

def test_mutant_the_old_prefix_paths_are_red(pair):
    host, worker = pair
    SB.register_ingredients(model=host)
    old = sorted(p for p in SB.HOST_STAGE_SITES if SH.layer_of(p) in set(range(0, 13)))
    assert "model.language_model.layers.0.attn" in old                   # the very key of the boot error
    with pytest.raises(SH.StageWeightMismatch, match="has no module at"):
        EP.collect_stage_weights(host, old)
    assert SB.host_site_paths(host)                                      # ... while the resolved paths exist on the host tree
    EP.collect_stage_weights(host, sorted(p for p in SB.host_site_paths(host) if SH.layer_of(p) in set(range(0, 13))))


def test_mutant_fixed_attn_assumption_is_red(pair, monkeypatch):
    host, _worker = pair
    monkeypatch.setattr(SB, "host_site_paths", lambda model: dict(SB.HOST_STAGE_SITES))        # the prefix IS the path (the old assumption)
    with pytest.raises(SH.StageWeightMismatch, match="has no module at"):
        SB.dense_need(host, {1: list(range(0, 13))})


def test_mutant_host_tree_at_inner_is_red(pair):
    host, worker = pair
    inner = host.model                                                   # model_runner.model.model: paths lose the leading 'model.'
    assert set(SB.host_site_paths(inner)) != set(_shell_paths(worker))
    assert not set(SB.host_site_paths(inner)) & set(_shell_paths(worker))


def test_a_site_without_owner_counts_only_when_its_prefix_is_a_module_path():
    SB.reset_for_tests()
    m = nn.Module()
    m.layers = nn.ModuleList([nn.Module()])
    m.layers[0].self_attn = nn.Linear(2, 2)
    SB.note_host_site("self_attn", "layers.0.self_attn")                # old call: the prefix is a path
    SB.note_host_site("hyper_connection", "layers.0.attn")              # old call, but no such module: skipped, never a wrong key
    assert SB.host_site_paths(m) == {"layers.0.self_attn": "self_attn"}
    SB.reset_for_tests()


def test_sites_of_another_tree_do_not_resolve(pair):
    host, _w = pair
    draft = nn.Module()
    draft.indexer = nn.Linear(2, 2)
    SB.note_host_site("self_attn", "mtp.layers.0.self_attn.indexer", owner=draft, attr="indexer")      # the MTP draft: not in the target's tree
    SB.note_host_site("self_attn", "model.language_model.layers.0.self_attn.indexer", owner=host.model.language_model.layers[0], attr="indexer")  # never built
    assert not any(p.startswith("mtp") or p.endswith("layers.0.indexer") for p in SB.host_site_paths(host))


# ---------------------------------------------------------------------------------------------------------------------------------------------
# the stage build runs under the model's dtype (and card): else float32 on the CPU against the host's bf16 tensors
# ---------------------------------------------------------------------------------------------------------------------------------------------

def test_stage_build_gives_the_model_defaults_and_restores_them():
    assert torch.get_default_dtype() == torch.float32
    with SH.stage_build(torch.bfloat16, "meta"):
        m = nn.Linear(2, 2)
        assert SH.stage_building() and m.weight.dtype == torch.bfloat16 and m.weight.device.type == "meta"
    assert torch.get_default_dtype() == torch.float32 and not SH.stage_building() and nn.Linear(2, 2).weight.device.type == "cpu"
    with pytest.raises(RuntimeError):
        with SH.stage_build(torch.bfloat16):
            raise RuntimeError("boom")
    assert torch.get_default_dtype() == torch.float32 and not SH.stage_building()
    with SH.stage_build():                                           # no arguments: the old behaviour
        assert nn.Linear(2, 2).weight.dtype == torch.float32


def test_mutant_stage_build_without_the_model_dtype_is_red(pair):
    host, worker = pair
    layers = [3]
    paths = _shell_paths(worker, layers)
    raw = {}
    for p in paths:
        m = host.get_submodule(p)
        t = dict(m.named_parameters()) | dict(m.named_buffers())
        if t:
            raw[p] = {n: v.detach().contiguous().view(torch.uint8).flatten() for n, v in t.items()}
    EP.materialize_by_path(worker, paths, {})                         # no dtype: built float32 (the process default)
    w = next(p for p in raw if p.endswith("qkv_proj"))
    assert next(worker.get_submodule(w).parameters()).dtype == torch.float32 != DT
    with pytest.raises(ValueError, match="B < .* B of the built tensor"):
        SV.load_dense_by_path(worker, paths, raw)                     # the 7xc-to-come refusal on a card: bf16 bytes against a float32 shape
    SH.dematerialize_shells(worker)
    EP.materialize_by_path(worker, paths, {}, dtype=DT)
    assert next(worker.get_submodule(w).parameters()).dtype == DT and SV.load_dense_by_path(worker, paths, raw) == len(raw)
