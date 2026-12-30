# SPDX-License-Identifier: Apache-2.0
"""A V100 reads and checks its experts while the other cards still load, in front of the barrier at the end of the load and not behind it (ModelRunner.load_model, FLLIPER_FORMHP_TIER_BEFORE_BARRIER).

The end of ``load_model`` is run as it stands there: its last statements, taken out of the source, on a runner that is made up. Each case names the fault it would find:

* the call stands behind the barrier: the first card waits for the V100s once more -> ``beside``;
* it stands there twice, or nowhere -> ``once``;
* what fails on the V100 comes out as the barrier's own words, some two hours later -> ``fails``;
* other rows, other sums, other lines than in the old order -> ``same``.
"""

from __future__ import annotations

import ast
import inspect
import logging
import os
import re
import sys
import textwrap
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest
import torch

import test_formhp_einecode_tier_module_1113 as TM
import test_formhp_v100_formats_1107 as FT
from flliper.srt import formhp_card_profile as cp
from flliper.srt import formhp_construct as fc
from flliper.srt.expfmt import entry as EF
from flliper.srt.expfmt.formats import gguf as fg
from flliper.srt.layers.moe import formhp_v100_experts_gguf as XG
from flliper.srt.model_executor import model_runner as MR
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

SWITCH = "FLLIPER_FORMHP_TIER_BEFORE_BARRIER"
clean = pytest.fixture(autouse=True)(getattr(TM._clean, "__wrapped__", TM._clean))


def code(method: str, first: str):
    """The statements of ``ModelRunner.<method>`` from the first one on that begins with ``first``."""
    body = ast.parse(textwrap.dedent(inspect.getsource(getattr(MR.ModelRunner, method)))).body[0].body
    at = [i for i, n in enumerate(body) if ast.unparse(n).startswith(first)]
    assert len(at) == 1, (method, first, at)
    return body[at[0]:]


END = code("load_model", "if self._tier_before_barrier()")


def runner(rank: int = 0, **more):
    r = types.SimpleNamespace(tp_rank=rank, gpu_id=0, is_draft_worker=False, is_dual_group_lane=False, server_args=types.SimpleNamespace(elastic_ep_backend=None), _tier_before_barrier=MR.ModelRunner._tier_before_barrier, **more)
    for name in ("_finish_form_b_tier", "_wait_for_every_rank"):
        setattr(r, name, types.MethodType(getattr(MR.ModelRunner, name), r))
    return r


def load(r, weights=lambda: None):
    """What a rank does from the end of its weights on until the runner goes on behind the load."""
    weights()
    exec(compile(ast.Module(END, []), "load_model", "exec"), {**vars(MR), "self": r})
    if not r._tier_before_barrier():
        r._finish_form_b_tier()


@pytest.fixture
def world(monkeypatch):
    """Two ranks at one barrier; ``said`` = who did what, in order."""
    gate, said, lock = threading.Barrier(2, timeout=20), [], threading.Lock()

    def note(*what):
        with lock:
            said.append(what)

    def barrier(group, timeout, wait_all_ranks):
        note("waits")
        gate.wait()

    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(MR, "get_tp_group", lambda: types.SimpleNamespace(cpu_group=object()))
    monkeypatch.setattr(MR, "dist", types.SimpleNamespace(monitored_barrier=barrier, barrier=barrier))
    return types.SimpleNamespace(gate=gate, said=said, note=note)


@pytest.mark.parametrize("early", [True, False])
def test_the_v100_reads_beside_the_first_cards_load(world, monkeypatch, early):
    """The first card's weights take until the V100 has read (or, in the old order, until it is plain that it does not)."""
    monkeypatch.setenv(SWITCH, "1" if early else "0")
    read, beside = threading.Event(), []

    def finish(r):
        if r.tp_rank:
            world.note("reads")
            read.set()

    monkeypatch.setattr(fc, "finish_tier_modules", finish)
    v100 = threading.Thread(target=load, args=(runner(3),))
    v100.start()
    load(runner(0), lambda: beside.append(read.wait(10.0 if early else 0.3)))
    v100.join(20)
    assert not v100.is_alive()
    assert beside == [early]
    assert [w[0] for w in world.said if w[0] == "reads"] == ["reads"]                # once, in either order


def test_it_stands_there_once_in_either_order():
    """The end of the load asks the switch and then waits, and nothing comes behind the wait; behind the load the other order's call stands, in front of the first who needs the experts."""
    assert [ast.unparse(n) for n in END] == ["if self._tier_before_barrier():\n    self._finish_form_b_tier()", "self._wait_for_every_rank()"]
    src = inspect.getsource(MR.ModelRunner)
    assert src.count("self._finish_form_b_tier()") == 2 and src.count("finish_tier_modules(self)") == 1
    behind = src.index("        if not self._tier_before_barrier():\n            self._finish_form_b_tier()\n")
    assert src.index("            self.load_model()\n") < behind < src.index("        self._attach_layer_fingerprint()\n")


def test_what_fails_on_the_v100_is_said_by_its_own_name(world, monkeypatch):
    def finish(r):
        raise fc.FormhpConstructError("rank 3: layer 7: the GGUF checkpoint has no routed-expert tensors for it")

    monkeypatch.setattr(fc, "finish_tier_modules", finish)
    with pytest.raises(fc.FormhpConstructError, match="rank 3: layer 7"):
        load(runner(3))
    assert world.said == []                                                         # it never came to the barrier: the process ends as with any other error of the load, and the server with it


def test_without_form_b_nobody_reads_and_everybody_waits(world, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "0")
    monkeypatch.setattr(fc, "finish_tier_modules", lambda r: pytest.fail("not without Form B"))
    other = threading.Thread(target=load, args=(runner(1),))
    other.start()
    load(runner(0))
    other.join(20)
    assert world.said == [("waits",), ("waits",)]


def test_the_same_rows_sums_and_lines_in_either_order(tmp_path, monkeypatch, caplog):
    """The V100's library itself, over a small checkpoint, with the plan's own experts."""
    types_ = [(FT.QT.Q4_K, FT.QT.Q4_K, FT.QT.Q6_K), (FT.QT.Q5_K, FT.QT.Q5_K, FT.QT.Q8_0), (FT.QT.Q8_0, FT.QT.Q8_0, FT.QT.Q8_0)]
    H, I, E, K = 256, 256, 8, 2
    d, _bank = FT._mk_dir(tmp_path, types_, H, I, E, K)
    monkeypatch.delenv("FLLIPER_FORMHP_EXPERT_FORMAT", raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setattr(MR, "get_tp_group", lambda: types.SimpleNamespace(cpu_group=object()))
    TM._patch_runtime(monkeypatch)
    EF.set_current(EF.FORMATS["gguf"])
    fg.set_boot_checkpoint(d)
    profile = types.SimpleNamespace(name="sm70", kernel_lib="1cat", build_tier_experts=lambda model_dir, assignment, device, **kw: XG.V100ExpertsGguf(
        d, assignment, torch.device("cpu"), selection=FT.F.select_for_checkpoint(d), ops=FT.GgmlOpsRef(), log=kw["log"], spare=kw["spare"]))

    def start(early):
        monkeypatch.setenv(SWITCH, "1" if early else "0")
        order = []
        monkeypatch.setattr(MR, "dist", types.SimpleNamespace(monitored_barrier=lambda **k: order.append(len(fc._ONECAT))))
        fc._ONECAT.clear()
        TM._set_boot(role="peer1")
        fc.set_process_profile(cp.SM70)
        monkeypatch.setattr(fc, "process_profile", lambda: profile)
        mods = [TM._Mod("OneCatTierMoEMethod") for _ in types_]
        r = runner(3, model=TM._runner(mods).model)
        caplog.clear()
        with caplog.at_level(logging.INFO):
            load(r)
        assert (order[0] > 0) == early                                             # (with the experts there, or without)
        lines = [re.sub(r"\d+\.\d+s?\b|load_s=\S+|'(load|read)_s': \S+", "#", x.getMessage()) for x in caplog.records if x.name.startswith("flliper")]
        return r._formhp_onecat_lib, lines

    try:
        start(True)                                                                # (what a process says once, that its kernels were checked, is said now)
        (a, said_a), (b, said_b) = start(True), start(False)
        assert a is not b and a.experts == b.experts == {l: [1, 3, 4] for l in range(3)}
        assert said_a == said_b and any(x.startswith("FORMHP-TIER-MODULE rank=3") for x in said_a)
        g = torch.Generator().manual_seed(3)
        for l in range(3):
            assert {f: a.f[f][l].numpy().tobytes() for f in a.f} == {f: b.f[f][l].numpy().tobytes() for f in b.f}
            for T in (1, 11):
                h, ids, w = (torch.randn(T, H, generator=g) * 0.5).bfloat16(), torch.stack([torch.randperm(E, generator=g)[:K] for _ in range(T)]), torch.rand(T, K, generator=g)
                x = a.partial(l, h, ids, w)
                assert torch.equal(x, b.partial(l, h, ids, w)) and float(x.abs().sum()) > 0.0
    finally:
        EF.set_current(None)
        fg.set_boot_checkpoint(None)
