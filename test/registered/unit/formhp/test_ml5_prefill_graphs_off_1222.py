# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): Mistral Large 5's boot
records no prefill graphs and books no pool for them.

c11 and c12: "FORMHP-PFGRAPH captured buckets=[64 ... 512] on=[] pool_mib=320.0 booked_mib=462" and "FALLBACK eager: no bucket passed the self-test" -- 462 MiB of the
5090 booked for graphs that never ran, about five experts a layer. Pinned: the plan's post, the pool budget's reserve and the recording follow ONE answer; it is the
model's (a Qwen boot keeps its graphs); a switch set by hand brings all three back; and the reason holds only as long as both mixers are breaks of the graph."""
import inspect
import json
import os
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_construct as fc  # noqa: E402
from flliper.srt import formhp_pfgraph as pf  # noqa: E402
from flliper.srt import formhp_plan as fp  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
POOL = "prefill graph pool"


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PFGRAPH", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_GRAPH", raising=False)
    fp.set_model_profile(None)
    yield
    fp.set_model_profile(None)


def _mistral(tmp_path, monkeypatch):
    """The boot's own registration on a checkpoint in Mistral's layout."""
    from safetensors.torch import save_file

    monkeypatch.setenv("FLLIPER_ML5_STATE", "pool")
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "..", "models", "nc_ref_nano_params.json")) as fh:
        params = json.load(fh)
    (tmp_path / "params.json").write_text(json.dumps(params))
    tensors = {"layers.0.attention.wq.weight": torch.zeros(8, 8, dtype=torch.bfloat16)}
    save_file(tensors, str(tmp_path / "consolidated-00001-of-00001.safetensors"))
    (tmp_path / "consolidated.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}))
    fc._ml5_plan_profile(NS(model_dir=str(tmp_path), budgets_mib=(32607, 20480, 20480), seats=8, gdn=None, posts=None, vram_ledger=False, ring_seats=(8, 4), drafter="mtp"))


def _posts():
    return fp.FormHPPosts.measured_formb(mtp_gib=2.51)


def _host_runner(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(pf, "_host_rt", lambda: NS(graph=object()))
    return NS(is_draft_worker=False, pp_size=1, model=NS(formhp_pfgraph_seams=True))


def test_a_mistral_boot_books_and_records_none_and_says_why(tmp_path, monkeypatch):
    runner = _host_runner(monkeypatch)
    assert pf.pfgraph_blocker(runner) is None                                      # without the profile: recorded, as before
    before = fp.host_post_pool_items_mib()
    _mistral(tmp_path, monkeypatch)
    assert before[POOL] == 462 and POOL not in fp.host_post_pool_items_mib()       # the pool budget's reserve
    base = _posts()
    assert fp.prefill_graph_pool_posts(base) is base and base.prefill_graph_pool_gib == 0.0      # the plan's post
    assert POOL not in fp.host_runtime_items_gib(base)
    why = pf.pfgraph_blocker(runner)                                               # the recording: "FORMHP-PFGRAPH off: <why> -- prefill runs eagerly"
    assert why == fc.ML5_PREFILL_GRAPHS_OFF and "462 MiB" in why and "self-test" in why and "FLLIPER_FORMHP_PFGRAPH=1" in why
    from flliper.srt.layers.moe import formhp_cold_stream as cs

    assert cs._graph_max_rows() == 0


def test_the_switch_set_by_hand_brings_all_of_it_back(tmp_path, monkeypatch):
    runner = _host_runner(monkeypatch)
    _mistral(tmp_path, monkeypatch)
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "1")
    assert pf.pfgraph_blocker(runner) is None and fp.host_post_pool_items_mib()[POOL] == 462
    assert fp.prefill_graph_pool_posts(_posts()).prefill_graph_pool_gib * 1024 == pytest.approx(462)
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "0")
    assert pf.pfgraph_blocker(runner) == "FLLIPER_FORMHP_PFGRAPH=0 or FLLIPER_FORMHP_GRAPH=0"


def test_another_models_boot_keeps_its_graphs():
    assert pf.pfgraph_enabled() and fp.host_post_pool_items_mib()[POOL] == 462
    fc._ml5_plan_profile(NS(model_dir="", budgets_mib=(32607,), posts=None))
    assert pf.pfgraph_enabled() and fp.model_profile() == {}


def test_the_reason_goes_when_a_mixer_moves_into_the_graph():
    """What the self-test refused is a graph whose mixers run from Python. Once one runs inside it, that verdict says nothing any more: take the constant out."""
    from flliper.srt.models import mistral_large_5 as M

    src = inspect.getsource(M)
    outside = "mixed = _pfgraph.mixer_break(self.mixer, x, self.spec.mixer == MIXER_GDP)" in src and src.count("_pfgraph.mixer_break(") == 1
    assert outside == bool(fc.ML5_PREFILL_GRAPHS_OFF)


def test_the_422b_leaves_them_out_too_and_the_switch_brings_them_back_at_what_they_take(tmp_path, monkeypatch):
    """27.12.2026: one width of seven gained, seldom met, for 830 MiB of the 5090 that hold 105 experts."""
    runner = _host_runner(monkeypatch)
    monkeypatch.setattr(fc, "_ml5_experts_exl3", lambda: True)
    monkeypatch.setattr(fp, "_ml5_exl3_graph_pool_mib", lambda: fp.ML5_EXL3_GRAPH_POOL_MIB)
    _mistral(tmp_path, monkeypatch)
    assert pf.pfgraph_blocker(runner) == fc.ML5_EXL3_PREFILL_GRAPHS_OFF and POOL not in fp.host_post_pool_items_mib()
    assert fp.prefill_graph_pool_posts(_posts()).prefill_graph_pool_gib == 0.0
    monkeypatch.setenv("FLLIPER_FORMHP_PFGRAPH", "1")
    assert pf.pfgraph_blocker(runner) is None and fp.host_post_pool_items_mib()[POOL] == 830
