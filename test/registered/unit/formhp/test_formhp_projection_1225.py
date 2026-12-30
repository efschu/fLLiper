# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PROJECTION (CPU): a rank-1 projection behind ``o_proj`` with a strength per request.

Pinned here: the formula is the edited checkpoint's; directions never land on a foreign or already edited model; a strength is a part of the cache
namespace; the seats' buffer is written at the head of a launch and only when it must change; a prompt pass holds one strength (queue, the short
prompts beside a long one, the pack in front of a first piece); a RUN changes its rows by itself only when the buffer holds the successor's strengths.
"""
import json
import os
import types
from types import SimpleNamespace as NS

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_short_first as sf  # noqa: E402
from flliper.srt import projection as prj  # noqa: E402
from flliper.srt.model_executor.forward_batch_info import ForwardMode  # noqa: E402
from flliper.srt.projection import artifact as art  # noqa: E402
from flliper.srt.projection import from_checkpoints as fc  # noqa: E402
from flliper.srt.projection.kernel import project_rows_, project_rows_reference  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=20, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

HIDDEN, INNER, LAYERS = 32, 48, 8
EDITED = {1: 6.9, 3: 7.8, 7: 3.9}


def _weights(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {n: torch.randn(HIDDEN, INNER, generator=g).to(torch.bfloat16) for n in range(LAYERS)}


def _edited(ws):
    g = torch.Generator().manual_seed(99)
    out, dirs = dict(ws), {}
    for n, s in EDITED.items():
        d = torch.randn(HIDDEN, generator=g, dtype=torch.float64)
        d /= d.norm()
        w = ws[n].double()
        out[n], dirs[n] = (w - s * torch.outer(d, d @ w)).to(torch.bfloat16), d
    return out, dirs


def _write_model(path, ws, extra=()):
    from safetensors.torch import save_file

    os.makedirs(path)
    t = {f"model.layers.{n}.self_attn.o_proj.weight": w for n, w in ws.items()}
    t.update(dict(extra))
    save_file(t, os.path.join(path, "model.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump({"architectures": ["X"], "text_config": {"hidden_size": HIDDEN, "num_hidden_layers": LAYERS}}, f)


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    root = tmp_path_factory.mktemp("prj")
    base = _weights()
    var, dirs = _edited(base)
    mtp = {"mtp.layers.0.self_attn.o_proj.weight": torch.randn(HIDDEN, INNER).to(torch.bfloat16)}
    _write_model(root / "base", base, mtp)
    _write_model(root / "variant", var, {k: v * 2 for k, v in mtp.items()})
    assert fc.main(["--base", str(root / "base"), "--variant", str(root / "variant"), "--out", str(root / "art")]) == 0
    return NS(root=root, base=base, variant=var, dirs=dirs, manifest=str(root / "art" / "manifest.json"))


@pytest.fixture
def on(made, monkeypatch):
    monkeypatch.setenv(prj.MANIFEST_ENV, made.manifest)
    prj.reset_for_tests()
    yield made
    prj.PENDING[0] = False
    prj.reset_for_tests()


def _layers(ws):
    return [NS(o_proj=NS(weight=w)) if n in EDITED else NS() for n, w in sorted(ws.items())]


# ------------------------------------------------------------------------------------------------------------------------- the formula
def test_the_formula_is_the_edited_checkpoint(on):
    rt = prj.attach(_layers(on.base))
    x = torch.randn(INNER, 5, generator=torch.Generator().manual_seed(7))
    for n in EDITED:
        y, want = (on.base[n].float() @ x).T.contiguous(), (on.variant[n].float() @ x).T
        d, gain = rt.layers[(n, "attn")]
        got = project_rows_(y.clone(), d, rt.one, gain, prj.ALL_ROWS)
        assert (got - want).norm() / want.norm() < 0.01          # the rounding of two BF16 matrices
        assert (y - want).norm() / want.norm() > 0.3             # ... and without the projection it is another model


def test_strength_zero_leaves_every_bit():
    y = torch.randn(7, HIDDEN).to(torch.bfloat16)
    d = torch.nn.functional.normalize(torch.randn(HIDDEN), dim=0)
    assert torch.equal(project_rows_reference(y.clone(), d, torch.zeros(1), 7.0, prj.ALL_ROWS), y)


def test_every_seat_has_its_own_strength():
    y = torch.randn(6, HIDDEN)
    d = torch.nn.functional.normalize(torch.randn(HIDDEN), dim=0)
    got = project_rows_(y.clone(), d, torch.tensor([0.0, 0.5, 1.0]), 1.0, 2)
    c = (y @ d)[:, None] * d
    assert torch.allclose(got, y - torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 1.0])[:, None] * c, atol=1e-5)


# ------------------------------------------------------------------------------------------------------------------------- the artifact
def test_the_tool_reads_the_directions_back(made):
    m = art.read_manifest(made.manifest)
    got = art.read_directions(m)
    assert [x.layer for x in m.layers] == sorted(EDITED)          # the draft layer (mtp.) is left out, untouched layers are no entry
    for x in m.layers:
        assert abs(x.strength - EDITED[x.layer]) < 0.05
        assert abs(float(got[(x.layer, "attn")].double() @ made.dirs[x.layer])) > 0.9999


def test_the_tool_refuses_another_kind_of_edit(made, tmp_path):
    ws = dict(made.base)
    ws[2] = (ws[2].float() + 0.3 * torch.randn(HIDDEN, INNER)).to(torch.bfloat16)
    _write_model(tmp_path / "v", ws)
    with pytest.raises(SystemExit, match="no rank-1 ablation"):
        fc.main(["--base", str(made.root / "base"), "--variant", str(tmp_path / "v"), "--out", str(tmp_path / "o")])
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("change,why", [
    (lambda d: d.update(format_version=2), "format_version"),
    (lambda d: d["projection"].update(tap_point="post_layer_residual_v1"), "tap_point"),
    (lambda d: d["projection"].update(name="abl2"), "ends with a digit"),
    (lambda d: d["layers"][0].update(layer=LAYERS), "of 8"),
    (lambda d: d["layers"][1].update(layer=1, tensor="layer_000001"), "twice"),
    (lambda d: d["layers"][0].update(directions=2), "directions"),
    (lambda d: d["layers"][0].update(reference_strength=float("nan")), "reference_strength"),
    (lambda d: d["artifacts"].update(tensor_sha256="sha256:0"), "digest"),
    (lambda d: d["artifacts"].update(tensor_file="../directions.safetensors"), "beside the manifest"),
])
def test_a_broken_manifest_is_refused(made, tmp_path, change, why):
    import shutil

    shutil.copytree(made.root / "art", tmp_path / "a")
    p = tmp_path / "a" / "manifest.json"
    doc = json.loads(p.read_text())
    change(doc)
    p.write_text(json.dumps(doc))
    with pytest.raises(art.ArtifactError, match=why):
        art.read_manifest(str(p))


def test_directions_never_land_on_an_edited_or_foreign_model(on):
    with pytest.raises(art.ArtifactError, match="edited already"):
        prj.attach(_layers(on.variant))
    with pytest.raises(art.ArtifactError, match="another model"):
        prj.attach(_layers(_weights(seed=5)))
    with pytest.raises(art.ArtifactError, match="layers"):
        prj.attach(_layers(on.base)[:-1])
    assert prj.runtime() is None


def test_a_partner_rank_has_none_and_a_model_without_the_tap_is_an_error(on):
    assert prj.attach([NS() for _ in range(LAYERS)]) is None
    with pytest.raises(art.ArtifactError, match="does not apply"):
        prj.attach_model(NS(model=NS(layers=_layers(on.base))))
    model = NS(model=NS(layers=_layers(on.base)), PROJECTION_TAP=art.TAP)
    assert prj.attach_model(model) is prj.runtime() is not None


def test_without_a_manifest_nothing_happens(monkeypatch):
    monkeypatch.delenv(prj.MANIFEST_ENV, raising=False)
    prj.reset_for_tests()
    assert prj.attach_model(object()) is None and prj.runtime() is None
    prj.before_batch(None)
    assert prj.switch_refusal(None) == ""
    assert prj.split_model("m:abl") == ("m:abl", None) and prj.model_names("m") == []
    assert prj.check_scale(None) == prj.check_scale(False) == 0.0 and prj.cache_key("s", 0.0) == "s"
    with pytest.raises(ValueError, match="without a projection"):
        prj.check_scale(0.5)


# ------------------------------------------------------------------------------------------------------------------------- the request
def test_the_strength_of_a_request(on):
    assert [prj.check_scale(v) for v in (None, False, True, 0, 1, 0.333333)] == [0.0, 0.0, 1.0, 0.0, 1.0, 0.33]
    for bad in ("1", -0.5, 1.51, float("nan"), [1]):
        with pytest.raises(ValueError):
            prj.check_scale(bad)
    assert prj.split_model("org/qwen:abl") == ("org/qwen", 1.0) and prj.split_model("qwen:ABL25") == ("qwen", 0.25)
    assert prj.split_model("qwen:adapter") == ("qwen:adapter", None) and prj.split_model("qwen") == ("qwen", None)
    assert prj.model_names("qwen") == ["qwen:abl", "qwen:abl50", "qwen:abl25"]


def test_the_cache_namespace(on):
    keys = {prj.cache_key(k, s) for k in (None, "salt") for s in (0.0, 0.25, 1.0)}
    assert len(keys) == 6 and None in keys and "salt" in keys       # strength 0 keeps the key every cached state has today
    assert prj.cache_key(None, 0.25) == prj.cache_key(None, 0.250001)
    from flliper.srt.mem_cache.utils import namespace_root_hash

    assert len({namespace_root_hash(k) for k in keys}) == 6         # ... on the disk as well


def test_the_way_through_the_server(on):
    from flliper.srt.entrypoints.openai.protocol import ChatCompletionRequest, CompletionRequest
    from flliper.srt.entrypoints.openai.serving_base import OpenAIServingBase
    from flliper.srt.managers.io_struct import GenerateReqInput
    from flliper.srt.managers.schedule_batch import Req
    from flliper.srt.sampling.sampling_params import SamplingParams

    base = NS(_parse_model_parameter=lambda m: OpenAIServingBase._parse_model_parameter(None, m))
    msg = [{"role": "user", "content": "x"}]
    for kw, want in (({"model": "q"}, None), ({"model": "q:abl50"}, 0.5), ({"model": "q:abl50", "projection": 0}, 0), ({"model": "q", "projection": True}, True)):
        got = OpenAIServingBase._projection_scale(base, ChatCompletionRequest(messages=msg, **kw))
        assert got == want and prj.check_scale(got) == float(want or 0)
        assert OpenAIServingBase._projection_scale(base, CompletionRequest(prompt="x", **kw)) == want
    assert base._parse_model_parameter("q:abl25") == ("q", None)    # no adapter by that name is looked for
    assert base._parse_model_parameter("q:style:abl25") == ("q", "style")
    many = GenerateReqInput(input_ids=[[1], [2]], projection_scale=0.5, sampling_params={})
    many.normalize_batch_and_arguments()
    assert [many[i].projection_scale for i in range(2)] == [0.5, 0.5]
    r = Req("r", "", [1, 2], SamplingParams(), extra_key=prj.cache_key(None, 0.5), projection_scale=0.5)
    assert prj.scale_of(r) == 0.5 and "proj:" in r.extra_key
    assert prj.scale_of(Req("r", "", [1, 2], SamplingParams())) == 0.0


# ------------------------------------------------------------------------------------------------------------------------- the buffers
def test_a_verify_round_is_no_prompt_pass():
    assert prj.prompt_pass(ForwardMode.EXTEND) and prj.prompt_pass(ForwardMode.MIXED)
    assert not any(prj.prompt_pass(m) for m in (ForwardMode.TARGET_VERIFY, ForwardMode.DECODE, ForwardMode.IDLE))


def _batch(mode, *scales, **kw):
    return NS(forward_mode=mode, reqs=[NS(projection_scale=s) for s in scales], **kw)


def _fb(mode, scales, bs=None):
    return NS(forward_mode=mode, reqs=[NS(projection_scale=s) for s in scales], batch_size=len(scales) if bs is None else bs)


def test_the_seats_are_written_only_when_they_change(on):
    rt = prj.attach(_layers(on.base))
    addr = rt.seats.data_ptr()
    steps = [((0.0,), 0), ((1.0,), 1), ((1.0, 1.0, 1.0), 1), ((1.0,), 1), ((1.0, 0.0), 2), ((1.0, 0.0), 2), ((1.0,), 2), ((0.0, 1.0, 1.0), 3), ((0.5,), 4)]
    for scales, writes in steps:
        rt.before_batch(_batch(ForwardMode.TARGET_VERIFY, *scales))
        assert rt.counts["seat_writes"] == writes, scales
        assert rt.seats[: len(scales)].tolist() == list(scales)
        assert rt.seats.tolist() == rt.seat_values                  # the book is the buffer
    assert rt.seats.data_ptr() == addr                              # recorded graphs hold this address
    prj.before_run(NS(reqs=[NS(projection_scale=0.25)] * 2))        # the RUN's offer: the batch's mode is not set there
    assert rt.seats[:2].tolist() == [0.25, 0.25]


def test_a_prompt_pass_does_not_touch_the_seats(on):
    rt = prj.attach(_layers(on.base))
    rt.before_batch(_batch(ForwardMode.TARGET_VERIFY, 1.0, 0.0))
    seats = rt.seats.tolist()
    rt.before_batch(_batch(ForwardMode.EXTEND, 0.5, 0.5))
    assert rt.pass_scale.tolist() == [0.5] and rt.seats.tolist() == seats
    with pytest.raises(ValueError, match="several strengths"):
        rt.before_batch(_batch(ForwardMode.EXTEND, 0.5, 0.0))
    rt.before_batch(_batch(ForwardMode.IDLE))
    assert rt.counts["pass_writes"] == 1
    for scale, writes in ((0.5, 1), (0.0, 2), (0.0, 2), (0.5, 3)):  # back to the plain model: the recorded passes read this buffer too
        rt.before_batch(_batch(ForwardMode.EXTEND, scale))
        assert rt.pass_scale.tolist() == [scale] and rt.counts["pass_writes"] == writes


def test_apply_reads_the_right_number(on, monkeypatch):
    from flliper.srt.model_executor.runner_utils import capture_mode

    rt = prj.attach(_layers(on.base))
    n = 3
    d, gain = rt.layers[(n, "attn")]
    y = torch.randn(8, HIDDEN)
    c = (y @ d)[:, None] * d * gain

    def run(fb, layer=n):
        return rt.apply(y.clone(), layer, fb)

    assert torch.equal(run(_fb(ForwardMode.EXTEND, [1.0]), layer=2), y)                                   # a layer without a direction
    assert torch.equal(run(_fb(ForwardMode.EXTEND, [0.0, 0.0])), y)
    assert torch.equal(run(NS(forward_mode=ForwardMode.EXTEND, reqs=None, batch_size=1)), y)              # a warm-up pass
    assert torch.allclose(run(_fb(ForwardMode.EXTEND, [0.5, 0.5])), y - 0.5 * c, atol=1e-4)
    rt.before_batch(_batch(ForwardMode.TARGET_VERIFY, 0.0, 1.0))
    want = torch.cat([y[:4], (y - c)[4:]])
    assert torch.allclose(run(_fb(ForwardMode.TARGET_VERIFY, [0.0, 1.0])), want, atol=1e-4)
    with pytest.raises(ValueError, match="no seat"):
        run(_fb(ForwardMode.TARGET_VERIFY, [0.0, 1.0, 0.0]))
    rt.before_batch(_batch(ForwardMode.TARGET_VERIFY, 1.0, 1.0, 1.0))
    assert torch.allclose(run(_fb(ForwardMode.TARGET_VERIFY, [1.0] * 3)), y - c, atol=1e-4)               # ragged rows of equal seats
    # while a graph is recorded the step is always there and reads the buffers, whatever the dummy requests say
    monkeypatch.setattr(capture_mode, "get_is_capture_mode", lambda: True)
    rt.before_batch(_batch(ForwardMode.EXTEND, 0.25))
    assert torch.allclose(run(NS(forward_mode=ForwardMode.EXTEND, reqs=None, batch_size=1)), y - 0.25 * c, atol=1e-4)
    with pytest.raises(ValueError, match="no seat"):
        run(_fb(ForwardMode.TARGET_VERIFY, [1.0] * 3))


def test_a_run_changes_its_rows_only_when_the_buffer_holds_them(on):
    rt = prj.attach(_layers(on.base))
    prj.before_run(NS(reqs=[NS(projection_scale=1.0), NS(projection_scale=1.0)]))
    assert prj.switch_refusal(_batch(None, 1.0)) == "" and prj.switch_refusal(_batch(None, 1.0, 1.0, 1.0)) == ""
    assert "other strengths" in prj.switch_refusal(_batch(None, 1.0, 0.0))
    prj.before_run(NS(reqs=[NS(projection_scale=1.0), NS(projection_scale=0.0)]))
    assert prj.switch_refusal(_batch(None, 1.0)) == ""              # the second seat leaves
    assert prj.switch_refusal(_batch(None, 0.0)) != ""              # the first one leaves: the second moves into its row
    assert rt.counts["switch_refused"] == 2


def test_the_run_asks_before_it_composes():
    import inspect

    from flliper.srt.speculative import formhp_df_run, formhp_df_switch

    src = inspect.getsource(formhp_df_switch._compose)
    assert src.index("new = successor_batch(") < src.index("_projection.switch_refusal(new)") < src.index("dfr._lead_keys(")
    assert "switch_projection" in formhp_df_switch.REFUSALS
    src = inspect.getsource(formhp_df_run.DfRun.offer)
    assert 0 < src.index("_projection.before_run(batch)") < src.index("ent.driver.install(")


def test_every_launch_of_the_scheduler_writes_first():
    import inspect
    import re

    from flliper.srt.managers import scheduler as sm

    src = inspect.getsource(sm)
    calls = [m.start() for m in re.finditer(r"self\.model_worker\.forward_batch_generation\(", src)]
    writes = [m.start() for m in re.finditer(r"_projection\.before_batch\(batch\)", src)]
    assert len(calls) >= 3
    for c in calls:
        assert any(0 < c - w < 400 for w in writes), src[max(0, c - 200): c + 60]


# ------------------------------------------------------------------------------------------------------------------------- one pass, one strength
class _R:
    def __init__(self, rid, total, cached=0, s=0.0):
        self.rid, self.origin_input_ids, self.output_ids, self.projection_scale = rid, [0] * total, [], s
        self.num_matched_prefix_tokens, self.state_anchor_depth, self.extend_input_len, self.prefix_indices = cached, None, 0, []
        self.sampling_params = NS(max_new_tokens=16, ignore_eos=False)


def _sched(long_req, queue):
    return types.SimpleNamespace(_formhp_solo=True, chunked_req=long_req, waiting_queue=list(queue), tree_cache=None, _pdflip_sa_pass=1,
                                 get_num_allocatable_reqs=lambda running, held=0: 6)


def _adder(width=8192):
    return types.SimpleNamespace(rem_chunk_tokens=width, page_size=64, scheduled_extent_for=lambda r: None, can_run_list=[], rem_total_tokens=1 << 30,
                                 prefill_max_requests=None)


def _plan(monkeypatch, long_s, shorts, own_last=False):
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_FIRST", "1")
    long_req = _R("long", 100_000, s=long_s)
    sched, adder = _sched(long_req, [_R(f"s{i}", 300, s=s) for i, s in enumerate(shorts)]), _adder()
    st = sf.state(sched)
    st.ms_per_row, st.short_fixed_ms, st.credit_ms, st.long_rid, st.own_last = 0.1, 1.0, 1e9, "long", own_last
    monkeypatch.setattr(sf, "side_lane", lambda *a: False)
    return sf.before_chunk(sched, adder), st, adder


def test_the_picks_beside_a_long_prompt_have_one_strength(monkeypatch):
    t, _st, _a = _plan(monkeypatch, 0.0, [0.0, 1.0, 0.0])
    assert set(t["picks"]) == {"s0", "s2"}
    t, _st, _a = _plan(monkeypatch, 0.0, [1.0, 0.0, 1.0])
    assert set(t["picks"]) == {"s0", "s2"} and sf.alone(t)          # another strength than the long prompt's: a pass of their own


def test_another_strength_never_rides_in_the_long_prompts_pass(monkeypatch):
    t, _st, adder = _plan(monkeypatch, 0.0, [1.0], own_last=True)   # no two own passes in a row: this one is the long prompt's, whole
    assert not t["picks"] and not sf.alone(t) and adder.rem_chunk_tokens == 8192
    t, _st, adder = _plan(monkeypatch, 1.0, [1.0], own_last=True)   # the same strength rides
    assert set(t["picks"]) == {"s0"} and not sf.alone(t) and adder.rem_chunk_tokens < 8192


def test_the_pack_in_front_of_a_first_piece(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SHORT_FIRST", "1")
    sched, adder = _sched(None, [_R("head", 50_000), _R("a", 300, s=1.0), _R("b", 300), _R("c", 300, s=1.0)]), _adder()
    sched._carried_slot_held = lambda *a: 0
    sched._uniform_allocatable_reqs = lambda *a: 6
    monkeypatch.setattr("flliper.srt.formhp_scheduler_hooks.room_seats", lambda s: 6, raising=False)
    t = sf._fc_plan(sched, adder, None)
    assert t is not None and [r.rid for r in sched.waiting_queue] == ["a", "c", "head", "b"] and t["own"]


def test_the_queue_loop_waits_for_the_next_pass():
    import inspect

    from flliper.srt.managers import scheduler as sm

    assert not prj.other_strength(None, _R("a", 1, s=1.0)) and not prj.other_strength(_R("a", 1, s=1.0), _R("b", 1, s=1.0))
    assert prj.other_strength(_R("a", 1), _R("b", 1, s=1.0))
    src = inspect.getsource(sm.Scheduler._get_new_batch_prefill_raw)
    assert src.index("_projection.note_waiting(") < src.index("_projection.other_strength(") < src.index("res = adder.add_one_req(")


def test_no_pf2b_episode_while_a_strength_waits(on, monkeypatch):
    from flliper.srt import formhp_pf2b_gate as gate

    monkeypatch.setenv(gate.MIN_PENDING_ENV, "1000")
    prj.note_waiting(None, [_R("a", 1)])
    assert not gate.below_pending_floor(5000)
    prj.note_waiting(_R("l", 1, s=1.0), [])
    assert gate.below_pending_floor(5000)
    prj.note_waiting(None, [_R("a", 1), _R("b", 1, s=0.25)])
    assert gate.below_pending_floor(5000)
    prj.note_waiting(None, [])
    assert not gate.below_pending_floor(5000)


def test_the_selftest_of_the_kernel(on, monkeypatch):
    from flliper.srt.projection import kernel

    rt = prj.attach(_layers(on.base))
    rt.selftest(torch.bfloat16)
    real = kernel.project_rows_reference
    monkeypatch.setattr(kernel, "project_rows_", lambda y, d, s, g, n: real(y, d, s, g * 1.05, n))      # a wrong gain
    with pytest.raises(RuntimeError, match="SELFTEST FAIL"):
        rt.selftest(torch.bfloat16)
    monkeypatch.setattr(kernel, "project_rows_", lambda y, d, s, g, n: real(y, d, s.flip(0), g, n))     # another seat's strength
    with pytest.raises(RuntimeError, match="SELFTEST FAIL"):
        rt.selftest(torch.bfloat16)


def test_the_composer_of_a_run_refuses_other_strengths_by_name(on, monkeypatch):
    from flliper.srt.speculative import formhp_df_run as dr
    from flliper.srt.speculative import formhp_df_switch as sw

    rt = prj.attach(_layers(on.base))
    rt.write_seats([1.0, 0.0])
    dfr = dr.DfRun.__new__(dr.DfRun)
    dfr.counts, dfr._said, dfr.w, dfr.lag, dfr.disabled = {}, set(), None, 1, None
    dfr.tail_fn = dfr.dff_fn = lambda: None                       # what stands behind the question: no keys here, a refusal of its own name
    drv = NS(stamped=True, pending_switch=None, running=object(), engine=NS(next_round=lambda: 1), gate=NS(stop_round=100))
    batch = NS(reqs=[NS(projection_scale=1.0), NS(projection_scale=0.0)])
    dfr.cur = NS(batch=batch, ent=NS(driver=drv), m=None, ct=None, g=None, block=8)
    monkeypatch.setattr(sw, "successor_batch", lambda b, surv, join: NS(reqs=[b.reqs[i] for i in surv]))
    assert sw.compose(dfr, batch, [1], None).startswith("switch_keys")            # the first row stays: the buffer holds its strength
    assert sw.compose(dfr, batch, [0], None).startswith("switch_projection")      # the second one would move into the first one's row
    assert dfr.counts["switch_projection"] == 1 and rt.seats[:2].tolist() == [1.0, 0.0]


def test_the_side_prefill_writes_its_strength_before_its_thread_may_start(monkeypatch):
    """``formhp_pdconc``: the chunk beside the decode rounds goes around ``run_batch``'s worker call, so its preamble writes the strength itself."""
    import contextlib

    import torch

    from flliper.srt import formhp_pdconc as pdc
    from flliper.srt.managers import overlap_utils

    log = []
    ev = NS(record=lambda s: log.append("ev_in"))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "Event", lambda *a, **k: ev)
    monkeypatch.setattr(pdc, "side_stream_for", lambda own: "side")
    monkeypatch.setattr(pdc, "side_lens_guard", lambda *a, **k: None)
    monkeypatch.setattr(pdc, "_ring_swap", lambda *a: None)
    monkeypatch.setattr(pdc, "_sched_mod", lambda s: NS())
    monkeypatch.setattr(overlap_utils, "resolve_forward_inputs", lambda *a: None)
    monkeypatch.setattr(prj, "before_batch", lambda b: log.append(("strength", prj.scale_of(b.reqs[0]))))
    sched = NS(
        _run_batch_forward=lambda *a, **k: None, future_map=NS(resolve_seq_lens_cpu=lambda b: None), forward_stream_ctx=contextlib.nullcontext(),
        forward_stream=NS(wait_stream=lambda s: None), schedule_stream=None, _pdflip_rearm_defer_tick=lambda b: None,
        _forward_isolation=lambda b, overlap: contextlib.nullcontext(), batch_record_ct=0,
        model_worker=NS(forward_extend_prepare=lambda b: log.append("prepare")))
    pdc.scheduler_side_ops(sched).pre(NS(reqs=[_R("a", 9, s=0.5)], req_pool_indices=None))
    assert log == [("strength", 0.5), "prepare", "ev_in"]
