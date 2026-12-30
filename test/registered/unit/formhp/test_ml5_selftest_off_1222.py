# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100)

Four boot self-tests of Mistral Large 5 raised, and with it the server did not start: two of them asked arithmetic for the same BITS (the rule 07.11. says it must not), one
for the same best token even where two are tied. Each has a named way back; now the failed test takes it: the decode's persistent score launch -> the tile launch, the
token conv -> the sequence conv, Basalt's delta tile -> the reference tile, the parallel rescore -> the one-program rescore, the screen's pick -> torch.argmax, the prefill
steps in the persistent buffer -> steps with their own scores.

Then: the glue's fused kernels, the fused in-projection, the adapted conv prep,
the split attention, the prefill's FP8 score tile. What still ends the boot: a test whose way back is wrong too, and the base ones (ML5-MXFP8, SDSA-TOPK, GDP-PROMPT-SCAN)."""
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.kernels.ops.attention import dsa_index_score as D  # noqa: E402
from flliper.kernels.ops.mamba import gdp_step as G  # noqa: E402
from flliper.srt.speculative import formhp_mtp_draft_vocab as V  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    monkeypatch.setattr(D, "_PERSIST_OFF", [None])
    monkeypatch.setattr(D, "_ROWS_OFF", [None])
    monkeypatch.setattr(G, "_OFF", {})
    monkeypatch.setattr(V, "_OFF", {})
    monkeypatch.setattr(D, "_TILE_OFF", [None])
    for k in ("FLLIPER_ML5_GDP_CONV", "FLLIPER_ML5_DVOCAB_RESCORE", "FLLIPER_ML5_DVOCAB_PICK", D.ROWS_ENV):
        monkeypatch.delenv(k, raising=False)


class _Kernel:
    """A Triton kernel's place: [grid](args) notes who was launched."""

    def __init__(self, name, seen):
        self.name, self.seen = name, seen

    def __getitem__(self, grid):
        return lambda *a, **k: self.seen.append(self.name)


def test_a_failed_persistent_launch_leaves_the_tile_launch(monkeypatch):
    seen = []
    for name in ("_dsa_score_persistent_kernel", "_dsa_score_kernel", "_dsa_score_rows_kernel"):
        monkeypatch.setattr(D, name, _Kernel(name, seen))
    q, w = torch.zeros(4, 4, 128, dtype=torch.float16), torch.zeros(4, 4)
    keys, page, pos = torch.zeros(50, 132, dtype=torch.uint8), torch.zeros(300, dtype=torch.int32), torch.arange(4, dtype=torch.int32)
    call = lambda: D.dsa_index_scores(q, w, keys, page, 300, pos=pos, causal_only=True)
    monkeypatch.setenv(D.ROWS_ENV, "0")                                          # nemochonk-1223: the shared key tile is the default; first the launch before it
    call()
    monkeypatch.setattr(D, "_persistent_check", lambda *a: (_ for _ in ()).throw(RuntimeError("ML5-INDEX-PERSIST SELFTEST depth 1024 row 1 against the tile launch: off by 3")))
    txt = D.persistent_selftest("cpu", 4, 128, True)
    assert txt.startswith("depth 1024 row 1") and D.persistent_off_why() == txt
    call()
    assert seen == ["_dsa_score_persistent_kernel", "_dsa_score_kernel"]
    # the shared key tile leaves the same positions unwritten, so it goes with it
    monkeypatch.setenv(D.ROWS_ENV, "1")
    assert not D.rows_kernel_on()
    call()
    monkeypatch.setattr(D, "_PERSIST_OFF", [None])
    assert D.rows_kernel_on()
    call()
    assert seen[2:] == ["_dsa_score_kernel", "_dsa_score_rows_kernel"]
    monkeypatch.setattr(D, "_persistent_check", lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA out of memory")))
    with pytest.raises(RuntimeError, match="out of memory"):                     # not a verdict on the kernel: as before
        D.persistent_selftest("cpu", 4, 128, True)


def _launch(noise):
    """dsa_index_scores in torch: the persistent launch sums in another order (``noise``, relative) and leaves what lies behind a row unwritten."""
    g = torch.Generator().manual_seed(5)

    def run(q, w, keys, page, n, pos=None, causal_only=False, prow=None, pb=0, out=None, rows_tile=None):
        pg = page if prow is None else page[int(prow[pb])]
        s = (torch.einsum("thd,nd->thn", q.float(), keys[pg[:n].long()].float()).clamp_min(0) * w[:, :, None]).sum(1)
        if causal_only and prow is None:
            s = s * (1 + noise * (torch.rand(s.shape, generator=g) * 2 - 1))
        behind = torch.arange(n)[None, :] > pos[:, None]
        return s.masked_fill(behind, 7.0 if causal_only else float("-inf"))

    return run


def _topk(reads_behind=False):
    def run(sc, pos, page, k, out=None, prow=None, pb=0):
        n = sc.shape[1]
        s = sc if reads_behind else sc.masked_fill(torch.arange(n)[None, :] > pos[:, None], float("-inf"))
        v, i = torch.nan_to_num(s, nan=1e30, neginf=-1e30).topk(min(k, n), dim=-1)
        return torch.where(v > -1e30, i, -1).sort(dim=-1).values

    return run


def test_the_persistent_check_allows_another_order_of_the_sums_and_no_more(monkeypatch):
    from flliper.kernels.ops.elementwise import sdsa_topk as K

    monkeypatch.setattr(K, "sdsa_topk_slots", _topk())
    call = lambda depth=20000: D.persistent_selftest("cpu", 4, 16, False, topk=2048, depths=(depth,), slots=4096)
    monkeypatch.setattr(D, "dsa_index_scores", _launch(1e-4))                   # inside the contract, enough to change the picks at the k-th score between the two launches
    txt = call()
    assert D.persistent_off_why() is None and "by the tolerance contract" in txt and "NaN behind every row" in txt
    same, seen = (int(txt.split(" scores the same bits")[0].split()[i]) for i in (-3, -1))
    assert 0 < same < seen
    monkeypatch.setattr(D, "dsa_index_scores", _launch(1e-2))
    assert "off by" in call() and D.persistent_off_why()
    monkeypatch.setattr(D, "_PERSIST_OFF", [None])
    monkeypatch.setattr(D, "dsa_index_scores", _launch(0.0))
    monkeypatch.setattr(K, "sdsa_topk_slots", _topk(reads_behind=True))
    assert "reads behind the row's position" in call() and D.persistent_off_why()


def test_the_gdp_check_turns_off_what_differs(monkeypatch):
    def step(tile=0.0, conv_=0.0):
        def run(lin, *, s_buf, inter=None, tiles=None, conv=None, **kw):
            s_buf += 1.0
            y = torch.full((8, 6), 3.0, dtype=torch.bfloat16)
            return y * (1 + (tile if tiles is None and conv is None else 0.0) + (conv_ if conv == "tok" else 0.0))
        return run

    run = lambda: G.delta_tiles_selftest("cpu", 2, 4, 8, 2)
    monkeypatch.setattr(G, "gdp_step", step(conv_=2.0 ** -7))                    # one step of bf16: another order of the sums, not another result
    assert run().startswith("tiles (8, 8)") and not G._OFF
    monkeypatch.setattr(G, "gdp_step", step(conv_=0.25))
    assert "the verify conv one token a program differs" in run() and list(G._OFF) == ["conv"] and G.conv_form() == "seq"
    G._OFF.clear()
    monkeypatch.setattr(G, "gdp_step", step(tile=0.25))
    assert "decode y: Basalt's tile (8, 8) differs" in run() and list(G._OFF) == ["tiles"] and G.delta_tiles(8) == (8, 1)


def test_a_failed_conv_or_tile_takes_the_way_before_it():
    assert G.conv_form() == "tok" and G.delta_tiles(64) == (8, 8)
    G._OFF["conv"] = "y differs"
    assert G.conv_form() == "seq" and G.delta_tiles(64) == (8, 8)
    G._OFF["tiles"] = "verify y differs"
    assert G.delta_tiles(64) == G.REFERENCE_TILES and G.delta_tiles(64, (16, 2)) == (16, 2)


def _rescore(monkeypatch, one, par, pick=None):
    """The self-test on given logits: ``one`` / ``par`` [rows, ids] of the two rescores, ``pick`` what the screen says is the best (None = right)."""
    ids = torch.arange(one.shape[1])
    mx = types.SimpleNamespace(codes=torch.zeros(one.shape[1], 16, dtype=torch.uint8))
    monkeypatch.setattr(V, "_mx_rows", lambda m, i: torch.ones(len(i), 16))

    def screen(x, m, i, lv, sc, ncand=None, rescore=None):
        r = (one if rescore == "one" else par)[: x.shape[0]].clone()
        if rescore == "par":
            setattr(r, V.DVOCAB_PICK_ATTR, r.argmax(-1, keepdim=True) if pick is None else pick[: x.shape[0]])
        return r

    monkeypatch.setattr(V, "subset_logits_screen", screen)
    return V.rescore_selftest(mx, ids, None, None, rows=2)


def test_the_rescore_a_tie_is_no_failure_and_a_failure_is_no_stop(monkeypatch, caplog):
    base = torch.tensor([[1.0, 5.0, 2.0, 0.0], [7.0, 1.0, 3.0, 2.0]])
    assert _rescore(monkeypatch, base, base.clone()).startswith("rescore par=one") and V.rescore_kernel() == "par" and V.pick_wanted()
    tied = torch.tensor([[1.0, 5.0, 5.00001, 0.0], [7.0, 1.0, 3.0, 2.0]])         # two best a float's breath apart, the other way round in the other launch
    other = torch.tensor([[1.0, 5.00001, 5.0, 0.0], [7.0, 1.0, 3.0, 2.0]])
    assert tied[0].argmax() != other[0].argmax()
    assert _rescore(monkeypatch, tied, other).startswith("rescore par=one") and not V._OFF
    wrong = base.clone()
    wrong[0, 2] = 9.0
    txt = _rescore(monkeypatch, base, wrong)
    assert "rescore OFF: random rows 1" in txt and V.rescore_kernel() == "one" and V.pick_wanted() and "RESCORE SELFTEST FAILED" in caplog.text


def test_a_wrong_pick_turns_the_pick_off_alone(monkeypatch):
    base = torch.tensor([[1.0, 5.0, 2.0, 0.0], [7.0, 1.0, 3.0, 2.0]])
    txt = _rescore(monkeypatch, base, base.clone(), pick=torch.zeros(2, 1, dtype=torch.int64))
    assert "pick OFF" in txt and not V.pick_wanted() and V.rescore_kernel() == "par"


@pytest.fixture
def M(monkeypatch):
    from flliper.srt.models import mistral_large_5 as m

    monkeypatch.setattr(m, "_WAYS_OFF", {})
    for g in ("ROUTE_FUSED", "GLUE_FUSED", "RESIDUAL_STEP"):
        monkeypatch.setattr(m, g, True)
    return m


def _fails(msg):
    def run():
        raise RuntimeError(msg)

    return run


def test_a_boot_check_turns_its_way_off_and_nothing_else_does(M, caplog):
    caplog.set_level("INFO", logger=M.__name__)
    said = []
    assert M._boot_check("GDP-CONV-PREP", lambda: "24 rows", "2b's form runs", off=said.append, tail="; booked 1.0 MiB") and not M._WAYS_OFF and not said
    assert "GDP-CONV-PREP SELFTEST OK 24 rows; booked 1.0 MiB" in caplog.text
    assert M.gdp_conv_prep_on() and M.gdp_in_fused()
    assert not M._boot_check("GDP-CONV-PREP", _fails("GDP-CONV-PREP SELFTEST: rows 3e-2 -- X=0 is the way back"), "2b's form runs", off=said.append)
    assert said == ["rows 3e-2 -- X=0 is the way back"] and M._WAYS_OFF == {"GDP-CONV-PREP": said[0]}
    assert not M.gdp_conv_prep_on() and M.gdp_in_fused()
    rec = [r for r in caplog.records if "SELFTEST FAILED" in r.getMessage()]
    assert len(rec) == 1 and rec[0].levelname == "ERROR" and rec[0].getMessage().endswith("-- 2b's form runs; the boot goes on")
    M._boot_check("GDP-IN-FUSED", _fails("GDP-IN-FUSED SELFTEST gate: off by 0.1"), "the six products")
    assert not M.gdp_in_fused()
    # the card's own error, and a way back that is wrong itself, end the boot
    for msg in ("CUDA out of memory", "GDP-IN-FUSED raw (q, columns 0..1023): the six products are 3.0e-02 from the FP32 reference themselves"):
        with pytest.raises(RuntimeError, match=msg[:20].replace("(", "[(]")):
            M._boot_check("GDP-IN-FUSED", _fails(msg), "the six products")


def test_the_glue_turns_off_part_by_part_and_checks_the_rest_again(M):
    asked = []

    def run():
        asked.append((M.ROUTE_FUSED, M.GLUE_FUSED, M.RESIDUAL_STEP))
        if M.RESIDUAL_STEP:
            raise RuntimeError("ML5-GLUE SELFTEST: stream_step streams: off by 1e-1 -- FLLIPER_ML5_RESIDUAL_STEP=0 is the separate write + reads")
        if M.ROUTE_FUSED:
            raise RuntimeError("ML5-GLUE SELFTEST (router blocks.3): rows [1] -- FLLIPER_ML5_ROUTE_FUSED=0 is the torch chain")
        return "rest"

    M._glue_boot_check(run)
    assert asked == [(True, True, True), (True, True, False), (False, True, False)] and "ML5-GLUE" in M._WAYS_OFF


def test_the_write_kernels_take_the_stream_step_with_them_and_no_name_is_no_way_back(M):
    M._glue_boot_check(lambda: "off" if not M.GLUE_FUSED else _fails("ML5-GLUE SELFTEST: read_rms2 first: off -- FLLIPER_ML5_GLUE_FUSED=0 is the chain")())
    assert (M.ROUTE_FUSED, M.GLUE_FUSED, M.RESIDUAL_STEP) == (True, False, False)
    with pytest.raises(RuntimeError, match="names no switch"):
        M._glue_boot_check(_fails("ML5-GLUE SELFTEST: something else"))


def test_the_split_and_the_tile_have_their_way_back(monkeypatch):
    from flliper.srt.layers.attention.qsa import sparse_attn as S

    monkeypatch.setattr(S, "_SPLIT_OFF", [None])
    assert S.rows_splits(4, 1, 2048, 32, 170) > 1
    S.split_off("depth 1024 rows 4")
    assert S.rows_splits(4, 1, 2048, 32, 170) == 1
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a: (12, 0))
    monkeypatch.delenv("FLLIPER_ML5_INDEX_TILE", raising=False)
    assert D.score_tile_on(torch.device("cuda", 0))
    D.tile_off("depth 1024 (page)")
    assert not D.score_tile_on(torch.device("cuda", 0))


def test_what_the_loader_runs_through_the_check():
    import inspect

    from flliper.srt.models import mistral_large_5 as M

    src = "".join(inspect.getsource(M).split())
    for name, call in (("GDP-IN-FUSED", "gdp_in_fused_selftest(gdp"), ("GDP-CONV-PREP", "gdp_conv_prep_selftest(gdp"), ("ML5-SPLIT-ATTEND", "_qsa_sa.split_attend_selftest("),
                       ("ML5-INDEX-TILE", "_dsi.tile_selftest(")):
        assert f'_boot_check("{name}",lambda:{call}' in src, name
    assert "_glue_boot_check(lambda:glue_selftest(self.home,model=self.model))" in src
    # ... and the base ones still end the boot
    for call in ('"GDP-PROMPT-SCANSELFTESTOK%s",gdp_prompt_scan_selftest(', '"SDSA-TOPKSELFTESTOK%s;%s",_sdsa.selftest('):
        assert call in src, call
    # the glue asks for no equal bits any more
    glue = inspect.getsource(M.glue_selftest)
    assert ".view(torch.int16) !=" not in glue and ".view(torch.int32) !=" not in glue


def test_the_boot_names_a_failure_as_one():
    import inspect

    from flliper.srt.models import mistral_large_5 as M

    src = inspect.getsource(M)
    for want in ('"FAILED" if _gs._OFF else "OK"', "ML5-INDEX-PERSIST SELFTEST FAILED %s", "ML5-INDEX-ROWS SELFTEST FAILED %s", "ML5-INDEX-STEP SELFTEST FAILED %s"):
        assert want in src
    # the step buffer: released, its last name dropped, given back, then named
    order = [src.index(x) for x in ("_st_txt = _dsi.step_selftest(", "                    del sbuf\n", "index_score_buffer_drop(self.home)", "ML5-INDEX-STEP SELFTEST FAILED %s")]
    assert order == sorted(order)
    # the acceptance test of a candidate reads this phrase (karte/pdv100/pdv100_candidate_test.py)
    assert "(one token a program = the sequence conv by the tolerance contract)" in inspect.getsource(G)
    for mod in (D, G, V):
        text = inspect.getsource(mod)
        assert "SELFTEST conv one token a program differs" not in text and "RESCORE SELFTEST {kind} rows {n_r}: max_rel" not in text


def test_a_failed_step_check_gives_the_buffer_back(monkeypatch):
    from flliper.srt.models import mistral_large_5 as M

    monkeypatch.setattr(D, "_STEP_OFF", [None])
    monkeypatch.setattr(D, "_step_check", lambda *a: "depth 65536 x 512 rows ...")
    assert D.step_selftest("cpu", 4, 128, 2048, torch.empty(8)).startswith("depth 65536") and D.step_off_why() is None
    assert "could not be held" in D.step_selftest("cpu", 4, 128, 2048, None) and "could not be held" in D.step_off_why()
    monkeypatch.setattr(D, "_STEP_OFF", [None])
    monkeypatch.setattr(D, "_step_check", lambda *a: (_ for _ in ()).throw(RuntimeError("ML5-INDEX-STEP SELFTEST (one step, steps of 96 rows against 128): row 3: off")))
    txt = D.step_selftest("cpu", 4, 128, 2048, torch.empty(8))
    assert txt == D.step_off_why() == "(one step, steps of 96 rows against 128): row 3: off"
    monkeypatch.setattr(D, "_step_check", lambda *a: (_ for _ in ()).throw(RuntimeError("CUDA error: launch failed")))
    with pytest.raises(RuntimeError, match="launch failed"):
        D.step_selftest("cpu", 4, 128, 2048, torch.empty(8))
    # the way back: without the buffer every step allocates its own scores
    monkeypatch.setattr(M, "_INDEX_SCORE_BUF", {0: {"buf": torch.empty(8), "owner": None, "ev": None, "busy": False, "handoffs": 0}})
    M.index_score_buffer_drop(torch.device("cuda", 0))
    M.index_score_buffer_drop(torch.device("cuda", 0))
    assert M._INDEX_SCORE_BUF == {} and M.index_score_buffer_acquire(torch.device("cuda", 0)) is None
