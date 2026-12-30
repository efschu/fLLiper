# SPDX-License-Identifier: Apache-2.0
"""main-1224: three models are served by one tree, each starts with the switches it was measured with (formhp_model_switches). CPU only."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

import json
import logging
import os
import re
import subprocess
import sys

import pytest

from flliper.srt import formhp_model_switches as MS

SRT = os.path.dirname(os.path.abspath(MS.__file__))


def _checkpoint(tmp_path, family):
    d = tmp_path / family
    d.mkdir()
    if family == MS.QWEN:
        (d / "config.json").write_text(json.dumps({"architectures": ["Qwen4ExpForConditionalGeneration"]}))
    elif family in (MS.ML5, MS.ML5_EXL3):
        (d / "params.json").write_text(json.dumps({"gdp": {"n_heads": 1}, "hybrid_layer_pattern": "M-EMOE"}))
        if family == MS.ML5_EXL3:
            (d / "config.json").write_text(json.dumps({"architectures": ["MistralLarge5ForCausalLM"], "quantization_config": {"quant_method": "exl3", "bits": 3.0}}))
    else:
        (d / "config.json").write_text(json.dumps({"architectures": ["Qwen3_5MoeForConditionalGeneration"]}))
    return str(d)


@pytest.mark.parametrize("family", [MS.QWEN, MS.ML5, MS.ML5_EXL3, "another model"])
def test_the_checkpoint_says_which_model_it_is(tmp_path, family):
    assert MS.family_of(_checkpoint(tmp_path, family)) == (family if family in MS.DEFAULTS else None)


def test_what_the_start_says_stands_and_nothing_is_set_twice(tmp_path, caplog):
    d, env = _checkpoint(tmp_path, MS.QWEN), {"FLLIPER_FORMHP": "1", "FLLIPER_FORMHP_SHORT_READ": "0", "FLLIPER_FORMHP_OUTPUT_FIRST": "1", "FLLIPER_FORMHP_LEND_ROWS": " "}
    with caplog.at_level(logging.INFO, logger=MS.logger.name):
        done = MS.publish(d, env)
    assert "FLLIPER_FORMHP_SHORT_READ" not in done and env["FLLIPER_FORMHP_SHORT_READ"] == "0" and "FLLIPER_FORMHP_OUTPUT_FIRST" not in done and env["FLLIPER_FORMHP_OUTPUT_FIRST"] == "1"
    assert env["FLLIPER_FORMHP_LEND_ROWS"] == "0" and env["FLLIPER_FORMHP_PFGRAPH_BUCKETS"] == "96,128", "an empty value names none"
    assert "model=qwen" in caplog.text and "the start says otherwise for" in caplog.text and "FORMHP_OUTPUT_FIRST=1" in caplog.text
    assert MS.publish(d, env) == {}


@pytest.mark.parametrize("family, said, ends", [(MS.QWEN, None, False), (MS.ML5, "1", True), (MS.ML5_EXL3, None, True), (MS.ML5_EXL3, "0", False), ("another model", None, False)])
def test_a_start_with_a_switch_that_is_refused_ends_before_it_loads_anything(tmp_path, monkeypatch, family, said, ends):
    """REFUSED names what must be off while a fix is on its way (24.12.2026 for an hour: the lend whose page thread went on beside a prompt's pass); it is empty as a rule."""
    env = {"FLLIPER_FORMHP": "1", **({} if said is None else {"FLLIPER_FORMHP_LEND_ROWS": said})}
    d = _checkpoint(tmp_path, family)
    MS.publish(d, env)
    MS.refuse_unsafe(d, env)
    monkeypatch.setitem(MS.REFUSED, "FLLIPER_FORMHP_LEND_ROWS", "two take the same bytes")
    if ends:
        with pytest.raises(ValueError, match="FLLIPER_FORMHP_LEND_ROWS is on: two take the same bytes"):
            MS.refuse_unsafe(d, env)
        MS.refuse_unsafe(d, {**env, "FLLIPER_FORMHP": "0"})                                 # nothing outside Form B
    else:
        MS.refuse_unsafe(d, env)


@pytest.mark.parametrize("family, wide, piece, ends", [(MS.QWEN, None, None, False), (MS.QWEN, "1", None, True), (MS.QWEN, "64", "1", True), (MS.QWEN, "1", "0", False), (MS.ML5, "1", None, False), (MS.ML5_EXL3, "1", None, False)])
def test_two_that_do_not_go_together_end_the_start_as_early(tmp_path, family, wide, piece, ends):
    """The wide round reads the rows of all seats as one request's; a Qwen's rows lie in the pieces of their seats. Asked for all the same, it was left out with a warning behind a quarter of an hour of loading."""
    env = {"FLLIPER_FORMHP": "1", **({} if wide is None else {"FLLIPER_FORMHP_WIDE_ROUND": wide}), **({} if piece is None else {"FLLIPER_FORMHP_ONE_PIECE": piece})}
    d = _checkpoint(tmp_path, family)
    MS.publish(d, env)
    if ends:
        with pytest.raises(ValueError, match="FLLIPER_FORMHP_WIDE_ROUND and FLLIPER_FORMHP_ONE_PIECE are both on, one of them has to be 0"):
            MS.refuse_unsafe(d, env)
    else:
        MS.refuse_unsafe(d, env)


@pytest.mark.parametrize("env", [{}, {"FLLIPER_FORMHP": "0"}])
def test_nothing_outside_form_b(tmp_path, env):
    before = dict(env)
    assert MS.publish(_checkpoint(tmp_path, MS.ML5), env) == {} and env == before


def test_another_model_starts_with_the_codes_defaults(tmp_path):
    env = {"FLLIPER_FORMHP": "1"}
    assert MS.publish(_checkpoint(tmp_path, "another model"), env) == {} and MS.publish(str(tmp_path / "nothing here"), env) == {}


def test_every_name_in_the_table_is_read_by_the_code():
    """A name nobody reads (renamed, misspelt) would hold nothing back."""
    names = {n for d in MS.DEFAULTS.values() for n in d}
    seen = set()
    for root, _dirs, files in os.walk(os.path.dirname(SRT)):
        for f in files:
            if f.endswith(".py") and f != "formhp_model_switches.py":
                with open(os.path.join(root, f), encoding="utf-8", errors="replace") as fh:
                    seen |= names & set(re.findall(r"FLLIPER_[A-Z0-9_]+", fh.read()))
        if seen == names:
            break
    assert names - seen == set()


#: what the readers of the switches answer in a process that was started with the model's own: (module, question, answer) -- the ones that would change a memory plan, a pass or the tree at once
READERS = {
    MS.QWEN: [("flliper.srt.formhp_plan", "wide_round_mib()", 0), ("flliper.srt.formhp_plan", "draft_vocab_mib()", 2), ("flliper.srt.formhp_va_head", "lend_rows_on()", False), ("flliper.srt.formhp_kv_index_vmm", "on()", False),
              ("flliper.srt.speculative.formhp_short_read", "limit()", 0), ("flliper.srt.layers.moe.formhp_promo", "margin_of(0.65)", 1.0),
              ("flliper.srt.formhp_kv_elastic", "fill_keep_on()", True), ("flliper.srt.formhp_answer_guard", "on()", True), ("flliper.srt.formhp_pfgraph", "configured_buckets()", [96, 128]),
              ("flliper.srt.formhp_pf_overlap", "min_range_rows(2048)", 2048), ("flliper.srt.formhp_pf_overlap", "logprob_on()", True)],
    MS.ML5: [("flliper.srt.formhp_va_head", "lend_rows_on()", False), ("flliper.srt.formhp_kv_index_vmm", "on()", True), ("flliper.srt.formhp_pool_rebuild", "on()", True),
             ("flliper.srt.formhp_chunk_fit", "soft_line_on()", True), ("flliper.srt.formhp_chunk_fit", "small_pass_room_mib()", 0.0), ("flliper.srt.formhp_seats", "next_pass_on()", True),
             ("flliper.srt.formhp_pf_overlap", "a_chunks(4, 2, 6500, 2048)", 2), ("flliper.srt.formhp_kvstream", "roll_on()", True), ("flliper.srt.formhp_kvstream", "many_on()", True), ("flliper.srt.layers.moe.formhp_move_first", "on()", True),
             ("flliper.srt.layers.moe.formhp_graph_ops", "tail_quick_enabled()", True), ("flliper.srt.layers.moe.formhp_graph_ops", "door_early_enabled()", True),
             ("flliper.srt.layers.moe.formhp_ahead_copies", "on()", True), ("flliper.srt.layers.moe.formhp_xchg_batch", "on()", True), ("flliper.srt.formhp_denseclock", "denseclock_from_env(cuda=False) is None", False),
             ("flliper.srt.formhp_plan", "wide_round_mib()", 16), ("flliper.srt.layers.moe.ml5_experts_way", "word()", "marlin"), ("flliper.srt.speculative.formhp_short_read", "limit()", None), ("flliper.srt.formhp_pf_overlap", "min_range_rows(2048)", 1024),
             ("flliper.srt.formhp_pf_overlap", "logprob_on()", True)],
    MS.ML5_EXL3: [("flliper.srt.formhp_plan", "wide_round_mib()", 0), ("flliper.srt.formhp_va_head", "lend_rows_on()", True), ("flliper.srt.formhp_kv_index_vmm", "on()", True),
                  ("flliper.srt.layers.moe.formhp_xchg_batch", "on()", False), ("flliper.srt.layers.moe.formhp_promo", "_rule_name()", "looks"), ("flliper.srt.formhp_l2pf", "at_tail()", False),
                  ("flliper.srt.formhp_window_fork", "WINDOW.on()", True), ("flliper.srt.formhp_window_fork", "WINDOW.beside_first()", False), ("flliper.srt.formhp_window_fork", "DRAFT.on()", False),
                  ("flliper.srt.formhp_stream_reserve", "on()", False), ("flliper.srt.formhp_short_first", "own_pass_on()", False), ("flliper.srt.speculative.formhp_short_read", "limit()", 0),
                  ("flliper.srt.formhp_pf_overlap", "min_range_rows(2048)", 1024)],
}
for _family in READERS:                  # SCHEDULER_RULES R2z: the Qwen's start names a group, whose own rule holds the second of two back; the 95B has its own (FORMHP-TWINS), the 422B's is off until it has run with its cards
    READERS[_family] += [("flliper.srt.formhp_twins", "on()", _family == MS.ML5), ("flliper.srt.pdflip.d_twin_pass", "newcomers_wait()", _family != MS.ML5_EXL3)]


@pytest.mark.parametrize("family", sorted(READERS))
def test_the_readers_answer_what_the_model_ran_with(tmp_path, family):
    """In a process of its own, started through the server's own arguments' place for it: the environment the ranks inherit."""
    code = ("import importlib, json, os, sys\n"
            "from flliper.srt import formhp_model_switches as MS\n"
            f"MS.publish({_checkpoint(tmp_path, family)!r})\n"
            f"print('ANSWERS', json.dumps([eval('m.' + q, {{'m': importlib.import_module(n)}}) for n, q, _a in {[(n, q, None) for n, q, _a in READERS[family]]!r}]))\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FLLIPER_FORMHP") and not k.startswith("FLLIPER_ML5")}
    env.update(FLLIPER_FORMHP="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=os.pathsep.join([os.path.dirname(os.path.dirname(SRT))] + [p for p in (env.get("PYTHONPATH") or "").split(os.pathsep) if p]))
    env.pop("FLLIPER_PDFLIP_GROUP", None)
    if family == MS.QWEN:
        env["FLLIPER_PDFLIP_GROUP"] = "D"
    env["FLLIPER_FORMHP_TAKEN_OVER"] = "0"                 # (what it ran with before it took the others' over)
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)
    line = next((x for x in r.stdout.splitlines() if x.startswith("ANSWERS ")), None)
    assert line is not None, r.stderr[-2000:]
    got = json.loads(line[len("ANSWERS "):])
    assert [(n, q, g) for (n, q, _a), g in zip(READERS[family], got)] == READERS[family]


def test_the_launchers_own_plan_reckons_with_the_models_switches_and_hands_nothing_on(tmp_path, monkeypatch):
    """The Qwen's launcher solves the plan in its own process, in front of the server that publishes. MUTANT (without ``published``): 16 MiB for the wide round, the lent rows and the seven recorded widths of a model that runs without."""
    import types

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_plan, formhp_va_head
    from flliper.srt.pdflip import formhp_launch as FL

    for n in {n for d in MS.DEFAULTS.values() for n in d} | {"FLLIPER_FORMHP", "FLLIPER_FORMHP_PEER_CARDS", "FLLIPER_FORMHP_EXTERNAL_PEERS", "FLLIPER_FOREIGN_RANKS"}:
        monkeypatch.delenv(n, raising=False)
    monkeypatch.setenv("FLLIPER_FORMHP_LEND_ROWS", "")                     # named without a value: it comes back like that
    seen = []

    def solve(_inputs):
        seen.append((formhp_plan.wide_round_mib(), formhp_va_head.lend_rows_on(), os.environ.get("FLLIPER_FORMHP_PFGRAPH_BUCKETS")))
        return "plan"

    monkeypatch.setattr(fc, "solve_boot_plan", solve)
    monkeypatch.setattr(fc, "plan_lines", lambda boot: [boot])
    before = dict(os.environ)
    opts = types.SimpleNamespace(model_path=_checkpoint(tmp_path, MS.QWEN), heat_prior="", drafter="dflash2", dense_quant="", head_quant="", shared_hc_quant="", vision="off")
    assert FL.boot_plan_lines([types.SimpleNamespace(total_mib=m) for m in (32607, 20480, 20480)], opts) == ["plan"]
    assert seen == [(0, False, "96,128")] and dict(os.environ) == before
    with pytest.raises(ZeroDivisionError):
        with MS.published(opts.model_path) as done:
            assert len(done) == len(MS.DEFAULTS[MS.QWEN]) and os.environ["FLLIPER_FORMHP_LEND_ROWS"] == "0"
            1 // 0
    assert dict(os.environ) == before


def test_the_kv_ladder_keeps_the_cut_of_the_host_cards_rows(monkeypatch):
    """main-1224: the Qwen's host has address headroom of its K/V ladder, whose executor cuts the exchange at the rows with pages. The cut of a host that lends rows WITHOUT a ladder stays away from it,
    also in a boot without an exchange driver. MUTANT (ace10d3b64): the ladder's boot takes the fixed cut first, and refuses to start without a driver."""
    import inspect
    import types

    import torch

    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_kv_elastic as ke

    says = "ladder" in inspect.signature(fc._lend_rows_wire).parameters          # (a tree whose wiring is not told of the ladder runs into the checks below, not into a TypeError)

    def wire(driver, ladder):
        parts = types.SimpleNamespace(host=types.SimpleNamespace(driver=driver))
        fc._lend_rows_wire(parts, [], None, **({"ladder": ladder} if says else {}))

    m = types.SimpleNamespace(w13_weight_packed=torch.zeros(12, 1), _formhp_va_rows=4)
    monkeypatch.setattr(ke, "host_blocks", lambda blocks: [(0, m)])
    drv = types.SimpleNamespace(slot_bound=None, slot_bound_gen=None)
    wire(drv, True)
    assert drv.slot_bound is None and drv.slot_bound_gen is None, "the ladder's executor sets it, from its own arena"
    wire(None, True)                                                     # its boot starts without an exchange as well
    wire(drv, False)
    assert drv.slot_bound(0) == 8                                        # born with 12 rows, 4 of them without pages
    with pytest.raises(fc.FormhpConstructError):
        wire(None, False)
    src = inspect.getsource(fc)
    assert "_lend_rows_wire(parts, blocks, lend_arena, ladder=bool(elastic and arena is not None))" in src      # the construction says so


def test_a_prompts_arena_keeps_the_gigabyte_free_where_the_pass_beside_it_does(monkeypatch):
    """The Qwen's line lets the arena of a prompt take up to half of the gigabyte the plan keeps free (a2df2d5609), later the pass itself (FLLIPER_FORMHP_SOFT_LINE), and the 95B's since it has
    been measured. The 422B has the switch off: its passes stay above the line, and the arena came down to it all the same."""
    from flliper.srt import formhp_chunk_fit as cf

    mib = 1 << 20
    monkeypatch.setattr(cf, "plan_line_mib", lambda: 1024)
    for family, values in MS.DEFAULTS.items():
        monkeypatch.delenv("FLLIPER_FORMHP_SOFT_LINE", raising=False)
        if "FLLIPER_FORMHP_SOFT_LINE" in values:
            monkeypatch.setenv("FLLIPER_FORMHP_SOFT_LINE", values["FLLIPER_FORMHP_SOFT_LINE"])
        assert cf._arena_soft_bytes(2 * mib, 626 * mib) == (0 if family == MS.ML5_EXL3 else 312 * mib), family


def test_the_wider_window_of_a_long_prompt_keeps_its_bar_where_it_never_ran(monkeypatch):
    """The Qwen's line takes the virtual window for any gain once its model is fitted (089680fe0e), and FORMHP-LAYERPF decides on every prompt of the two Mistral models as well: a window of several ranges
    has never run there. The recorded passes and the window came down to zero in one commit; the table had the first bar only."""
    from flliper.srt import formhp_layerpf as LP

    const = LP.CostModel()
    fit = LP.CostModel(knee_rows=const.threshold_rows())
    for family, values in MS.DEFAULTS.items():
        monkeypatch.delenv("FLLIPER_FORMHP_LAYERPF_ANY_GAIN", raising=False)
        if "FLLIPER_FORMHP_LAYERPF_ANY_GAIN" in values:
            monkeypatch.setenv("FLLIPER_FORMHP_LAYERPF_ANY_GAIN", values["FLLIPER_FORMHP_LAYERPF_ANY_GAIN"])
        bars = tuple(LP.gain_needed(m, b) for m in (const, fit) for b in (LP.MIN_GAIN, LP.PIPE_MIN_GAIN))
        assert bars == ((0.10, 0.05, 0.0, 0.0) if family == MS.QWEN else (0.10, 0.05, 0.10, 0.05)), family


def test_asking_a_server_whether_it_lives_moves_no_expert_on_any_model(monkeypatch):
    """What only answers a health question or a ping teaches the placement nothing, whichever model answers (formhp_probes, measured on the 95B: 574 questions, 1 560 moves of experts)."""
    import types

    from flliper.srt import formhp_probes as P

    def batch(rid, new, n):
        return types.SimpleNamespace(reqs=[types.SimpleNamespace(rid=rid, sampling_params=types.SimpleNamespace(max_new_tokens=new), origin_input_ids=[1] * n)])

    for family, values in MS.DEFAULTS.items():
        monkeypatch.delenv(P.ENV, raising=False)
        for name, value in values.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setattr(P, "NOW", [False])
        assert P.note_batch(batch("HEALTH_CHECK_1", 1, 1)) and P.note_batch(batch("ping", 1, 12)) and not P.note_batch(batch("r1", 512, 3000)), family


#: the page's columns, each with the start script it speaks of. The last model has no family in the module: its values stand in its script alone
DEEPSEEK = "deepseek"
SCRIPTS = {MS.QWEN: "qwen3.8-flash-next.sh", MS.ML5: "nemochonk-nano-95b.sh", MS.ML5_EXL3: "nemochonk-flash-422b.sh", DEEPSEEK: "deepseek-v4.1-flash.sh"}
#: what DeepSeek's script sets that is no choice of the model's: the machine's cards and folders, the process
NOT_THE_MODELS = {"FLLIPER_" + n for n in (
    "PROJECTION_MANIFEST DS41_EMBED_DIR DS41_ENGRAM_DIR FOREIGN_RANKS FORMHP_PEER_CARDS EXL3_EXT_DIR FORMHP FORMHP_SHM_DIR FORMHP_CPU_LIB_DIR FORMHP_GRAPH_LIB_DIR FORMHP_V100_RUN_ROWS FORMHP_V100_SPARE_SLOTS "
    "FORMHP_L3D_DIR FORMHP_L3D_GIB PDFLIP_EVIDENCE_DIR BARLINK_LAUNCH_DUMP FORMHP_SERVING_DEADLINE_S GIL_SWITCH_INTERVAL_MS PDFLIP_GC_FREEZE PDFLIP_GC_WARN_SECS").split()}


def _page():
    """docs/flliper/model_defaults.md -> {switch: (the code's default, {model: value})}."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(SRT))), "docs", "flliper", "model_defaults.md")
    if not os.path.exists(path):
        pytest.skip("a copy of the tree without docs/")
    out, head, columns = {}, "", lambda row: len(re.findall(r"(?<!\\)\|", row))
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            head = line if line.startswith("| Switch |") else head if line.startswith("|") else ""
            assert not head or columns(line) == columns(head), f"a row without all of its columns: {line[:60]}"
            m = re.match(r"\| `([A-Z0-9_]+)` \| .* \| (.*?) \| (.*?) \| (.*?) \| (.*?) \| (.*?) \|$", line)
            if m:
                assert "FLLIPER_" + m[1] not in out, m[1]
                out["FLLIPER_" + m[1]] = (m[2], {k: v for k, v in zip(SCRIPTS, m.groups()[2:]) if v != "\u2013"})
    return out


def _script(name):
    """A file of scripts/serve without its comments."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(SRT))), "scripts", "serve", name)
    if not os.path.exists(path):
        pytest.skip("a copy of the tree without scripts/")
    with open(path, encoding="utf-8") as fh:
        return re.sub(r"(?m)(^|\s)# .*$", "", fh.read())


def _sets(text):
    """What a start script hands to the server, {switch: value}; of two values the last one, as docker does."""
    return {n: v.strip('"') for n, v in re.findall(r'env_ "?(FLLIPER_[A-Z0-9_]+)=("[^"]*"|[^\s;]+)', text)}


@pytest.mark.parametrize("model", SCRIPTS)
def test_the_page_says_what_holds_with_the_start_script(tmp_path, model):
    """A column says what a server has that was started with the model's script: what the script sets, then what the module adds to it, a dash where that is the code's default. What is changed in a script or in
    the module is changed on the page too."""
    page, script = _page(), _script(SCRIPTS[model])
    named = [n for n in re.findall(r"\b(FLLIPER_[A-Z0-9_]+)=", script + _script("common.sh")) if n in page]
    always = [n for n in re.findall(r'(?m)^env_ (FLLIPER_[A-Z0-9_]+)=(?:"[^"$]*"|[^\s;"$]+)\s*$', script) if n in page]
    assert named == always, "a switch of the page stands on a line of its own in the model's script: under a condition, out of a variable or in common.sh the page could not say what holds"
    env = _sets(script)
    assert env["FLLIPER_FORMHP"] == "1" and set(MS.DEFAULTS.get(model, ())) <= set(page)
    MS.publish(_checkpoint(tmp_path, model), env)
    assert {n: cells.get(model) for n, (_code, cells) in page.items()} == {n: env[n] if env.get(n, code) != code else None for n, (code, _cells) in page.items()}


def test_deepseeks_values_are_what_its_start_script_sets():
    """What that script sets beside the column stands in a table of its own. A value that is changed there, or a switch that is added, is changed here too."""
    page, root, sets = _page(), os.path.dirname(os.path.dirname(os.path.dirname(SRT))), _sets(_script(SCRIPTS[DEEPSEEK]))
    assert len(sets) > 40 and not any(DEEPSEEK in str(family) for family in MS.DEFAULTS)
    with open(os.path.join(root, "docs", "flliper", "model_defaults.md"), encoding="utf-8") as fh:
        part = fh.read().split("## DeepSeek-V4.1-Flash", 1)[1].split("\n## ", 1)[0]
    rows = {"FLLIPER_" + n: (code, v) for n, code, v in re.findall(r"^\| `([A-Z0-9_]+)` \| [^|]+ \| ([^|]+) \| ([^|]+) \|$", part, re.M)}
    assert {n: v for n, (_code, v) in rows.items()} == {n: v for n, v in sets.items() if n not in page and n not in NOT_THE_MODELS}
    from flliper.srt import environ as E

    for n, (code, _v) in rows.items():
        d = getattr(vars(E.Envs).get(n), "default", None) if hasattr(E, "Envs") else None
        assert d is None or code == ("(empty)" if d == "" else str(int(d)) if isinstance(d, bool) else str(d)), n


def test_the_page_names_the_codes_own_defaults():
    from flliper.srt import environ as E

    seen = 0
    for name, (code, _models) in _page().items():
        field = vars(E.Envs).get(name) if hasattr(E, "Envs") else None
        if field is None or not hasattr(field, "default"):
            continue                                                     # read straight from the environment, at its own place
        d, seen = field.default, seen + 1
        assert code == ("(empty)" if d == "" else str(int(d)) if isinstance(d, bool) else str(d)), name
    assert seen > 30


def test_the_page_says_where_a_rule_that_is_on_for_all_has_run():
    """What came from one model and is on for all three stands on the page with the models whose cards it has run on."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(SRT))), "docs", "flliper", "model_defaults.md")
    if not os.path.exists(path):
        pytest.skip("a copy of the tree without docs/")
    with open(path, encoding="utf-8") as fh:
        rows = re.findall(r"^\| `([A-Z0-9_]+)` \| [^|]+ \| (ran|not yet|no effect) \| (ran|not yet|no effect) \| (ran|not yet|no effect) \|$", fh.read(), re.M)
    assert len(rows) >= 4 and all("not yet" in r[1:] for r in rows), "a rule that has run with every model needs no line here"      # (one that has run with none does)
    for name, *_ran in rows:
        full = "FLLIPER_" + name
        assert full not in _page() and not any(full in d for d in [*MS.DEFAULTS.values(), *(_sets(_script(s)) for s in SCRIPTS.values())]), f"{name} differs per model: it belongs in the tables above"
        assert subprocess.run(["grep", "-rlE", "--include=*.py", full, SRT], capture_output=True, text=True).stdout.split(), name


def test_what_is_off_only_until_it_is_measured_says_what_is_missing():
    """A new rule is on by default; what is off for a model until somebody has run it there says what exactly is missing, in the table and on the page, and can be turned in a running server -- or both say that it
    is read at the start."""
    from flliper.srt.formhp_pf2b_switches import NAMES

    with open(MS.__file__, encoding="utf-8") as fh:
        said_there = re.findall(r'^    "(FLLIPER_[A-Z0-9_]+)": "[^"]*", +# missing( \(start\))?: \S', fh.read(), re.M)
    waits, at_the_start = {n for n, _s in said_there}, {n for n, s in said_there if s}
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(SRT))), "docs", "flliper", "model_defaults.md")
    if not os.path.exists(path):
        pytest.skip("a copy of the tree without docs/")
    with open(path, encoding="utf-8") as fh:
        part = fh.read().split("## Next to be measured", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `([A-Z0-9_]+)`(?: \(start\))? \| ([^|]+) \| ([^|]+) \| ([^|]+) \|$", part, re.M)
    assert at_the_start == {"FLLIPER_" + n for n in re.findall(r"^\| `([A-Z0-9_]+)` \(start\) \|", part, re.M)}
    assert rows and {"FLLIPER_" + n for n, *_ in rows} == waits and all(len(c.strip()) > 3 for _n, *cells in rows for c in cells)
    said = {"FLLIPER_" + n: " ".join(cells) for n, *cells in rows}
    for name in waits:
        held = {m for m in MS.DEFAULTS if name in MS.DEFAULTS[m]}
        assert (name in NAMES) != (name in at_the_start) and held, name    # it waits on the models that have not run with it yet
        cells = dict(zip((MS.QWEN, MS.ML5, MS.ML5_EXL3), next(c for n, *c in rows if "FLLIPER_" + n == name)))
        others = ("No effect: ", "Nothing: it is on") if len(held) == 1 else "Nothing: it is on"        # (held by one: the others' code does not read it, or had it first)
        assert {m for m, c in cells.items() if c.startswith(others)} == set(MS.DEFAULTS) - held, name
    page = _page()                                                         # what a model waits for although it has it on with its start script: the words in front of the table say so
    on = {m: {n for n in waits & set(values) if m not in page[n][1]} for m, values in MS.DEFAULTS.items()}
    assert on == {MS.QWEN: set(), MS.ML5: set(), MS.ML5_EXL3: waits & set(MS.taken_over(MS.ML5_EXL3, {})) | {"FLLIPER_" + n for n in re.findall(r"`([A-Z0-9_]+)`", part.split("\n|", 1)[0])}}


def test_the_start_publishes_before_anything_else_reads():
    import inspect

    from flliper.srt.server_args import ServerArgs

    src = inspect.getsource(ServerArgs.__post_init__)
    i = src.index("self._handle_form_b_model_switches()")
    assert src.index("self._handle_model_source_paths()") < i < src.index("self._handle_multimodal()")
    own = inspect.getsource(ServerArgs._handle_form_b_model_switches)
    assert own.index("formhp_model_switches.publish(self.model_path)") < own.index("formhp_model_switches.refuse_unsafe(self.model_path)")


def test_what_the_422b_takes_over_and_the_way_back(tmp_path):
    d, start = _checkpoint(tmp_path, MS.ML5_EXL3), {"FLLIPER_FORMHP": "1"}
    names = MS.taken_over(MS.ML5_EXL3, start)
    assert len(names) == len(set(names)) and set(names) <= set(MS.DEFAULTS[MS.ML5_EXL3])      # each is one the table holds back
    env = dict(start)
    new = MS.publish(d, env)
    assert not set(new) & set(names) and not set(names) & set(env)                             # the code's default is read
    for k in ("FLLIPER_ML5_INDEX_ROWS", "FLLIPER_ML5_TOPK_FLASHINFER", "FLLIPER_FORMHP_KVS_MANY", "FLLIPER_ML5_WINDOW_RANK"):
        assert k in names
    for k in ("FLLIPER_FORMHP_SHORT_READ", "FLLIPER_FORMHP_WIDE_ROUND", "FLLIPER_FORMHP_BUFSWAP_BATCH", "FLLIPER_FORMHP_MTP_RING_CELLS"):
        assert new[k] == MS.DEFAULTS[MS.ML5_EXL3][k]                                           # held back for a reason
    assert MS.publish(d, dict(start, FLLIPER_FORMHP_TAKEN_OVER="0")) == MS.DEFAULTS[MS.ML5_EXL3]
    said = dict(start, FLLIPER_ML5_INDEX_ROWS="0")
    MS.publish(d, said)
    assert said["FLLIPER_ML5_INDEX_ROWS"] == "0"                                               # what the start says stands
    assert not MS.taken_over(MS.QWEN, start) and not MS.taken_over(MS.ML5, start)
