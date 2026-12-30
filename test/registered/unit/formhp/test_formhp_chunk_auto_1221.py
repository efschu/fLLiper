# SPDX-License-Identifier: Apache-2.0
"""cauto (the order;
the criterion: the time per generated token).
Pinned: the CLI takes ``auto`` or a number; T(W) = mix x 1000/prefill(W) + 1000/decode(W) takes the smallest (the mix of 21.12.: 8192;
prefill-heavy: the best prefill rate; decode only: the best decode rate), a tie the narrower; the tables interpolate between measured widths
and never extrapolate (a width outside is not weighed, named); no rates: the narrowest, named; a refusal ends the list; the store keeps
one entry per rig and model (the tier-cost key), writes atomically and merges widths; the candidates reach 16384 whatever number a command
had; the launch writes the chosen width and names every width's figures, a number is the pin (nothing planned), ``auto`` outside Form B or
without a heat prior is the inherited default, a Form B launch without the flag chooses (default on); the choice runs BEFORE the first
reader of the width (the launch ledger via _handle_uneven_tp / _handle_gpu_memory_settings) and after the KV format is bound; the ranks
plan the launch's width and never choose; the plan's server-args readers see the launch's args while it plans (launch_view).
MUTANTS caught: the mix ignored, the decode table ignored, extrapolation outside the measured range, candidates capped by a launch number,
a refusal that does not end the list, the pin planned anyway, the choice after the ledger, no server-args view. CPU only."""
from __future__ import annotations

import argparse
import inspect
import json
import logging
import os
import textwrap
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

from flliper.srt import formhp_chunk_auto as ca  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SHARES = {4096: 0.820, 8192: 0.793, 12288: 0.760, 16384: 0.727}
WIN = {4096: 4000.0, 8192: 4010.0, 12288: 4300.0, 16384: 4700.0}
#: prefill: the measured 58k rates of 21.12.; decode: illustrative clean bs8 rates (generated tok/s over 8 seats)
RATES = ca.WidthRates({4096: 7720.0, 8192: 7910.0, 16384: 8117.0}, {4096: 420.0, 8192: 418.0, 12288: 400.0, 16384: 380.0}, "test rates")
MIX_0921 = 9.3
HEAT_ENV = "FLLIPER_FORMHP_HEAT_PRIOR"


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    for k in (ca.ENV_WIDTHS,):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv(HEAT_ENV, "/nonexistent/heat.json")   # named: the choice runs (the plan is injected)


def _ev(calls, refuse=()):
    def evaluate(w):
        calls.append(w)
        if w in refuse:
            raise RuntimeError("LayerSlotError: no place")
        return WIN.get(w), SHARES.get(w, 0.70)
    return evaluate


def test_the_time_rule_takes_the_smallest_time_per_generated_token():
    calls = []
    w, why, rows = ca.pick(_ev(calls), ca.widths(), MIX_0921, RATES)
    assert w == 8192 and calls == [4096, 8192, 12288, 16384] and "T 3.568 ms" in why
    assert [r.width for r in rows] == [4096, 8192, 12288, 16384] and abs(rows[0].t_ms - 3.5856) < 1e-3
    assert abs(rows[2].t_p_ms - 1000.0 / 8013.5) < 1e-9 and abs(rows[2].t_d_ms - 2.5) < 1e-9          # 12288: prefill interpolated
    assert ca.pick(_ev([]), ca.widths(), 1000.0, RATES)[0] == 16384                                    # prefill-heavy: the best prefill
    assert ca.pick(_ev([]), ca.widths(), 0.0, RATES)[0] == 4096                                        # decode only: the best decode
    tie = ca.WidthRates({4096: 8000.0, 8192: 8000.0}, {4096: 400.0, 8192: 400.0}, "tie")
    assert ca.pick(_ev([]), [8192, 4096], MIX_0921, tie)[0] == 4096                                    # a tie: the narrower


def test_the_tables_interpolate_and_never_extrapolate():
    t = {4096: 7720.0, 8192: 7910.0, 16384: 8117.0}
    assert ca.interp(t, 12288) == 8013.5 and ca.interp(t, 8192) == 7910.0
    assert ca.interp(t, 2048) is None and ca.interp(t, 32768) is None and ca.interp({}, 8192) is None
    assert ca.interp({8192: 5.0}, 8192) == 5.0 and ca.interp({8192: 5.0}, 4096) is None
    assert ca.plan_window_us(types.SimpleNamespace(layer_plan=types.SimpleNamespace(metrics={"after_max_branch_us": 4000.0}))) == 4000.0
    assert ca.plan_window_us(types.SimpleNamespace(layer_plan=None)) is None


def test_unmeasured_widths_are_not_weighed_and_no_rates_is_the_narrowest():
    part = ca.WidthRates(dict(RATES.prefill_tok_s), {8192: 418.0, 12288: 400.0}, "part")
    w, why, rows = ca.pick(_ev([]), ca.widths(), MIX_0921, part)
    assert w == 8192 and "not weighed (no measured prefill AND decode rate): [4096, 16384]" in why
    assert rows[0].t_ms is None and "4096: unmeasured" in rows[0].text()
    w, why, rows = ca.pick(_ev([]), ca.widths(), MIX_0921, ca.WidthRates({}, {}, "nothing stored"))
    assert w == 4096 and "no candidate has measured rates (nothing stored)" in why and "the narrowest candidate 4096" in why


def test_a_refusal_ends_the_list():
    calls = []
    w, why, rows = ca.pick(_ev(calls, refuse=(12288,)), ca.widths(), MIX_0921, RATES)
    assert w == 8192 and calls == [4096, 8192, 12288] and [r.width for r in rows] == [4096, 8192]
    assert "from 12288 on the plan refuses" in why
    calls.clear()
    w, why, rows = ca.pick(_ev(calls, refuse=(4096,)), ca.widths(), MIX_0921, RATES)
    assert w == 4096 and rows == [] and "the narrowest candidate 4096" in why


def test_the_store_keeps_one_entry_per_rig_and_model(tmp_path, monkeypatch):
    from flliper.srt import formhp_tier_cost as tc

    monkeypatch.setattr(tc, "model_fingerprint", lambda d: "c72be3f5c5f7b41c")
    monkeypatch.setattr(tc, "cpu_name", lambda path="/proc/cpuinfo": "AMD-Ryzen-9-5950X")
    key = ca.rates_key("/m", (32607, 20480, 20480))
    assert key == "c72be3f5c5f7b41c/32607+20480+20480MiB/AMD-Ryzen-9-5950X"
    assert ca.load_rates(key, str(tmp_path)).prefill_tok_s == {} and "no measured rates" in ca.load_rates(key, str(tmp_path)).how
    ca.write_rate(key, 8192, directory=str(tmp_path), prefill_tok_s=7910.0, decode_bs8_tok_s=418.0, decode_bs1_tok_s=160.0, note="run x")
    ca.write_rate(key, 12288, directory=str(tmp_path), decode_bs8_tok_s=400.0)
    ca.write_rate("other/1MiB/cpu", 4096, directory=str(tmp_path), decode_bs8_tok_s=1.0)
    r = ca.load_rates(key, str(tmp_path))
    assert r.prefill_tok_s == {8192: 7910.0} and r.decode_tok_s == {8192: 418.0, 12288: 400.0} and key in r.how
    d = json.loads((tmp_path / ca.RATES_FILE).read_text())
    assert d["schema"] == ca.RATES_SCHEMA and sorted(d["entries"]) == ["c72be3f5c5f7b41c/32607+20480+20480MiB/AMD-Ryzen-9-5950X", "other/1MiB/cpu"]
    assert d["entries"][key]["decode_bs1_tok_s"] == {"8192": 160.0} and d["entries"][key]["notes"] == {"8192": "run x"}
    assert not [p for p in os.listdir(tmp_path) if ".tmp." in p]


def test_the_cli_takes_auto_or_a_number():
    from flliper.srt.server_args import ServerArgs, _parse_chunked_prefill_size

    for f in (_parse_chunked_prefill_size, ca.cli_width):
        assert f("auto") == "auto" and f(" AUTO ") == "auto" and f("8192") == 8192 and f("-1") == -1
        with pytest.raises(ValueError):
            f("wide")
    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    assert parser.parse_args(["--model-path", "m", "--chunked-prefill-size", "auto"]).chunked_prefill_size == "auto"
    assert parser.parse_args(["--model-path", "m", "--chunked-prefill-size", "16384"]).chunked_prefill_size == 16384
    assert parser.parse_args(["--model-path", "m"]).chunked_prefill_size is None


def test_the_candidates_reach_16384_whatever_number_a_command_had(monkeypatch):
    assert ca.widths() == [4096, 8192, 12288, 16384]
    monkeypatch.setenv(ca.ENV_WIDTHS, "2048,6144,32768")
    assert ca.widths() == [2048, 6144, 32768]


def test_the_launch_writes_the_chosen_width_into_the_server_args(caplog):
    caplog.set_level(logging.INFO, logger=ca.logger.name)
    for raw in ("auto", None):                       # a Form B launch without the flag chooses too (default on)
        sa = types.SimpleNamespace(chunked_prefill_size=raw)
        calls = []
        mix = types.SimpleNamespace(prefill_tokens=93, gen_tokens=10, ratio=MIX_0921, how="test mix")
        assert ca.resolve_launch_width(sa, evaluate=_ev(calls), mix=mix, rates=RATES, form_b=True) == 8192
        assert sa.chunked_prefill_size == 8192 and calls == [4096, 8192, 12288, 16384]
    line = [r.getMessage() for r in caplog.records if r.getMessage().startswith(ca.MARK + " chosen")][0]
    assert "chosen 8192 at the launch" in line and "mix 93 prefill / 10 generated tokens = 9.30 from test mix" in line
    assert "rates from test rates" in line and "cpu_kernel=" in line
    assert "8192: t_p 0.1264 ms, t_d 2.392 ms, T 3.568 ms, plan window 4010 us, 5090 heat 79.3%" in line


def test_a_number_is_the_pin_and_nothing_is_planned():
    for pin in (16384, 4096, -1):
        sa = types.SimpleNamespace(chunked_prefill_size=pin)
        calls = []
        assert ca.resolve_launch_width(sa, evaluate=_ev(calls), form_b=True) == pin
        assert sa.chunked_prefill_size == pin and calls == []


def test_auto_outside_form_b_or_without_a_heat_prior_is_the_inherited_default(monkeypatch):
    sa = types.SimpleNamespace(chunked_prefill_size="auto")
    calls = []
    assert ca.resolve_launch_width(sa, evaluate=_ev(calls), form_b=False) is None and sa.chunked_prefill_size is None
    monkeypatch.delenv(HEAT_ENV, raising=False)
    sa = types.SimpleNamespace(chunked_prefill_size="auto")
    assert ca.resolve_launch_width(sa, evaluate=_ev(calls), form_b=True) is None and sa.chunked_prefill_size is None
    assert calls == []


def _dispatcher_order(src: str) -> None:
    i_kv = src.index("self._handle_kv_int8_format()")
    i_auto = src.index("self._handle_chunked_prefill_auto()")
    i_uneven = src.index("self._handle_uneven_tp()")
    i_mem = src.index("self._handle_gpu_memory_settings(gpu_mem)")
    assert i_kv < i_auto < i_uneven < i_mem, (i_kv, i_auto, i_uneven, i_mem)


def test_the_launch_chooses_before_the_first_reader_of_the_width():
    from flliper.srt import server_args as sa_mod
    from flliper.srt.mem_ledger import engine

    _dispatcher_order(inspect.getsource(sa_mod.ServerArgs.__post_init__))
    assert "chunked_prefill_size=int(server_args.chunked_prefill_size or 0)" in inspect.getsource(engine.DemandInputs.from_server_args)
    body = inspect.getsource(sa_mod.ServerArgs._handle_chunked_prefill_auto)
    assert "_fca.resolve_launch_width(self)" in body


def test_the_ranks_plan_the_launch_width_and_never_choose():
    from flliper.srt import formhp_construct as fc

    src = inspect.getsource(fc.formhp_prepare_process)
    assert "prefill_chunk_tokens=int(getattr(sa, \"chunked_prefill_size\", 0) or 0) or None" in src
    assert src.count("boot = solve_boot_plan(inputs)") == 1 and "boot_with_auto_width" not in inspect.getsource(fc)


def _published():
    from flliper.srt.server_args import get_global_server_args

    try:
        return get_global_server_args()
    except ValueError:                               # "Global server args is not set yet!"
        return None


def _view_shows(view) -> None:
    from flliper.srt.runtime_context import get_context

    ctx = get_context()
    prev = ctx._server_args
    ctx._server_args = None
    try:
        sa = types.SimpleNamespace(model_path="/m", chunked_prefill_size="auto")
        with view(sa):
            assert _published() is sa
        assert _published() is None                  # nothing stays behind
    finally:
        ctx._server_args = prev


def test_the_plan_readers_see_the_launch_args_while_it_plans():
    _view_shows(ca.launch_view)


def _mut(fn, old, new):
    src = textwrap.dedent(inspect.getsource(fn))
    assert src.count(old) == 1, old
    ns = dict(ca.__dict__)
    exec(src.replace(old, new), ns)
    return ns[fn.__name__]


def test_mutant_the_mix_ignored_is_caught(monkeypatch):
    monkeypatch.setattr(ca, "pick", _mut(ca.pick, "float(ratio) * t_p + t_d", "0.0 * t_p + t_d"))
    with pytest.raises(AssertionError):
        test_the_time_rule_takes_the_smallest_time_per_generated_token()


def test_mutant_the_decode_table_ignored_is_caught(monkeypatch):
    monkeypatch.setattr(ca, "pick", _mut(ca.pick, "t_d = None if d is None else 1000.0 / d", "t_d = None if d is None else 1.0"))
    with pytest.raises(AssertionError):
        test_the_time_rule_takes_the_smallest_time_per_generated_token()


def test_mutant_extrapolation_outside_the_measured_range_is_caught(monkeypatch):
    monkeypatch.setattr(ca, "interp", _mut(ca.interp, "if not pts or w < pts[0][0] or w > pts[-1][0]:\n        return None",
                                            "if not pts:\n        return None\n    w = min(max(w, pts[0][0]), pts[-1][0])"))
    with pytest.raises(AssertionError):
        test_the_tables_interpolate_and_never_extrapolate()


def test_mutant_candidates_capped_by_a_launch_number_are_caught(monkeypatch):
    monkeypatch.setattr(ca, "widths", _mut(ca.widths, "if w > 0}", "if 0 < w <= 8192}"))
    with pytest.raises(AssertionError):
        test_the_candidates_reach_16384_whatever_number_a_command_had(monkeypatch)


def test_mutant_a_refusal_that_does_not_end_the_list_is_caught(monkeypatch):
    src = "ended = f\"; from {w} on the plan refuses ({type(exc).__name__}: {str(exc)[:200]})\"\n            break"
    monkeypatch.setattr(ca, "pick", _mut(ca.pick, src, src.replace("break", "continue")))
    with pytest.raises(AssertionError):
        test_a_refusal_ends_the_list()


def test_mutant_the_pin_planned_anyway_is_caught(monkeypatch):
    monkeypatch.setattr(ca, "resolve_launch_width", _mut(ca.resolve_launch_width, "if v is not None and not is_auto(v):", "if False:"))
    with pytest.raises(AssertionError):
        test_a_number_is_the_pin_and_nothing_is_planned()


def test_mutant_the_choice_after_the_ledger_is_caught():
    from flliper.srt import server_args as sa_mod

    src = inspect.getsource(sa_mod.ServerArgs.__post_init__)
    moved = src.replace("        self._handle_chunked_prefill_auto()\n", "", 1).replace(
        "        self._handle_gpu_memory_settings(gpu_mem)\n",
        "        self._handle_gpu_memory_settings(gpu_mem)\n        self._handle_chunked_prefill_auto()\n", 1)
    assert moved != src
    with pytest.raises(AssertionError):
        _dispatcher_order(moved)


def test_mutant_no_server_args_view_is_caught():
    import contextlib

    @contextlib.contextmanager
    def no_view(sa):
        yield

    with pytest.raises(AssertionError):
        _view_shows(no_view)
