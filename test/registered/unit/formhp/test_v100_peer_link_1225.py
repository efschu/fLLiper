# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PEER-LINK: a partner card's link is measured at the start (entrypoints/foreign_rank_links, formhp_v100_container/link_probe.py), and the plan prices and orders the card by that rate.

The probe is run as the launcher runs it, as a process of its own, against a driver library made here: its copies take as long as a link of the wanted rate would."""
from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import os
import shutil
import subprocess
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest

from flliper.srt import formhp_class_cost as cc, formhp_topology as topo
from flliper.srt.entrypoints import foreign_rank as fr, foreign_rank_links as links
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
A, B = "0000:14:00.0", "0000:11:00.0"
CARDS = (f"name=3080a,link=20.45,prefill=1;name=3080b,link=20.45,prefill=1;name=v100a,kernel=sm70_nvfp4_fp16,dtype=fp16,link=11.1,prefill=1,bdf={A};"
         f"name=v100b,kernel=sm70_nvfp4_fp16,dtype=fp16,link=3.3,prefill=0,bdf={B}")
WIDE, SLOW = "sm70_nvfp4_fp16/fp16", "sm70_nvfp4_fp16/fp16/slowlink"
PRICES = f"marlin/bf16=69.44,0.1139,lookups;{WIDE}=95.23,0.2021,lookups,13.4;{SLOW}=190,0.5626,lookups,1.65"

DRIVER = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
static double env(const char *n) { const char *v = getenv(n); return v ? atof(v) : 0.0; }
static void told(const char *what) { const char *p = getenv("STUB_SAID"); FILE *f = p ? fopen(p, "a") : 0; if (f) { fprintf(f, "%s %s\n", what, getenv("CUDA_VISIBLE_DEVICES")); fclose(f); } }
static int copy(double gbs, size_t n) { struct timespec t = {0, (long)(n / gbs)}; if (t.tv_nsec >= 1000000000L) { t.tv_sec = t.tv_nsec / 1000000000L; t.tv_nsec %= 1000000000L; } nanosleep(&t, 0); return 0; }
int cuInit(unsigned f) { return 0; }
int cuDeviceGet(int *d, int i) { *d = 7; return i ? 101 : 0; }
int cuCtxCreate_v2(void **c, unsigned f, int d) { told("context"); *c = malloc(1); return d == 7 ? (int)env("STUB_CTX_RC") : 101; }
int cuCtxDestroy_v2(void *c) { told("gone"); return 0; }
int cuMemHostAlloc(void **p, size_t n, unsigned f) { *p = malloc(n); return 0; }
int cuMemAlloc_v2(unsigned long long *p, size_t n) { *p = 4096; return (int)env("STUB_ALLOC_RC"); }
int cuMemcpyHtoD_v2(unsigned long long d, const void *h, size_t n) { return d == 4096 && ((const char *)h)[n - 1] == 0x5A ? copy(env("STUB_TO"), n) : 1; }
int cuMemcpyDtoH_v2(void *h, unsigned long long d, size_t n) { return d == 4096 && h ? copy(env("STUB_BACK"), n) : 1; }
"""


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    d = tmp_path_factory.mktemp("driver")
    (d / "stub.c").write_text(DRIVER)
    subprocess.run([shutil.which("gcc") or "cc", "-shared", "-fPIC", "-o", str(d / "libcuda.so.1"), str(d / "stub.c")], check=True)
    wrapper = d / "nvv.sh"                                                         # what nvv_c.sh does for the command it runs: the driver's folder first
    wrapper.write_text(f'#!/bin/bash\nexport LD_LIBRARY_PATH={d}\nexec "$@"\n')
    wrapper.chmod(0o755)
    return d


def _spec(driver, rank, bdf, **env):
    return fr.ForeignRankSpec(tp_rank=rank, python=sys.executable, wrapper=str(driver / "nvv.sh"), bdf=bdf, env=tuple(sorted({"CUDA_VISIBLE_DEVICES": f"GPU-{rank}", **env}.items())))


def test_the_probe_measures_the_rate_of_a_copy(driver, tmp_path):
    said = tmp_path / "said"
    got = links.measure_card(_spec(driver, 4, B, STUB_TO="3.3", STUB_BACK="1.65", STUB_SAID=str(said)), environ={"LD_PRELOAD": "/nowhere.so", "CUDA_VISIBLE_DEVICES": "GPU-of-the-server"})
    assert 2.9 < got["to_gbs"] <= 3.31 and 1.5 < got["back_gbs"] <= 1.66 and got["width"] is None
    assert said.read_text().split("\n")[:2] == ["context GPU-4", "gone GPU-4"]     # on its own card, and nothing is left there


@pytest.mark.parametrize("env, why", [({"STUB_CTX_RC": "100"}, "cuCtxCreate_v2: CUDA error 100"), ({"STUB_ALLOC_RC": "2"}, "cuMemAlloc_v2: CUDA error 2")])
def test_a_card_that_does_not_answer_is_named(driver, tmp_path, env, why):
    said = tmp_path / "said"
    with pytest.raises(RuntimeError, match=why):
        links.measure_card(_spec(driver, 4, B, STUB_TO="3.3", STUB_BACK="3.3", STUB_SAID=str(said), **env), environ={})
    assert ("gone" in said.read_text()) is ("STUB_ALLOC_RC" in env)                # a context that was made goes, too


def test_every_card_one_after_the_other_and_the_slower_way_counts(driver, tmp_path, caplog):
    said, e = tmp_path / "said", {links.ENV_LINKS: f"{B}=1.65"}
    both = {4: _spec(driver, 4, B, STUB_TO="3.3", STUB_BACK="3.0", STUB_SAID=str(said)), 3: _spec(driver, 3, A, STUB_TO="12.0", STUB_BACK="13.0", STUB_SAID=str(said))}
    with caplog.at_level(logging.INFO):
        got = links.measure(both, e)
    assert 10.0 < got[A] <= 12.1 and 2.7 < got[B] <= 3.01 and links.parse_links(e[links.ENV_LINKS]) == got
    assert said.read_text().split() == ["context", "GPU-3", "gone", "GPU-3", "context", "GPU-4", "gone", "GPU-4"], "never two at a time"
    assert [r.getMessage().split(":")[0] for r in caplog.records if links.MARK in r.getMessage()] == [f"{links.MARK} rank 3 0000", f"{links.MARK} rank 4 0000"]


def test_a_measurement_that_fails_leaves_the_profiles_numbers(caplog):
    spec = lambda r, b: fr.ForeignRankSpec(tp_rank=r, bdf=b, env=(("CUDA_VISIBLE_DEVICES", "GPU-x"),))  # noqa: E731

    def runner(argv, env):
        assert argv[-1] in (A, B) and argv[-3] == "-I" and not {"LD_PRELOAD", "PYTHONHOME", "FLLIPER_V100_TMS_SO"} & set(env), "the rank's clean environment, not the server's"
        if argv[-1] == A:
            raise subprocess.TimeoutExpired(argv, 20.0)
        return "a line of somebody else\n" + json.dumps(dict(to_gbs=rate, back_gbs=rate, width=4, gts=8.0, ms=400)) + "\n"

    for rate, left in ((3.3, {B: 3.3}), (0.0, {}), (900.0, {})):
        own = {"LD_PRELOAD": "/x.so", "PYTHONHOME": "/x"}
        e = {links.ENV_LINKS: f"{A}=13.4", **own}
        with caplog.at_level(logging.INFO):
            caplog.clear()
            assert links.measure({3: spec(3, A), 4: spec(4, B)}, e, runner) == left
        text = " ".join(r.getMessage() for r in caplog.records)
        assert f"rank 3 {A} NOT measured (TimeoutExpired" in text and ("(x4 at 8 GT/s)" in text) is bool(left)
        assert e == {**own, **({links.ENV_LINKS: f"{B}=3.3"} if left else {})}      # and the rate of another start is gone
    e = {links.ENV_PROBE: "0", links.ENV_LINKS: f"{B}=1.65"}
    assert links.measure({4: spec(4, B)}, e, lambda *a: pytest.fail("switched off")) == {} and e == {links.ENV_PROBE: "0"}
    assert links.measure({}, {}) == {} and links.parse_links(f"{B}=3.3, {A}=fast,x,{A}=0") == {B: 3.3}


def test_the_measured_rate_stands_over_the_profiles(monkeypatch):
    env = {topo.PEER_CARDS_ENV: CARDS}
    plain = topo.peer_cards_from_env(4, env)
    assert [c.link_gbs for c in plain] == [20.45, 20.45, 11.1, 3.3] and not any(c.link_measured for c in plain)
    env[links.ENV_LINKS] = f"{A}=13.4,{B.upper().lower()}=1.65"
    now = topo.peer_cards_from_env(4, env)
    assert [c.link_gbs for c in now] == [20.45, 20.45, 13.4, 1.65] and [c.link_measured for c in now] == [False, False, True, True]
    assert [dataclasses.replace(c, link_gbs=0.0, link_measured=False) for c in now] == [dataclasses.replace(c, link_gbs=0.0) for c in plain], "nothing else of a card changes"
    assert "link=1.65GB/s measured" in now[3].describe() and "measured" not in now[0].describe()
    env[links.ENV_LINKS] = f"{B}=6.6"                                              # eight lanes: no slow link any more
    assert cc.class_name(topo.peer_cards_from_env(4, env)[3]) == WIDE and cc.class_name(plain[3]) == SLOW


def _costs(rates, prices=PRICES):
    env = {topo.PEER_CARDS_ENV: CARDS, cc.ENV_US: prices, **({links.ENV_LINKS: rates} if rates else {})}
    return cc.class_costs_for(topo.peer_cards_from_env(4, env), None, env=env).by_class


def test_the_price_is_taken_at_the_rate_of_this_start():
    as_written = _costs("")
    assert (as_written[SLOW].fixed_us, as_written[SLOW].per_us) == (190.0, 0.5626) and "taken at" not in as_written[SLOW].source
    two, four = _costs(f"{A}=13.4,{B}=1.65"), _costs(f"{A}=13.4,{B}=3.3")
    assert two[SLOW].fixed_us == pytest.approx(190.0) and two[SLOW].per_us == pytest.approx(0.5626)
    assert four[SLOW].fixed_us == pytest.approx(136.0, abs=0.2) and four[SLOW].per_us == pytest.approx(0.357, abs=1e-3)      # the kernel's time stays, the link's part halves
    assert four[SLOW].kind == "explicit" and "190+0.5626 at 1.65 GB/s, taken at the 3.3 this start measured" in four[SLOW].source
    assert (four[WIDE].fixed_us, four[WIDE].per_us) == pytest.approx((95.23, 0.2021)) and (four["marlin/bf16"].fixed_us, four["marlin/bf16"].per_us) == (69.44, 0.1139)
    fixed = [_costs(f"{A}=13.4,{B}={r}")[SLOW].fixed_us for r in (0.8, 1.65, 3.3, 5.9)]
    assert fixed == sorted(fixed, reverse=True) and fixed[0] > 270 and fixed[-1] > 95.23


def test_one_price_alone_or_a_rate_nobody_measured_changes_nothing():
    alone = PRICES.replace(",13.4", "")
    for rates, prices in ((f"{B}=3.3", alone), (f"{B}=3.3", PRICES.replace(",1.65", "")), (f"{A}=13.4", PRICES), ("", PRICES)):
        c = _costs(rates, prices)[SLOW]
        assert (c.fixed_us, c.per_us) == (190.0, 0.5626) and "taken at" not in c.source, (rates, prices)
    over, rates = cc.parse_override(PRICES), cc.parse_override_rates(PRICES)
    assert rates == {WIDE: 13.4, SLOW: 1.65} and over[SLOW] == (190.0, 0.5626, "lookups")
    assert 80.0 < cc.at_link_rate(WIDE, over, rates, 130.0)[0] < 95.23
    steep = {WIDE: (20.0, 0.1, "lookups"), SLOW: (190.0, 0.9, "lookups")}
    assert cc.at_link_rate(WIDE, steep, rates, 130.0) == (10.0, 0.05)              # a link faster than any that was measured: never less than half of the kernel's own price
    assert cc.at_link_rate(SLOW, {**over, SLOW: (190.0, 0.5626, "distinct")}, rates, 3.3) is None      # two units are no line
    with pytest.raises(ValueError, match="no link rate"):
        cc.parse_override_rates(f"{SLOW}=190,0.5626,lookups,0")


def test_the_launcher_measures_before_the_first_rank_starts():
    from flliper.srt.entrypoints import engine

    src = inspect.getsource(engine)
    at = src.index("foreign_rank_links.measure(_foreign_gated or _foreign_cards)")
    assert src.index("foreign_rank_gate.gate_all(_foreign_cards, server_args.tp_size)") < at < src.index("def _launch_foreign(") < src.index("mp.Pipe(duplex=False)")
    assert engine.foreign_rank_links is links


def test_every_rank_of_both_kinds_inherits_the_rate(monkeypatch):
    env = fr.child_env(fr.ForeignRankSpec(tp_rank=4, bdf=B), {links.ENV_LINKS: f"{B}=3.3", "PATH": "/x"})
    assert env[links.ENV_LINKS] == f"{B}=3.3"                                      # the ranks of the server's own interpreter take its environment as it is
