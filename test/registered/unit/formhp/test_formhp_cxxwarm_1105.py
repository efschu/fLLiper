"""cxx-dauerschleife-1105 §12.3 (FORMHP-CXXWARM): every C++ round-engine key recorded and self-tested at BOOT, before READY.

Pinned here (CPU):
  * the phase plan: the workspace-growing prefill first, then every batch size 1..max_running in every variant the load can bring
    (greedy, the model's default sampling, explicit sampling, narrow adaptive-K, narrow + default sampling), prompts >= draft window
    (the chain's launch gate), enough new tokens for warm-up + recording + every self-test + RUN rounds, distinct prompts;
  * the verdict: a complete status passes; a key that is not armed / passed, a batch size without an armed key, an unarmed chain, no
    RUN round -- each a named BOOT FAIL; strict (default) = no READY;
  * the scheduler's status producer over the real CxxTail / DfFull entry objects;
  * the wiring: the server warmup runs the warm phases between its own warmup request and ``ServerStatus.Up``; the scheduler's
    internal state carries ``formhp_cxxloop``; the adaptive-K runtime forces the narrow window for the warm phase's narrow requests.
The live proof (0 ``DEFECT python_round`` after READY) is the acceptance boot: the real recordings need the card and the model.
"""

from __future__ import annotations

import inspect
import logging
import types

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_cxxwarm as cw  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=10, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

ARGS = types.SimpleNamespace(max_running_requests=6, speculative_draft_window_size=2048, speculative_num_draft_tokens=8,
                             chunked_prefill_size=16384)


def _complete(max_bs=6):
    tail = {}
    prep = {}
    for bs in range(1, max_bs + 1):
        tail[f"bs{bs}/track=False/interval=0"] = "armed"
        tail[f"bs{bs}/track=False/interval=0/narrow"] = "armed"
        tail[f"bs{bs}/track=False/interval=0/sampling=False,True,False,1,None"] = "armed"
        prep[f"bs{bs}/block8/g{bs}"] = "pass"
    return {"tail": tail, "prep": prep, "chain": "armed", "tail_bs_armed": list(range(1, max_bs + 1)),
            "prep_bs_pass": list(range(1, max_bs + 1)), "run_rounds": 120}


def test_plan_covers_every_batch_size_and_variant_and_grows_the_workspaces_first(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_AK_MASKED_FORM", "0")  # the per-round narrow form: narrow phases of their own
    monkeypatch.setenv("FLLIPER_FORMHP_SELACC_FAMILY", "0")  # the per-flags sampling keys: default + sampling phases
    ph = cw.plan(6, 2048, 8, 16384)
    assert ph[0].name == "prewarm"  # §29: the short prefill that runs the long-prefill kernels once, then the wide grow phase
    ph = ph[1:]
    assert ph[0].name == "grow" and ph[0].prompt_len == 16384 and ph[0].max_new == 1
    names = {p.name for p in ph}
    for k in range(1, 7):
        for v in ("greedy", "default", "sampling", "narrow", "narrowdefault"):
            assert f"{v}-bs{k}" in names, (v, k)
    for p in ph[1:]:
        if p.name.startswith("growbs"):  # §14d: the batch-dependent buffers at the seat count first (few tokens, no key needs them)
            assert p.bs == 6 and p.prompt_len >= 2048 + 1
            continue
        assert p.prompt_len >= 2048 + 1 and p.max_new >= cw.ROUNDS_PER_KEY * 8 // (4 if p.name.startswith("penalty") else 2)      # (nemochonk-1224: half the rounds)
    assert {p.bs for p in ph[1:]} == set(range(1, 7))
    assert [p.narrow for p in ph if p.name.startswith("narrow")] == [True] * 12
    assert [p.temperature for p in ph if p.name.startswith("default")] == [None] * 6
    ids = [cw.prompt_ids(i, 64) for i in range(6)]
    assert len({tuple(x) for x in ids}) == 6 and all(100 <= t < 32000 for x in ids for t in x)


def test_payload_names_the_requests_and_the_narrow_ones(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_AK_MASKED_FORM", "0")
    p = [x for x in cw.plan(6, 2048, 8, 16384) if x.name == "narrowdefault-bs3"][0]
    js = cw.payload(p, 32000)
    assert len(js["input_ids"]) == 3 and len(js["input_ids"][0]) == 2048 + 64
    assert all(cw.is_warm_rid(r) and cw.is_narrow_rid(r) for r in js["rid"])
    assert "temperature" not in js["sampling_params"] and js["sampling_params"]["ignore_eos"] is True
    g = cw.payload([x for x in cw.plan(6, 2048, 8, 16384) if x.name == "greedy-bs1"][0], 32000)
    assert isinstance(g["rid"], str) and not cw.is_narrow_rid(g["rid"]) and g["sampling_params"]["temperature"] == 0.0
    assert not cw.is_warm_rid("chatcmpl-123")


@pytest.mark.parametrize("mut,want", [
    (lambda st: st["tail"].__setitem__("bs3/track=False/interval=0/narrow", "warm"), "tail:bs3/track=False/interval=0/narrow"),
    (lambda st: st["prep"].__setitem__("bs2/block8/g2", "dead"), "prep:bs2/block8/g2"),
    (lambda st: st.__setitem__("tail_bs_armed", [1, 2, 3, 4, 5]), "tail:bs6"),
    (lambda st: st.__setitem__("prep_bs_pass", [2, 3, 4, 5, 6]), "prep:bs1"),
    (lambda st: st.__setitem__("chain", "selftest"), "chain"),
    (lambda st: st.__setitem__("run_rounds", 0), "run"),
])
def test_verdict_names_every_miss(mut, want):
    st = _complete()
    assert cw.verdict(st, 6) == []
    mut(st)
    miss = cw.verdict(st, 6)
    assert [k for k, _ in miss] == [want], miss
    assert cw.verdict(None, 6)[0][1].startswith("no formhp_cxxloop status")


def test_run_posts_every_phase_and_refuses_ready_on_a_miss(monkeypatch, caplog):
    caplog.set_level(logging.INFO)
    sent = []
    assert cw.run(ARGS, sent.append, lambda: _complete(), vocab=32000) is True
    assert len(sent) == len(cw.plan(6, 2048, 8, 16384)) and any("BOOT OK" in m for m in caplog.messages)
    bad = _complete()
    bad["tail"]["bs4/track=False/interval=0"] = "warm"
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "1")
    assert cw.run(ARGS, lambda js: None, lambda: bad) is False
    assert any("BOOT FAIL key=tail:bs4/track=False/interval=0 by=warm" in m for m in caplog.messages)
    monkeypatch.setenv("FLLIPER_FORMHP_CXXWARM_STRICT", "0")
    assert cw.run(ARGS, lambda js: None, lambda: bad) is True


def test_status_reads_the_real_entries():
    from flliper.srt.speculative import formhp_cxx_tail as ct
    from flliper.srt.speculative import formhp_df_full as dff

    t = ct.CxxTail(types.SimpleNamespace(block_size=8))
    t.entries[(1, False, 0, False, None)] = ct.Entry((1, False, 0, False, None), state="armed")
    t.entries[(2, False, 0, True, None)] = ct.Entry((2, False, 0, True, None), state="warm")
    d = dff.DfFull(types.SimpleNamespace(), lambda: None)
    d.entries[(1, 8, "g1")] = dff.Entry((1, 8, "g1"), state="pass")
    w = types.SimpleNamespace()
    w.__dict__.update(_cxx_tail_stage=t, _cxx_df_full=d, _draft_chain=types.SimpleNamespace(mode="armed"),
                      _cxx_df_run=types.SimpleNamespace(rounds=33, counts={"runs_ple": 2}))
    st = cw.status(w)
    assert st["tail"] == {"bs1/track=False/interval=0": "armed", "bs2/track=False/interval=0/narrow": "warm"}
    assert st["prep"] == {"bs1/block8/g1": "pass"} and st["chain"] == "armed" and st["run_rounds"] == 33
    assert st["tail_bs_armed"] == [1] and st["prep_bs_pass"] == [1]
    miss = dict(cw.verdict(st, 2))
    # §14d: the verdict names state + last reason + rounds per key
    assert miss["tail:bs2/track=False/interval=0/narrow"].startswith("warm (last=- seen=0 tests=0") and "tail:bs2" in miss and "prep:bs2" in miss


def test_wiring_server_warmup_scheduler_status_and_the_narrow_phase():
    from flliper.srt.entrypoints import http_server as hs
    from flliper.srt.managers.scheduler import Scheduler
    from flliper.srt.speculative import formhp_adaptive_k_rt as akrt

    src = inspect.getsource(hs._execute_server_warmup)
    i_warm = src.index('assert res.status_code == 200, f"{res.text}"')
    i_cx = src.index("_formhp_cxxwarm(server_args, url, headers, ssl_verify, warmup_timeout)")
    i_up = src.index("_global_state.tokenizer_manager.server_status = ServerStatus.Up", i_cx)
    assert i_warm < i_cx < i_up
    assert "kill_process_tree(os.getpid())" in src[i_cx:i_up]
    assert 'ret["formhp_cxxloop"] = _cw.status(_w)' in inspect.getsource(Scheduler.get_internal_state)
    bsrc = inspect.getsource(akrt.AdaptiveKRuntime.before_verify)
    assert "_warm_narrow(reqs)" in bsrc and bsrc.index("_warm_narrow(reqs)") < bsrc.index("self.ctrl.choose(keys)")
    reqs = [types.SimpleNamespace(rid=f"{cw.RID_PREFIX}narrow-bs2{cw.NARROW_TAG}{i}-1") for i in range(2)]
    assert akrt._warm_narrow(reqs) and not akrt._warm_narrow(reqs + [types.SimpleNamespace(rid="user-1")]) and not akrt._warm_narrow([])
