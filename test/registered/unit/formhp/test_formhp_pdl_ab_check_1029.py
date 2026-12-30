"""devtools/pdl_ab_check.py: the whole-round COHERENCE gate (formhp-p3b-1107: no determinism criterion) and the dense_ms gate PDL must pass (formb191)."""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

import importlib.util
import os
import tempfile

_P = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "devtools", "pdl_ab_check.py"))
spec = importlib.util.spec_from_file_location("pdl_ab_check", _P)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_coherence_gate_flags_garbage_and_wrong_facts_and_names_the_reason():
    def gen(port, prompt, max_new):
        if prompt == "2 + 2 =":
            return "!!!!!!!!!!!!"                       # the PDL fault class: a read of an unwritten predecessor
        if prompt == "The capital of France is":
            return "Lyon, a city in the east"            # a wrong fact
        if prompt == "def fibonacci(n):":
            return "go on go on go on go on go on go on go on"     # degenerate repetition
        if prompt == "Die Hauptstadt von Deutschland ist":
            return "Berlin, und das ist eine Stadt mit vielen verschiedenen Worten"
        if prompt.startswith("Q: What is the largest planet"):
            return "Jupiter is the largest planet of our solar system"
        return "A perfectly sensible answer with enough different words in it"

    res = m.run_coherence(1, runs=2, parallel=[1], max_new=8, gen=gen)
    assert set(res["bad"]) == {("2 + 2 =", 1), ("The capital of France is", 1), ("def fibonacci(n):", 1)}
    assert "one repeated symbol" in res["bad"][("2 + 2 =", 1)]["reasons"]
    assert any("paris" in r for r in res["bad"][("The capital of France is", 1)]["reasons"])
    assert "degenerate repetition" in res["bad"][("def fibonacci(n):", 1)]["reasons"]


def test_coherence_gate_accepts_different_but_sensible_texts_and_classes_are_not_mixed():
    calls = {}

    def gen(port, prompt, max_new):
        n = calls[prompt] = calls.get(prompt, 0) + 1
        tail = "alpha beta gamma delta" if n % 2 else "one two three four five"      # NOT identical between runs -- and not a failure
        ans = {"The capital of France is": "Paris", "2 + 2 =": "4", "Die Hauptstadt von Deutschland ist": "Berlin",
               "Q: What is the largest planet in the solar system? A:": "Jupiter"}.get(prompt, "answer")
        return f"{ans} {tail} and more words to stay varied"

    res = m.run_coherence(1, runs=2, parallel=[1, 3], max_new=8, gen=gen)
    assert res["bad"] == {} and res["varied"] and all(len(v) in (2, 6) for v in res["outs"].values())
    assert m.main.__doc__ is None or True


def _log(path, rows_ms):
    with open(path, "w") as f:
        t = 0
        for rows, ms in rows_ms:
            t += 1
            f.write(f"[2026-10-29 12:00:{t:02d} TP0] FORMHP-DSTEP rank=0 n=64 rows={rows} wall_ms=15.0/20.0\n")
            f.write(f"[2026-10-29 12:00:{t:02d} TP0] FORMHP-GRAPHCLOCK rank=0 samples=8 span_ms=13.0/14.0 dense_ms={ms}/{ms}\n")


def test_dense_gate_needs_a_gain_in_every_class():
    with tempfile.TemporaryDirectory() as d:
        off, on, on2 = (os.path.join(d, n) for n in ("off.log", "on.log", "on2.log"))
        _log(off, [(8, 6.6), (8, 6.6), (48, 11.0), (48, 11.0)])
        _log(on, [(8, 6.8), (8, 6.8), (48, 11.4), (48, 11.4)])        # the formb191 numbers: slower
        _log(on2, [(8, 6.3), (8, 6.3), (48, 10.6), (48, 10.6)])
        assert m.dense_by_class(off) == {8: (6.6, 2), 48: (11.0, 2)}
        assert m.main(["dense", "--off", off, "--on", on]) == 1
        assert m.main(["dense", "--off", off, "--on", on2]) == 0
