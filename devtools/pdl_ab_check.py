"""pdl_ab_check.py -- the two gates PDL (FLLIPER_FORMHP_PDL_DENSE=1) must pass before it may return to the line (formb191, 29.10.).

formb191 (wip/formhp-ab191-1029): PDL on -> the greedy outputs of a prompt differed between runs although every boot self-test PASSED (288 chain replays, 8 tiles);
GRAPHCLOCK dense_ms 6.8 / 11.4 ms against 6.6 / 11.0 with PDL off. The synthetic self-tests do not see the real verify graph's neighbourhood, so the gate is
the WHOLE ROUND. formhp-p3b-1107 (no determinism / bit-equality criterion): the gate judges COHERENCE, not equal outputs --
a PDL fault (a dependent kernel reading its predecessor's output early) shows as garbage, NaN-looking runs ("!!!!"), empty or degenerate repetition and wrong facts,
never as "two different but sensible texts":

  coherence     python3 devtools/pdl_ab_check.py run --port 30030 [--runs 12] [--parallel 1,6] [--max-new 64]
                sends a fixed prompt set at temperature 0, ``runs`` times per parallelism class (a class = that many identical requests at once, so the
                verify window carries bs rows) and judges EVERY output: not empty, not a run of one repeated symbol, enough distinct words, and for the
                factual prompts the expected answer in it (``EXPECT``). Prints, per incoherent (prompt, class) cell, how many outputs failed and why; exit
                code 1 on any. Different-but-coherent texts between runs are INFO only (``varied``), never a failure. Run it on the PDL-on boot; the
                PDL-off boot is the reference when a cell fails (only a failure that appears with PDL on and never with it off is PDL's).
  dense_ms      python3 devtools/pdl_ab_check.py dense --off LOG_PDL_OFF --on LOG_PDL_ON
                median FORMHP-GRAPHCLOCK dense_ms of the two boots, per window class (rows 8 = bs1, rows 48 = bs6, by the nearest FORMHP-DSTEP line); exit 1
                unless PDL is lower by at least --min-gain-ms (default 0.15 ms) in EVERY class.

Bisect when the coherence run fails with PDL on (same image, one env each, run ``run`` after each boot):
  FLLIPER_FORMHP_PDL_PRELOAD=0        the weight prefetch ahead of the wait
  FLLIPER_FORMHP_PDL_TRIGGER=end|off  the early dependents hint (a neighbour that starts early and does not wait)
  FLLIPER_FORMHP_PDL_KINDS=gemv | gdn_in | gdn_out | hc_up     one kernel family at a time
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import threading
import urllib.request

PROMPTS = [
    "The capital of France is",
    "2 + 2 =",
    "def fibonacci(n):",
    "The three primary colors are",
    "Die Hauptstadt von Deutschland ist",
    "Q: What is the largest planet in the solar system? A:",
    "Explain in two sentences why the sky is blue.",
]

#: the factual prompts' expected answer (lower-case substring); a prompt without an entry is judged on form only
EXPECT = {
    "The capital of France is": "paris",
    "2 + 2 =": "4",
    "Die Hauptstadt von Deutschland ist": "berlin",
    "Q: What is the largest planet in the solar system? A:": "jupiter",
}
MIN_DISTINCT_WORD_FRAC = 0.3
MIN_WORDS_FOR_DISTINCT_TEST = 8


def incoherent(prompt: str, text: str) -> str:
    """'' = coherent; else the reason a greedy output is garbage (the PDL fault classes: empty, one repeated symbol / NaN-looking run, degenerate
    repetition, a wrong fact)."""
    t = (text or "").strip()
    if not t:
        return "empty"
    if len(t) >= 8 and len(set(t.replace(" ", ""))) <= 2:
        return "one repeated symbol"
    words = t.split()
    if len(words) >= MIN_WORDS_FOR_DISTINCT_TEST and len(set(words)) / len(words) < MIN_DISTINCT_WORD_FRAC:
        return "degenerate repetition"
    want = EXPECT.get(prompt)
    if want is not None and want not in t.lower():
        return f"expected answer {want!r} missing"
    return ""


def generate(port: int, prompt: str, max_new: int, timeout: int = 180) -> str:
    body = json.dumps({"text": prompt, "sampling_params": {"temperature": 0, "max_new_tokens": max_new}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read())
    d = d if isinstance(d, dict) else d[0]
    return d["text"]


def first_diff(a: str, b: str) -> int:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return min(len(a), len(b))


def run_coherence(port: int, runs: int, parallel: list[int], max_new: int, gen=generate) -> dict:
    """{(prompt, par): [output of every request of every run]} and the verdict: ``bad`` = the cells with an incoherent output (count + reasons),
    ``varied`` = the cells whose coherent outputs differ between runs (information only)."""
    outs: dict = {}
    for par in parallel:
        for _ in range(runs):
            for p in PROMPTS:
                res = [None] * par

                def one(i, p=p):
                    res[i] = gen(port, p, max_new)

                th = [threading.Thread(target=one, args=(i,)) for i in range(par)]
                for t in th:
                    t.start()
                for t in th:
                    t.join()
                outs.setdefault((p, par), []).extend(res)
    bad, varied = {}, {}
    for (p, par), lst in outs.items():
        reasons = [r for r in (incoherent(p, o) for o in lst) if r]
        if reasons:
            bad[(p, par)] = {"n_bad": len(reasons), "n": len(lst), "reasons": sorted(set(reasons))}
        good = sorted({o for o in lst if not incoherent(p, o)})
        if len(good) > 1:
            varied[(p, par)] = {"distinct": len(good), "n": len(lst)}
    return {"outs": outs, "bad": bad, "varied": varied}


def dense_by_class(path: str) -> dict:
    """Median GRAPHCLOCK dense_ms per window class (rows of the nearest FORMHP-DSTEP line) of one boot log."""
    def sec(s):
        return int(s[:2]) * 3600 + int(s[3:5]) * 60 + int(s[6:8])

    dstep, gclock = [], []
    for line in open(path, errors="ignore"):
        m = re.search(r"\[\d{4}-\d\d-\d\d (\d\d:\d\d:\d\d) TP0\]", line)
        if not m:
            continue
        if "FORMHP-DSTEP rank" in line:
            r = re.search(r"\brows=(\d+)", line)
            if r:
                dstep.append((sec(m.group(1)), int(r.group(1))))
        elif "FORMHP-GRAPHCLOCK" in line:
            d = re.search(r"\bdense_ms=([\d.]+)", line)
            if d:
                gclock.append((sec(m.group(1)), float(d.group(1))))
    by: dict = {}
    for t, v in gclock:
        if not dstep:
            continue
        rows = min(dstep, key=lambda x: abs(x[0] - t))[1]
        by.setdefault(rows, []).append(v)
    return {rows: (statistics.median(v), len(v)) for rows, v in by.items()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--port", type=int, default=30030)
    r.add_argument("--runs", type=int, default=12)
    r.add_argument("--parallel", default="1,6")
    r.add_argument("--max-new", type=int, default=64)
    d = sub.add_parser("dense")
    d.add_argument("--off", required=True)
    d.add_argument("--on", required=True)
    d.add_argument("--min-gain-ms", type=float, default=0.15)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        res = run_coherence(a.port, a.runs, [int(x) for x in a.parallel.split(",")], a.max_new)
        for (p, par), info in sorted(res["bad"].items()):
            print(f"INCOHERENT prompt={p[:40]!r} parallel={par}: {info['n_bad']} of {info['n']} outputs ({'; '.join(info['reasons'])})")
        n = len(res["outs"])
        print(f"{'FAIL' if res['bad'] else 'OK'}: {n} (prompt, parallel) cells x {a.runs} runs, {len(res['bad'])} cells with an incoherent output "
              f"(INFO: {len(res['varied'])} cells with different but coherent texts)")
        return 1 if res["bad"] else 0
    off, on = dense_by_class(a.off), dense_by_class(a.on)
    ok = True
    for rows in sorted(set(off) & set(on)):
        (mo, no), (mn, nn) = off[rows], on[rows]
        gain = mo - mn
        good = gain >= a.min_gain_ms
        ok &= good
        print(f"rows={rows}: dense_ms PDL off {mo:.2f} (n={no}) / on {mn:.2f} (n={nn}) -> gain {gain:+.2f} ms {'OK' if good else 'NO GAIN'}")
    if not (set(off) & set(on)):
        print("no common window class in the two logs")
        ok = False
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
