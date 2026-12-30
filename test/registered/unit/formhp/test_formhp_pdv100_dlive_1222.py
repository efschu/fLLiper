"""F2 / F1 price D's prefill from the RUNNING boot's own passes, not from a fixed file.

Measured why (3966f2b9c4): the curve file of 21.12. (karte/pdv100/dcurve_tp3.json) said t_d = 9.03 s for a cold 59k where D
did 4.2 s; F2 compared P's 26.51 s against 1.89 + 9.03 + 2 x 9.03 = 28.98 s and diverted -- the request took 17.8 s instead of ~4.7.
Pinned here (CPU, the adopt fixtures of test_formhp_pdv100_adopt_1221): the pass instrument (formhp_pfpause.emit) hands every pass with
the depth it started at; the live price of a cold 59k from eight such passes is ~4.2 s and names its source; F2 then keeps the 59k on D
while two seats decode, where the file alone sent it to P (the decision, as the mutant: FLLIPER_PDV100_D_LIVE=0); a request
past the live depth takes the file, named; small passes stay out of the price.
"""

from __future__ import annotations

import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_formhp_pdv100_adopt_1221 import _fx, _sched, group  # noqa: E402,F401  (the fixture)

from flliper.srt import formhp_pdv100_adopt as AD  # noqa: E402
from flliper.srt import formhp_pfpause as PF  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from flliper.srt.utils.common import Range  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

FILE_RATE = 58870 / 9.03                                    # the curve file's 59k: 9.03 s


def _cold_59k(t0=1000.0, ms=520.0, width=7359, n=58872):
    """The eight passes of a cold 59k in the operation form (no bridges): rows, extend ms, the depth each started at."""
    d, t = 0, t0
    while d < n:
        r = min(width, n - d)
        AD.note_d_pass(r, ms * r / width, d, now=t)
        d, t = d + r, t + ms / 1000.0


def _fresh(monkeypatch, said=None):
    monkeypatch.setattr(AD, "_DLIVE", {"passes": None, "key": None, "built": None})
    monkeypatch.setattr(AD, "D_LIVE_ON", True)
    monkeypatch.setattr(AD, "D_PRICE", lambda n, d: n / FILE_RATE)          # the file's price (the start value)
    monkeypatch.setattr(AD, "F2_GATE", True)
    monkeypatch.setattr(AD, "_PPRICE", {"mtime": None, "grid": None})
    monkeypatch.setattr(AD, "_F2_SAID", {})
    if said is not None:
        monkeypatch.setattr(AD, "_say", lambda t: said.append(t))


class _Running:
    def __init__(self, n):
        self.reqs = [object()] * n

    def is_empty(self):
        return not self.reqs


def _s(fx, n_dec):
    s = _sched(fx)
    s.running_batch = _Running(n_dec)
    s.chunked_req = None
    s.waiting_queue = []
    return s


def _price_p(root, seconds):
    with open(os.path.join(root, AD.P_PRICE_NAME), "w") as f:
        json.dump({"grid": [[1024, seconds], [65536, seconds]]}, f)


def test_the_live_price_of_a_cold_59k_comes_from_its_own_passes(monkeypatch):
    _fresh(monkeypatch)
    assert AD.d_live_price() is None                                        # nothing measured yet
    _cold_59k(t0=1000.0)
    _cold_59k(t0=2000.0)                                                     # two prompts: every depth bin holds >= 2 passes
    fn, src, deepest = AD.d_live_price(now=2010.0)
    assert abs(fn(58872, 0) - 4.16) < 0.05, fn(58872, 0)                     # 8 passes x ~520 ms
    assert src.startswith("D live: 16 passes of this boot in 3 depth bin(s) [0:70.7us/row, 4096:70.7us/row, 16384:70.7us/row]"), src
    assert "width 7359" in src and "newest 6 s ago" in src, src
    assert deepest == 16384
    f2, s2 = AD._d_price_now(58872, 0)
    assert s2.startswith("D live") and abs(f2(58872, 0) - 4.16) < 0.05


def test_f2_keeps_the_cold_59k_on_d_while_two_seats_decode(group, monkeypatch):
    said = []
    _fresh(monkeypatch, said)
    _price_p(group, 25.91)                                                   # P's 26.51 s (+ 0.6 fixed)
    _cold_59k(t0=time.time() - 30.0)
    _cold_59k(t0=time.time() - 10.0)
    m, fx = _fx(True)
    req = SimpleNamespace(rid="cold59", origin_input_ids=list(range(58870)))
    assert AD._f2_to_p(_s(fx, 2), req, group, 58870, 0) is False             # 4.16 + 2 x 4.16 = 12.5 s < 26.5 s -> D
    ln = said[-1]
    assert ln.startswith(f"{AD.F2_MARK} rid=cold59 u=58870 depth=0: t_p=26.51 s") and ln.endswith("-> D"), ln
    assert "(D live: 16 passes of this boot" in ln, ln


def test_mutant_the_file_alone_diverts_it_as_at_05_15(group, monkeypatch):
    said = []
    _fresh(monkeypatch, said)
    monkeypatch.setattr(AD, "D_LIVE_ON", False)                              # FLLIPER_PDV100_D_LIVE=0: the file as before
    _price_p(group, 25.91)
    _cold_59k(t0=time.time() - 30.0)
    _cold_59k(t0=time.time() - 10.0)
    m, fx = _fx(True)
    req = SimpleNamespace(rid="cold59", origin_input_ids=list(range(58870)))
    assert AD._f2_to_p(_s(fx, 2), req, group, 58870, 0) is True              # 9.03 + 2 x 9.03 = 27.09 s > 26.51 s -> P
    assert "t_d=9.03" in said[-1] and said[-1].endswith("-> P"), said[-1]


def test_a_request_past_the_live_depth_takes_the_file_by_name(monkeypatch):
    _fresh(monkeypatch)
    _cold_59k(t0=1000.0)
    _cold_59k(t0=2000.0)
    fn, src = AD._d_price_now(5000, 100000)                                  # 105k: past the next edge (65536) of the deepest live bin
    assert src == "D's curve file (start value; the live price covers depth < 65536 only)", src
    assert abs(fn(5000, 100000) - 5000 / FILE_RATE) < 1e-9


def test_small_passes_stay_out_of_the_price(monkeypatch):
    _fresh(monkeypatch)
    for i in range(10):
        AD.note_d_pass(512, 40.0, 0, now=1000.0 + i)                         # health checks, decode-sized extends
    assert AD.d_live_price() is None


def test_the_pass_instrument_hands_every_pass_with_its_depth(monkeypatch):
    got = []
    monkeypatch.setattr(AD, "note_d_pass", lambda rows, ms, depth: got.append((rows, ms, depth)))
    monkeypatch.setenv("FLLIPER_FORMHP_PFPAUSE", "1")
    PF._P.update({"t": None, "kind": None, "t_ref": None, "rows": None, "sched": None, "n": 0, "res_in": 0.0, "depth": 0})
    for k in PF._KINDS:
        PF._P[k] = 0
        PF._P[f"{k}_ms"] = 0.0
    for k in PF._RESK:
        PF._P[f"{k}_ms"] = 0.0

    class FM:
        def is_extend(self):
            return True

        def is_decode(self):
            return False

    def it(rows, depth, ms):
        reqs = [SimpleNamespace(extend_range=Range(depth, depth + rows), prefix_indices=list(range(depth))),
                SimpleNamespace(extend_range=Range(0, 1), prefix_indices=[])]                 # a health check beside it
        b = SimpleNamespace(forward_mode=FM(), extend_num_tokens=rows + 1, reqs=reqs)
        PF.begin()
        PF.observe(b, ms)
        return PF.emit(None, b, ms)

    assert it(7359, 0, 5.0) is None                                          # the first pass opens the window
    assert it(7359, 7359, 5.0) is not None                                   # the second closes it and hands the first on
    assert it(7359, 14718, 5.0) is not None
    assert [(r, d) for r, _ms, d in got] == [(7360, 0), (7360, 7359)], got
