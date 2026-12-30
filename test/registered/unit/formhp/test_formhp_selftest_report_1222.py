# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100).

  1. Every place of the tree that logs a failed self-test is read as one, with a name -- the test walks the log calls themselves, so a new place with other words turns it red.
  2. No passing self-test and no other line of a Mistral boot is taken for a finding (lines of c12's boot log, 22.12.).
  3. The line: at zero, with findings, after the rank serves (a new finding writes it again, INFO lines are not looked at any more), a key that passes later, no tally at all.
  4. Where it stands: before a rank serves, and beside the boot's verdict for both drafters."""
import ast
import inspect
import itertools
import logging
import os
import re

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402

import flliper.srt.formhp_selftest_report as R  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

SRT = os.path.dirname(R.__file__)
LEVEL = {"debug": 10, "info": 20, "warning": 30, "error": 40, "critical": 50, "exception": 40}


def _text(n):
    if isinstance(n, ast.Constant) and isinstance(n.value, str):
        return [n.value]
    if isinstance(n, ast.JoinedStr):
        return ["".join(v.value if isinstance(v, ast.Constant) else ("X-WAY" if i == 0 else "1") for i, v in enumerate(n.values))]
    if isinstance(n, ast.BinOp) and isinstance(n.op, ast.Add):
        return [a + b for a in _text(n.left) for b in _text(n.right)]
    if isinstance(n, ast.IfExp):
        return _text(n.body) + _text(n.orelse)
    return []


def _messages(call):
    """What a log call can say: every branch of its constants, its first unknown value the way's name, every other one a number."""
    for fmt in _text(call.args[0]):
        opts = [_text(a) or (["X-WAY"] if i == 0 else ["1"]) for i, a in enumerate(call.args[1:])]
        for vals in itertools.islice(itertools.product(*opts), 32):
            it = iter(vals)
            yield re.sub(r"%(?:%|[-+ 0#]*[\d*]*(?:\.[\d*]+)?[sdrfxiEegG])", lambda m: "%" if m[0] == "%%" else next(it, "1"), fmt)


def _calls():
    for d, _, fs in os.walk(SRT, followlinks=True):
        for f in sorted(fs):
            p = os.path.join(d, f)
            if not f.endswith(".py") or p == R.__file__:
                continue
            src = open(p, encoding="utf-8").read()
            if not re.search(r"(?i)self-?test", src):
                continue
            for n in ast.walk(ast.parse(src)):
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr in LEVEL and n.args:
                    for m in _messages(n):
                        if re.search(r"(?i)self-?test", m):
                            yield os.path.relpath(p, SRT), n.lineno, LEVEL[n.func.attr], m


@pytest.mark.filterwarnings("ignore::SyntaxWarning")
def test_every_failed_self_test_the_tree_logs_is_counted_by_name():
    failed, unnamed, missed = 0, [], []
    for path, ln, level, msg in _calls():
        if re.search(r"(?i:self-?test)[^.]{0,60}\b(FAIL(ED)?)\b", msg) or (level >= 40 and re.search(r"\bOFF\b", msg)):
            failed += 1
            if R.verdict(msg, level) is not False:
                missed.append((path, ln, msg[:120]))
            elif R.name_of(msg) == "?":
                unnamed.append((path, ln, msg[:120]))
    assert failed >= 45 and not missed, missed
    # a message that does not start with a name is filed under its module (emit's fallback); there are few
    assert len(unnamed) <= 6, unnamed


GOOD = """ML5-INDEX-PERSIST SELFTEST OK depths:programs-a-row 1024:16+topk 65536:170+topk (fp8 keys) -- bit for bit the tile launch up to each row's position
ML5-SPLIT-ATTEND SELFTEST OK depths [1024, 65536, 262144, 1048576] rows:splits 1:32 4:32 8:32 32:11 128:3 worst 0.1 of the tolerance
FORMHP-XCHG-RING self-test PASSED depth=4 sub_rows=2048 partial_slot_bytes=2
FORMHP-TIERSKIP self-test PASSED (21 cases bit-equal, blocks 256/96/1): a peer seat / the CPU door is waited only
FORMHP-GATHERGUARD SELFTEST ok: the kernel's row in the pinned buffer reads [7, 3, 517, 517, 1, 3] (expected seq 7)
FORMHP-SWAPCPP on: build=cuda device=0 lanes=4 selftest ok (the swap run copies are ONE plan per call on C++ lanes)
FORMHP-CXXLOOP SELFTEST PASS stage=tail key=mtp/w4/bs1 round=11 (2 of 2)
GDP-CUT-ONCE SELFTEST OK 160 rows, anchors after ((1,), (160,), (64,)): once against in parts""".splitlines()
NEITHER = """FORMHP-PFGRAPH selftest bucket=64 prefix=0 rows=56 rel_hidden=0.0000 eager_ms=45.2 graph_ms=45.5 -> OFF (no gain: replay 45.5 ms vs eager 45.2 ms (-1% < 10%))
FORMHP-POOLS unallocated 738 MiB = general 239 (whole 123, largest block 21) + kept pass pool 0; self-test pool 4
FORMHP-VRAMLEDGER SELFTEST scope ML5 index persist selftest booked 21.4 MiB, took 18.0 MiB
FORMHP-CXXWARM BOOT OK spec=mtp keys tail=16 armed_bs=1,2,3 -- no live learning round after READY (greedy + sampling keys; self-test: 3 check round(s) took the head's arithmetic)""".splitlines()


#: two that stood in real boots and nobody was told: c12 (22.12., all prefill graphs off with 462 MiB booked for them), a Qwen boot (19.12.)
SILENT = """FORMHP-PFGRAPH captured buckets=[64, 96, 128, 192, 256, 384, 512] on=[] pool_mib=320.0 booked_mib=462 elapsed_s=5.0 selftest=FAILED(64: no gain: replay 45.5 ms vs eager 45.2 ms
FORMHP-ZC selftest=FAILED(no CPU row is mapped for the device (cudaHostGetDevicePointer refused every row)) -> off: the CPU door computes every CPU-tier lookup""".splitlines()


def test_what_went_off_silently_until_now_is_a_finding():
    assert [(R.verdict(m), R.name_of(m)) for m in SILENT] == [(False, "FORMHP-PFGRAPH"), (False, "FORMHP-ZC")]


def test_a_healthy_boot_gives_no_finding():
    assert [R.verdict(m) for m in GOOD] == [True] * len(GOOD)
    assert [R.name_of(m) for m in GOOD[:3]] == ["ML5-INDEX-PERSIST", "ML5-SPLIT-ATTEND", "FORMHP-XCHG-RING"]
    assert not [m for m in NEITHER if R.verdict(m) is False]


@pytest.fixture
def lg(monkeypatch):
    name = "selftest_report_probe"
    root = logging.getLogger(name)
    root.handlers, root.propagate = [], False
    root.setLevel(logging.INFO)
    said = []
    monkeypatch.setattr(R, "_write", lambda snap: said.append(R.line(snap)))
    tally = R.install(name)
    assert R.install(name) is tally and len(root.handlers) == 1
    yield logging.getLogger(name + ".sub.mod"), name, said, tally
    root.handlers = []


def test_the_line_at_zero_and_with_findings(lg):
    log, name, said, tally = lg
    for m in GOOD + NEITHER:
        log.info(m)
    R.say(name)
    assert said == [f"BOOT-SELFTESTS off=0 names=- passed={len(GOOD)}"]
    # after that INFO is not looked at, and a new finding writes the line again, once
    log.info("FORMHP-HC-MIX self-test FAILED -> unfused mixers")
    assert len(said) == 1 and tally.level == logging.WARNING
    log.error("ML5-INDEX-ROWS SELFTEST FAILED length 64, 2 row(s), request 1: off by 1e-2: the decode keeps today's score launch")
    log.error("ML5-INDEX-ROWS SELFTEST FAILED length 64, 2 row(s), request 1: off by 1e-2: the decode keeps today's score launch")
    assert len(said) == 2 and said[1].startswith("BOOT-SELFTESTS off=1 names=ML5-INDEX-ROWS passed=8 | ML5-INDEX-ROWS: ML5-INDEX-ROWS SELFTEST FAILED length 64")


def test_the_words_of_the_ways_that_went_off_in_other_boots(lg):
    log, name, said, tally = lg
    log.info("FORMHP-HC-MIX self-test FAILED (rows differ) -> unfused mixers")                                       # said at INFO
    log.warning("FORMHP-PREFILL-CPUSPLIT uplink price OFF: self-test FAILED (x) -> the per-card rule")
    log.error("FORMHP-CHUNK-EVEN selftest cases=1 bad=1 -- the even rule is OFF for this boot (greedy widths)")
    log.error("FORMHP-MTP-DVOCAB RESCORE SELFTEST FAILED rescore OFF: random rows 1 -- the way before it stays")
    log.warning("V100-LAND-BLOCK-SELFTEST FAIL cuda:1: bytes -- the block LAND is OFF for this process")
    log.error("FORMHP-CXXLOOP SELFTEST FAIL stage=tail key=mtp/w4/bs6: engine != python")
    log.error("FORMHP-CXXLOOP SELFTEST FAIL stage=tail key=mtp/w4/bs7: engine != python")
    log.info("FORMHP-CXXLOOP SELFTEST PASS stage=tail key=mtp/w4/bs6: 2 of 2")                                       # that key passes on its second recording
    log.error("FORMHP-SEGGRAPH SELFTEST FAIL name=a key=x1: graph replay != eager")                                  # its only key passes later: no finding
    log.info("FORMHP-SEGGRAPH SELFTEST PASS name=a key=x1")
    R.say(name)
    assert said[0].split(" passed=")[0] == ("BOOT-SELFTESTS off=6 names=FORMHP-HC-MIX,FORMHP-PREFILL-CPUSPLIT,FORMHP-CHUNK-EVEN,FORMHP-MTP-DVOCAB_RESCORE,"
                                            "V100-LAND-BLOCK,FORMHP-CXXLOOP")
    log.error("FORMHP-CXXLOOP SELFTEST FAIL stage=tail key=mtp/w4/bs8: engine != python")                            # the name stands there already
    assert len(said) == 1


def test_no_tally_is_named_and_is_no_zero():
    assert R.line(None).startswith("BOOT-SELFTESTS off=? ") and R.line({"passed": 3}).startswith("BOOT-SELFTESTS off=? ")
    assert R.snapshot("nobody_installed_one_here") is None


def test_the_level_of_the_line(caplog):
    with caplog.at_level(logging.INFO, logger=R.__name__):
        R._write({"off": {}, "passed": 31})
        R._write({"off": {"A-B": "why"}, "passed": 30})
        R._write(None)
    assert [r.levelno for r in caplog.records] == [logging.INFO, logging.ERROR, logging.ERROR]


def test_where_the_line_stands(monkeypatch):
    from flliper.srt import formhp_cxxwarm as W

    said = []
    monkeypatch.setattr(R, "_write", lambda snap: said.append(R.line(snap)))
    st = {"selftests": {"off": {}, "passed": 31}, "tail": {}, "prep": {}, "chain": "none"}
    W.verdict_and_log(lambda: st, 1, 0.0)
    assert said == ["BOOT-SELFTESTS off=0 names=- passed=31"]
    mtp = inspect.getsource(W.run_mtp)
    assert mtp.index("verdict_mtp(st") < mtp.index("_say_selftests(st)") < mtp.index("BOOT OK spec=mtp")
    assert 'out["selftests"] = _sr.snapshot()' in inspect.getsource(W.status)
    src = open(os.path.join(SRT, "managers", "scheduler.py"), encoding="utf-8").read()
    run = src[src.index("def run_scheduler_process("):]
    order = [run.index(x) for x in ("_selftest_report.install()", "dp_rank = configure_scheduler_process(", "pipe_writer.send(scheduler.get_init_info())", "_selftest_report.say()",
                                    "_formhp_detach.serve()", "scheduler.run_event_loop()")]
    assert order == sorted(order)
