# SPDX-License-Identifier: Apache-2.0
"""l3 (21.12., Befund C): FORMHP-REPREFILL's session memo hashes EVERY token of a block.

Device 21.12. (operation 160a929921, D.log boot_nemochonk_formb5_v100_160a929921_betrieb_1221_150706): twenty prompts of 59 533 / 65 660 tokens
read ``session_prefix_known=59392 / 65536 matched=0 ... lost=59392 / 65536 cause=state_absent`` -- 1.25 M of the boot's 1.40 M "lost" tokens. The tree says
they were NEW prompts: each one's path leaves the previous one's at depth 19 (node 217 [19, 7232), node 219 [7232, 14642); the old path's boundaries 7296 /
14746 were never split), so nothing could be reused. The memo hashed every 64th token only (``SAMPLE``) into a CUMULATIVE chain: a token that differs at an
unsampled position (here 19) enters no value of the chain, so all 58 blocks passed for known -- not "at most one block of over-count" as the docstring said.

Pinned: the exact chain tells a one-token difference at ANY position (sampled or not) from an identical prompt; the end-to-end line of the device shape reads
lost=0 cause=- (the old sampled memo -- FLLIPER_FORMHP_REPREFILL_EXACT=0 -- reproduces the device line: lost=59392 cause=state_absent); the KV-DOWN tags keep
the sampled chain (formhp_kv_down hands samples); the census stays under 2 ms at 1M tokens on the scheduler's array('q')."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import time
import types
from array import array

import pytest

from flliper.srt import formhp_reprefill as rp

N = 59533          # the device prompt length
DIFF = 19          # the first differing token (the depth where the new path left the old one)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for d in (rp._MEMO, rp._SET, rp._KVD, rp._STAGE):
        d.clear()
    rp._AGG.update(t0=None, reqs=0, computed=0, lost=0, lost_reqs=0, ms=0.0, by={})
    monkeypatch.delenv("FLLIPER_FORMHP_REPREFILL", raising=False)
    monkeypatch.delenv(rp.EXACT_ENV, raising=False)
    yield


def _prompt(seed, n):
    return [(seed * 7919 + i * 31) % 150000 for i in range(n)]


def _variant(base, pos, delta=1):
    out = list(base)
    out[pos] = (out[pos] + delta) % 150000
    return out


def _req(rid, ids, cached=0, **kw):
    r = types.SimpleNamespace(rid=rid, origin_input_ids=array("q", ids), cached_tokens=cached, cached_tokens_device=0, cached_tokens_host=0,
                              cached_tokens_storage=0, retracted_stain=False)
    for k, v in kw.items():
        setattr(r, k, v)
    return r


def test_the_exact_chain_tells_an_unsampled_difference_from_an_identical_prompt():
    base = _prompt(1, N)
    other = _variant(base, DIFF)                                     # 19 % 64 != 0: never sampled
    full = (N // rp.BLOCK) * rp.BLOCK
    rp.remember(rp.block_chain_exact(array("q", base)))
    assert rp.session_known(rp.block_chain_exact(array("q", base))) == full      # the same prompt: every block known
    assert rp.session_known(rp.block_chain_exact(array("q", other))) == 0        # one token in block 0 differs: nothing known
    shares4 = list(base[: 4 * rp.BLOCK]) + _variant(base[4 * rp.BLOCK:], 100)    # differs at 4*1024 + 100 (unsampled): exactly 4 blocks known
    assert rp.session_known(rp.block_chain_exact(array("q", shares4))) == 4 * rp.BLOCK
    sampled = _variant(base, 64)                                                 # a sampled position: block 0 differs as well
    assert rp.session_known(rp.block_chain_exact(array("q", sampled))) == 0


def test_mutant_the_sampled_chain_counts_the_unsampled_difference_as_known():
    """The defect, pinned: the old memo (every 64th token, cumulative) cannot see token 19 and calls all 58 blocks known."""
    base = _prompt(1, N)
    rp.remember(rp.block_chain(base))
    assert rp.session_known(rp.block_chain(_variant(base, DIFF))) == (N // rp.BLOCK) * rp.BLOCK


def test_a_list_and_an_array_give_the_same_exact_chain():
    ids = _prompt(3, 5 * rp.BLOCK + 7)
    assert rp.block_chain_exact(ids) == rp.block_chain_exact(array("q", ids)) and len(rp.block_chain_exact(ids)) == 5
    assert rp.block_chain_exact(ids[: rp.BLOCK - 1]) == []


def test_the_device_shape_end_to_end_new_prompt_is_no_loss(monkeypatch):
    base = _prompt(2, N)
    rp.note_prefill_end(_req("first", base), log=lambda *a: None)
    lines = []
    r = rp.note_prefill_end(_req("next", _variant(base, DIFF), _rp_state=("absent", DIFF)), log=lambda f, *a: lines.append(f % a))
    assert (r["session_prefix_known"], r["lost"], r["cause"]) == (0, 0, "-"), r
    assert "lost=0 cause=-" in lines[0]
    # ... while the SAME prompt again is still a known prefix (a real re-prefill stays visible)
    r2 = rp.note_prefill_end(_req("again", base, _rp_state=("absent", 0)), log=lambda *a: None)
    assert r2["session_prefix_known"] == (N // rp.BLOCK) * rp.BLOCK and r2["lost"] == r2["session_prefix_known"] and r2["cause"] == "state_absent"


def test_the_switch_off_reproduces_the_device_line(monkeypatch):
    monkeypatch.setenv(rp.EXACT_ENV, "0")
    base = _prompt(2, N)
    rp.note_prefill_end(_req("first", base), log=lambda *a: None)
    r = rp.note_prefill_end(_req("next", _variant(base, DIFF), _rp_state=("absent", DIFF)), log=lambda *a: None)
    assert (r["session_prefix_known"], r["lost"], r["cause"]) == (59392, 59392, "state_absent"), r      # = FORMHP-REPREFILL rid 4bd5fd04


def test_the_kvdown_tags_keep_the_sampled_chain():
    base = _prompt(4, 9000)
    smp = base[: (len(base) // rp.BLOCK) * rp.BLOCK: rp.SAMPLE]
    assert rp.note_kvdown(None, "l2", 4096, samples=smp, total=len(base))
    r = rp.note_prefill_end(_req("t", base + _prompt(5, 500)), log=lambda *a: None)
    assert r["cause"] == "kvdown_l2" and r["lost"] > 0, r


def test_the_census_stays_under_2_ms_at_one_million_tokens():
    ids = array("q", _prompt(30, 1_000_000))
    rp.block_chain_exact(ids)
    rp.block_chain(ids)
    best = 1e9
    for k in range(5):
        rq = _req("big%d" % k, [], cached=0)
        rq.origin_input_ids = ids
        t = time.perf_counter()
        rp.note_prefill_end(rq, log=lambda *a: None)
        best = min(best, (time.perf_counter() - t) * 1e3)
    assert best < 2.0, best
