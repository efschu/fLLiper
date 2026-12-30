"""FORMHP-REPREFILL names the YaRN stage change : the ~260k conversations that re-prefill at the 262144 boundary (stage 1 -> 2) are a WANTED
re-prefill (another RoPE factor: every cached key is unusable). They were labelled kvdown_l2 / l2lost_declined:store_absent (bisect and 230bf: 246272
/ 241088 / 241088 / 239040 tokens) and counted as a loss. The label is now ``cause=yarn_stage``, named before every store / KV-DOWN cause, and
the REPREFILL-MIN ``lost`` / ``lost_reqs`` (the watcher's count) leave it out; ``by_cause`` still shows it. Two ways in: the request was retracted by the crossing
(``retract_rope_crossings`` marks ``_rp_yarn``), or it was born in a higher stage than the stage its session was last computed in (the session memo carries the stage)."""
import inspect
import types

import pytest

from flliper.srt import formhp_reprefill as rp


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    for d in (rp._MEMO, rp._SET, rp._KVD, rp._STAGE):
        d.clear()
    rp._AGG.update(t0=None, reqs=0, computed=0, lost=0, lost_reqs=0, ms=0.0, by={})
    monkeypatch.delenv("FLLIPER_FORMHP_REPREFILL", raising=False)
    yield


def _prompt(seed, n):
    return [(seed * 7919 + i * 31) % 150000 for i in range(n)]


def _req(rid, ids, cached=0, stage=1, mark=None):
    r = types.SimpleNamespace(rid=rid, origin_input_ids=list(ids), cached_tokens=cached, cached_tokens_device=0, cached_tokens_host=0,
                              cached_tokens_storage=0, retracted_stain=False, rope_stage=stage)
    if mark:
        r._rp_yarn = mark
    return r


def test_classify_names_the_yarn_stage_before_any_other_cause():
    assert rp.classify(1000, 0, 0, 5000, None, ("reread", "declined:store_absent/None"), None, True) == "yarn_stage"
    assert rp.classify(1000, 0, 0, 5000, (1, "branch_point_never_anchored", 0, False), None, None, True) == "yarn_stage"
    assert rp.classify(0, 0, 0, 0, None, None, None, True) == "-"          # nothing lost: nothing named
    assert rp.classify(1000, 0, 0, 5000, None, None, None, False) == "tree_miss_known_session"


def test_a_request_retracted_by_the_crossing_is_yarn_stage_and_no_loss_in_the_minute_line():
    base = _prompt(5, 9000)
    rp.remember(rp.session_chain(base), 1)     # l3 (Befund C): the memo is keyed by the session chain (exact by default)
    r = rp.note_prefill_end(_req("x", base + _prompt(6, 1500), cached=0, stage=2, mark=(1, 2)), log=lambda *a: None)
    assert r["cause"] == "yarn_stage" and r["lost"] > 0 and r["rope_stage"] == 2
    a = rp._AGG
    assert a["lost"] == 0 and a["lost_reqs"] == 0 and a["by"] == {"yarn_stage": r["lost"]}, a


def test_a_request_born_in_a_higher_stage_than_its_session_is_yarn_stage():
    base = _prompt(7, 9000)
    first = rp.note_prefill_end(_req("t1", base, cached=0, stage=1), log=lambda *a: None)
    assert first["cause"] == "-"
    nxt = rp.note_prefill_end(_req("t2", base + _prompt(8, 1500), cached=0, stage=2), log=lambda *a: None)
    assert nxt["cause"] == "yarn_stage", nxt


def test_the_same_stage_re_prefill_keeps_its_old_cause_and_counts_as_a_loss():
    base = _prompt(9, 9000)
    rp.note_prefill_end(_req("t1", base, cached=0, stage=2), log=lambda *a: None)
    nxt = rp.note_prefill_end(_req("t2", base + _prompt(10, 1500), cached=0, stage=2), log=lambda *a: None)
    assert nxt["cause"] == "tree_miss_known_session" and nxt["lost"] > 0
    assert rp._AGG["lost"] == nxt["lost"] and rp._AGG["lost_reqs"] == 1


def test_an_unknown_session_is_never_called_yarn_stage():
    nxt = rp.note_prefill_end(_req("t9", _prompt(11, 9000), cached=0, stage=2), log=lambda *a: None)
    assert nxt["cause"] == "-" and nxt["lost"] == 0


def test_the_line_carries_the_stage_and_the_crossing_sets_the_mark():
    lines = []
    base = _prompt(12, 9000)
    rp.remember(rp.session_chain(base), 1)
    rp.note_prefill_end(_req("t3", base + _prompt(13, 1500), cached=0, stage=2, mark=(1, 2)), log=lambda fmt, *a: lines.append(fmt % a))
    assert "cause=yarn_stage" in lines[0] and "rope_stage=2" in lines[0], lines[0]
    from flliper.srt.managers import schedule_batch as sb

    assert "req._rp_yarn = (old, old + 1)" in inspect.getsource(sb.ScheduleBatch.retract_rope_crossings)


def test_review_the_mark_is_consumed_a_later_memory_retraction_of_the_same_request_is_a_loss():
    ids = _prompt(5, 9000)
    rp.remember(rp.session_chain(ids), 1)
    r = _req("x", ids, cached=0, stage=2, mark=(1, 2))
    a = rp.note_prefill_end(r, log=lambda *a: None)
    assert a["cause"] == "yarn_stage" and getattr(r, "_rp_yarn", None) is None
    r.cached_tokens = 4096                    # the same request, retracted for memory later, re-admitted with half its stage-2 prefix cached
    b = rp.note_prefill_end(r, log=lambda *a: None)
    assert b["cause"] != "yarn_stage" and b["lost"] > 0 and rp._AGG["lost"] == b["lost"], b


def test_review_a_prefix_another_agent_already_computed_in_this_stage_is_a_real_loss():
    base = _prompt(21, 9000)
    rp.note_prefill_end(_req("C", base + _prompt(22, 3000), stage=2), log=lambda *a: None)    # C computed the shared prefix in stage 2
    rp.note_prefill_end(_req("A", base, stage=1), log=lambda *a: None)                         # a shorter agent in stage 1 on the same prefix
    b = rp.note_prefill_end(_req("B", base + _prompt(23, 3000), cached=0, stage=2), log=lambda *a: None)   # B (stage 2) finds nothing of C's stage-2 prefix
    assert b["cause"] != "yarn_stage" and b["lost"] > 0 and "yarn_stage" not in rp._AGG["by"], b     # (A's own loss is in AGG too: the point is B is no yarn_stage)


def test_review_the_stage_mask_carries_every_stage_a_block_was_computed_in():
    base = _prompt(31, 9000)
    ch = rp.block_chain(base)
    rp.remember(ch, 2)
    rp.remember(ch, 1)
    assert rp.session_stages(ch, len(ch) * rp.BLOCK) == (1 << 1) | (1 << 2)
    assert rp.session_stages(ch, 0) == 0


def test_review_y3_an_unknown_session_in_stage_2_with_a_queued_loss_is_never_yarn_stage():
    """Review (Nachtrag 04.11.): the guard ``mask != 0`` -- no stage is known for the session (empty memo / evicted) -- must keep the label off. A stage-2 request
    with an unknown session, ``_l2l_hwm`` 8192 (it held that much while queued) and nothing cached lost 8192 tokens: another cause, and it counts. Without the
    guard ``not (0 >> stage) & 1`` is True and the real loss would hide as yarn_stage."""
    ids = _prompt(41, 9000)
    r = _req("u", ids, cached=0, stage=2)
    r._l2l_hwm = 8192
    a = rp.note_prefill_end(r, log=lambda *a: None)
    assert a["cause"] != "yarn_stage", a
    assert a["cause"] == "lost_while_queued" and a["lost"] == 8192, a
    assert rp._AGG["lost"] == 8192 and rp._AGG["lost_reqs"] == 1 and "yarn_stage" not in rp._AGG["by"], rp._AGG
