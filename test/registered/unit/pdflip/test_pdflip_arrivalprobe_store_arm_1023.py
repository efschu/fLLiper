"""ARRIVALPROBE-1023: the store arm hashes from the host chain's END (the FA rule of the fetch).

Metal: NF boot ``boot_weg2_dkrnfint4h6ablxcw3spmlrhlvwfl3kartenbar1sw310232018_cebd0da264_1023_201915``
(front + D logs in /srv/flliper/docker-acceptance/nf/evidence), rid pdflip-2-23, prompt 42022:

  front D-PROBE device=0 host=11072 store=41280 covered=41280 uncached_d=742 -> CLASSIFY R2 short, D_NOW
  D TP0 #823 HEAD-VOTE ANCHOR matched=11072 anchor_depth=41280      (the probe's moment: fine)
  D TP0 KV-COMPACT / S39 L3-DROP FORMA node=35 children=11 child_host_tokens=8896 (D's own room,
                      "every page is in the store, the KV comes back from there")
  D TP0 #823 HEAD-VOTE ANCHOR matched=2432 (device 0 + host 2432) anchor_depth=32512
  D TP0 #1472 READ-TRACE asked=512 readable=0 why=no-file; R13 ... keys=618
                      (618 = (42021 - 2432) / 64: the store arm's span from local_match=2432 under the
                      last hash of last_host_node = best_match_node at 32512 -- keys nobody wrote)
  D TP0 X-GATE-TERMS total=42022 head=32512 store=2432 floor=32512 uncached=9510 -> W31
                      (S59 not due: store arm 2432 <= floor 32512) -> W50-REROUTE midstream, RESUME-VIA-P
  front SET-REPROBE host=2432 store=41280 u 742 -> 742 (the store still held it)
  front P served cached_tokens=41984 of 42022 (L3); USAGE ttft_s=56.386 sleep_s=21.089

So the probe's u=742 was what D had to compute -- if D read the store. Its X gate did not credit the store
because the arm asked the wrong key chain. Fixed: the arm starts at ``state_anchor_depth`` (FA), reads 41280,
S59 becomes due, D re-reads instead of refusing (EXPECTED R1/R2: u = what D prefills; R7: no refusal for a context
the store holds below X). Pinned on the REAL ``Scheduler._pdflip_local_store_matches`` with a hash-chain store.

Run (only after the planner's "host free"):
  /srv/flliper/gpu-arb/pytest_gedeckelt.sh test/registered/unit/pdflip/test_pdflip_arrivalprobe_store_arm_1023.py
"""

from __future__ import annotations

import hashlib
import os
from types import SimpleNamespace

import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

PAGE = 64
TOTAL, HOST, ANCHOR, STORE = 42022, 2432, 32512, 41280   # pdflip-2-23 after D's drop
X_LIMIT = 6464                                          # X-GATE limit=6464 (front_x 6400 + one page)
HALF_X = 3200                                           # CLASSIFY halfX=3200
RID = "pdflip-2-23"
IDS = [(i * 7919 + 13) % 151643 for i in range(TOTAL)]


def _h(prev, toks):
    return hashlib.sha1(("%s|%s" % (prev, ",".join(map(str, toks)))).encode()).hexdigest()


def _chain(ids):
    out, prev = [], None
    for p in range(len(ids) // PAGE):
        prev = _h(prev, ids[p * PAGE:(p + 1) * PAGE])
        out.append(prev)
    return out


CHAIN = _chain(IDS)


class _ChainStore:
    """``store_presence_pages`` as the content-key store answers it: the span's pages chained from
    ``last_hash``, leading run present, min-clamped to the last page that carries a mamba anchor
    (``batch_exists_v2`` trailing pool)."""

    def __init__(self, kv_depth=STORE, anchors=(ANCHOR, STORE)):
        self.kv = set(CHAIN[: kv_depth // PAGE])
        self.anchors = {CHAIN[a // PAGE - 1] for a in anchors if a}
        self.calls = []

    def __call__(self, tokens, last_hash, prefix_keys=None, **_kw):
        toks = list(tokens)
        self.calls.append((len(toks), last_hash))
        prev, lead, anchored = last_hash, 0, 0
        for p in range(len(toks) // PAGE):
            k = _h(prev, toks[p * PAGE:(p + 1) * PAGE])
            if k not in self.kv:
                break
            lead = p + 1
            if k in self.anchors:
                anchored = lead
            prev = k
        return anchored


def _node(depth):
    return SimpleNamespace(get_last_hash_value=lambda: CHAIN[depth // PAGE - 1],
                           get_prefix_hash_values=lambda parent: None, parent=None)


def _sched(store, anchor=ANCHOR, pp_size=1):
    req = SimpleNamespace(
        rid=RID, full_untruncated_fill_ids=list(IDS), prefix_indices=[], host_hit_length=HOST,
        state_anchor_depth=anchor,
        # with a cache controller last_host_node IS best_match_node: its chain ends at the anchor
        last_host_node=_node(anchor if (anchor and anchor > HOST) else HOST),
        extra_key=None, _compute_max_prefix_len=lambda n: n - 1,
    )
    tree = SimpleNamespace(cache_controller=SimpleNamespace(store_presence_pages=store), page_size=PAGE,
                           is_eagle=False, hicache_storage_pass_prefix_keys=False)
    s = SimpleNamespace(tree_cache=tree, waiting_queue=[req], ps=SimpleNamespace(pp_size=pp_size))
    return s, req


def _vote(s):
    from flliper.srt.managers import scheduler as sch

    return sch.Scheduler._pdflip_local_store_matches(s, [RID])[RID]


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    # literal names: on the base (no switch) the semantic cases still run and go RED on the vote
    monkeypatch.delenv("FLLIPER_PDFLIP_STORE_ARM_FROM_ANCHOR", raising=False)
    monkeypatch.delenv("FLLIPER_PDFLIP_PREFETCH_FROM_ANCHOR", raising=False)
    yield


def test_geometry_is_the_metal():
    assert (TOTAL - 1 - HOST) // PAGE == 618                 # R13 keys=618 on D TP0
    assert TOTAL - ANCHOR == 9510                            # X-GATE uncached=9510
    assert TOTAL - STORE == 742                              # D-PROBE uncached_d=742
    assert TOTAL - ANCHOR > X_LIMIT and TOTAL - STORE < HALF_X


def test_pdflip_2_23_arm_reads_the_store_from_the_anchor():
    """RED on cebd0da264: the vote is 2432 (keys from 2432 under the hash of 32512 exist nowhere)."""
    store = _ChainStore()
    s, _req = _sched(store)
    assert _vote(s) == STORE
    (n_tok, last_hash), = store.calls
    assert n_tok == TOTAL - 1 - ANCHOR                       # the 9509-token tail, not 39589
    assert last_hash == CHAIN[ANCHOR // PAGE - 1]


def test_pdflip_2_23_before_the_arm_asked_keys_nobody_wrote(monkeypatch):
    from flliper.srt.managers import scheduler as sch

    monkeypatch.setenv(sch.STORE_ARM_FROM_ANCHOR_ENV, "0")
    store = _ChainStore()
    s, _req = _sched(store)
    assert _vote(s) == HOST                                  # X-GATE-TERMS store=2432
    (n_tok, _lh), = store.calls
    assert n_tok // PAGE == 618


def test_s59_rereads_instead_of_the_w31_and_d_computes_the_probes_u():
    """The gate's own terms (total, head, store arm, floor) through S59's rule: with the arm fixed the
    re-read is due (no W31 on 9510); after it lands D prices 742 = the front's u (R2 kurz, under X)."""
    from flliper.srt.pdflip import d_store_reread as rr

    store = _ChainStore()
    s, _req = _sched(store)
    terms = (TOTAL, ANCHOR, _vote(s), ANCHOR)
    assert TOTAL - rr.priced_match(terms) == 9510 > X_LIMIT   # the verdict the gate takes first
    due, key = rr.reread_due(terms, (), True)
    assert due and key == (ANCHOR, STORE)
    landed = (TOTAL, STORE, STORE, STORE)                     # the re-read raised the floor
    assert TOTAL - rr.priced_match(landed) == 742 < HALF_X <= X_LIMIT
    assert not rr.reread_due(landed, (key,), True)[0]


def test_s59_was_not_due_on_the_metal_terms(monkeypatch):
    from flliper.srt.managers import scheduler as sch
    from flliper.srt.pdflip import d_store_reread as rr

    monkeypatch.setenv(sch.STORE_ARM_FROM_ANCHOR_ENV, "0")
    s, _req = _sched(_ChainStore())
    terms = (TOTAL, ANCHOR, _vote(s), ANCHOR)
    assert terms == (42022, 32512, 2432, 32512)              # X-GATE-TERMS, to the token
    assert not rr.reread_due(terms, (), True)[0]             # -> W31 -> RESUME-VIA-P


def test_store_silent_past_the_anchor_keeps_the_tree_vote():
    """The arm claims only what the store answered: nothing past the anchor -> local_match, as before
    (the anchor itself is the head arm's term; S59 keeps its contract)."""
    from flliper.srt.pdflip import d_store_reread as rr

    store = _ChainStore(kv_depth=ANCHOR, anchors=(ANCHOR,))
    s, _req = _sched(store)
    v = _vote(s)
    assert v == HOST
    assert not rr.reread_due((TOTAL, ANCHOR, v, ANCHOR), (), True)[0]


def test_no_deeper_anchor_is_byte_identical(monkeypatch):
    from flliper.srt.managers import scheduler as sch

    for anchor in (None, 0, HOST):
        store_new, store_old = _ChainStore(), _ChainStore()
        s_new, _ = _sched(store_new, anchor=anchor)
        v_new = _vote(s_new)
        monkeypatch.setenv(sch.STORE_ARM_FROM_ANCHOR_ENV, "0")
        s_old, _ = _sched(store_old, anchor=anchor)
        v_old = _vote(s_old)
        monkeypatch.delenv(sch.STORE_ARM_FROM_ANCHOR_ENV)
        assert v_new == v_old == STORE, anchor              # chain from HOST: the store answers 2432..41280
        assert store_new.calls == store_old.calls


def test_pp_group_keeps_the_old_start():
    store = _ChainStore()
    s, _req = _sched(store, pp_size=3)
    assert _vote(s) == HOST
    assert store.calls[0][0] == TOTAL - 1 - HOST


def test_fa_switch_off_moves_the_arm_with_the_fetch(monkeypatch):
    """One rule for fetch and arm: FA off -> both start at device+host."""
    from flliper.srt.managers import scheduler as sch

    monkeypatch.setenv(sch.PREFETCH_FROM_ANCHOR_ENV, "0")
    store = _ChainStore()
    s, _req = _sched(store)
    assert _vote(s) == HOST


def test_switch_default_on():
    from flliper.srt.managers import scheduler as sch

    assert sch._store_arm_from_anchor_on({})
    assert sch._store_arm_from_anchor_on({sch.STORE_ARM_FROM_ANCHOR_ENV: "1"})
    assert not sch._store_arm_from_anchor_on({sch.STORE_ARM_FROM_ANCHOR_ENV: "0"})


def test_named_line_and_the_fa_counter_stays_the_fetchs():
    import logging

    from flliper.srt.managers import scheduler as sch

    seen = []

    class _H(logging.Handler):
        def emit(self, record):
            seen.append(record.getMessage())

    h = _H(level=logging.INFO)
    lg = sch.logger
    old_level = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    try:
        sch._STORE_ARM_FROM_ANCHOR_N[0] = 0                  # the line's throttle counts from here
        fa_before = sch._PREFETCH_FROM_ANCHOR_N[0]
        s, _req = _sched(_ChainStore())
        _vote(s)
    finally:
        lg.removeHandler(h)
        lg.setLevel(old_level)
    assert sch._PREFETCH_FROM_ANCHOR_N[0] == fa_before      # the FA line stays the fetch's instrument
    assert any("ARRIVALPROBE STORE-ARM-FROM-ANCHOR" in m and "anchor=32512" in m for m in seen)
