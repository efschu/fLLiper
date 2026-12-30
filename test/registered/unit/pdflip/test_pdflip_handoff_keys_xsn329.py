"""xsn328/329: P's handed-over page keys and a read's own."""
from __future__ import annotations

import logging
import os
from types import SimpleNamespace

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.radix_cache import RadixKey  # noqa: E402
from flliper.srt.mem_cache.utils import get_hash_str  # noqa: E402
from flliper.srt.pdflip import handoff_keys as hk  # noqa: E402
from flliper.srt.pdflip.handoff_keys import first_mismatch, keys_for_span  # noqa: E402


def test_span_slices_the_handed_keys_by_page():
    keys = [f"k{i}" for i in range(10)]
    assert keys_for_span(keys, 0, 10) == keys
    assert keys_for_span(keys, 4, 3) == ["k4", "k5", "k6"]
    assert keys_for_span(keys, 4, 7) == keys[4:]     # partial coverage: P's list is one page short
    assert keys_for_span(keys, 10, 2) is None         # nothing covered
    assert keys_for_span(keys, 0, 0) is None
    assert keys_for_span(None, 0, 3) is None
    assert keys_for_span(keys, 3, 4, page_size=2) is None   # unaligned
    assert keys_for_span(keys, 4, 4, page_size=2) == ["k2", "k3"]


def test_first_mismatch():
    assert first_mismatch(["a", "b"], ["a", "b"]) is None
    assert first_mismatch(["a", "b", "c"], ["a", "x", "c"]) == 1
    assert first_mismatch(["a"], ["a", "b"]) == 1


def test_hit_query_and_hold_are_wired():
    from flliper.srt.managers import cache_controller as cc, scheduler as sc
    assert hasattr(cc, "PDFLIP_HANDOFF_PAGE_KEYS")
    src = open(cc.__file__).read()
    i = src.index("def _storage_hit_query")
    assert "PDFLIP_HANDOFF_PAGE_KEYS.get(operation.request_id)" in src[i:i + 3000]
    s2 = open(sc.__file__).read()
    assert "keys_for_span(_hd, int(_matched_len)" in s2
    j = s2.index("def _pdflip_release_dormant_hold")
    assert "PDFLIP_HANDOFF_PAGE_KEYS.pop" in s2[j:j + 1500]


# ---- which keys a read asks for: group P's list is compared, never taken ----------------------------------------------------------------------------

class Store:
    """Leading pages, as the file backend counts them; keeps what it was asked."""

    def __init__(self, keys):
        self.keys, self.asked = set(keys), []

    def batch_exists(self, batch, extra_info=None):
        self.asked += list(batch)
        return next((i for i, k in enumerate(batch) if k not in self.keys), len(batch))


def chain(ids, page, bigram, last_hash=None):
    """The keys of the full pages of ``ids``, as a tree builds them."""
    return get_hash_str(RadixKey(list(ids), is_bigram=bigram), last_hash, page_size=page)


@pytest.fixture(params=[(1, True), (1, False), (4, True)], ids=["a page a token", "one token a key", "four tokens a page"])
def text(request):
    page, bigram = request.param
    ids = list(range(700, 700 + 40 * page))
    return SimpleNamespace(page=page, bigram=bigram, ids=ids, keys=chain(ids, page, bigram))


@pytest.fixture(params=["the one for K/V alone", "the one with states"])
def query(request):
    """(store, operation) -> (keys, tokens) of the real question."""
    from flliper.srt.managers import cache_controller as cc
    from flliper.srt.mem_cache.hybrid_cache import hybrid_cache_controller as hc

    alone = request.param == "the one for K/V alone"
    saved = dict(cc.PDFLIP_HANDOFF_PAGE_KEYS)
    cc.PDFLIP_HANDOFF_PAGE_KEYS.clear()
    hk.COMPARED.update(reads=0, others=0)

    def ask(store, op, page):
        me = SimpleNamespace(get_hash_str=get_hash_str, page_size=page, storage_backend=store, _draft_presence_transfer=lambda: None)
        return (cc.HiCacheController if alone else hc.HybridCacheController)._storage_hit_query(me, op)

    ask.registry = cc.PDFLIP_HANDOFF_PAGE_KEYS
    ask.op = lambda rid, tokens, last_hash=None: (cc.PrefetchOperation if alone else hc.PrefetchOperation)(rid, torch.zeros(0, dtype=torch.long), tokens, last_hash)
    yield ask
    cc.PDFLIP_HANDOFF_PAGE_KEYS.clear()
    cc.PDFLIP_HANDOFF_PAGE_KEYS.update(saved)


def errors(caplog):
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.parametrize("behind", [0, 24], ids=["from the start", "behind a node of the reader's own"])
def test_a_read_asks_with_its_own_keys_and_they_are_the_handed_ones(text, query, caplog, behind):
    """As it runs: both groups build their keys alike, also behind a node the reader has computed itself; the list ends a page early, as group P's does."""
    span = text.keys[behind:]
    query.registry["pdflip-1-1"] = keys_for_span(text.keys[:-1], behind * text.page, len(span) * text.page, text.page)
    op = query.op("pdflip-1-1", RadixKey(text.ids[behind * text.page:], is_bigram=text.bigram), text.keys[behind - 1] if behind else None)
    store = Store(text.keys)
    with caplog.at_level(logging.INFO):
        got, _n = query(store, op, text.page)
    assert store.asked == span == list(got)[:len(span)] and errors(caplog) == [] and hk.COMPARED == {"reads": 1, "others": 0}


@pytest.mark.parametrize("behind", [0, 24], ids=["from the start", "behind a node of the reader's own"])
def test_a_list_that_was_cut_at_another_place_is_not_read_with(text, query, caplog, behind):
    """The request registers again while its earlier read is still under way: it has found more by itself meanwhile, the list in the registry begins further on, and every key in it is one the store has.
    Read with, K/V and state of later tokens would go under these ones."""
    span, later = text.keys[behind:], behind + 8
    op = query.op("pdflip-1-1", RadixKey(text.ids[behind * text.page:], is_bigram=text.bigram), text.keys[behind - 1] if behind else None)
    query.registry["pdflip-1-1"] = keys_for_span(text.keys, later * text.page, len(span) * text.page, text.page)
    store = Store(text.keys)
    with caplog.at_level(logging.INFO):
        got, _n = query(store, op, text.page)
    assert store.asked == span == list(got)[:len(span)]
    (said,) = errors(caplog)
    assert "rid=pdflip-1-1" in said and f"of {len(span) - 8} pages" in said and "from page 0 on" in said and text.keys[later][:12] in said and span[0][:12] in said
    assert hk.COMPARED == {"reads": 1, "others": 1}


def test_a_list_of_another_text_is_named_with_its_first_page(text, query, caplog):
    """The list is that of an earlier text of the request: the same up to page 20, and the store holds that one alone. What the two share is found, the rest is computed anew."""
    other = chain(text.ids[:20 * text.page] + [t + 5000 for t in text.ids[20 * text.page:]], text.page, text.bigram)
    same = hk.first_mismatch(text.keys, other)
    assert same in (19, 20)                                          # (a key of two tokens looks one ahead)
    query.registry["pdflip-1-1"] = other
    store = Store(other)
    op = query.op("pdflip-1-1", RadixKey(text.ids, is_bigram=text.bigram))
    got, n = query(store, op, text.page)
    assert store.asked == text.keys and hk.COMPARED["others"] == 1
    assert (list(got), n) == (text.keys[:same], same * text.page) and f"from page {same} on" in errors(caplog)[0]


def test_every_read_is_compared(text, query, caplog):
    """Not the first twelve and then one in 256: the thirteenth is found, too."""
    for i in range(13):
        query.registry["pdflip-1-1"] = list(text.keys) if i < 12 else text.keys[1:]
        query(Store(text.keys), query.op("pdflip-1-1", RadixKey(text.ids, is_bigram=text.bigram)), text.page)
        assert len(errors(caplog)) == (i == 12)
    assert hk.COMPARED == {"reads": 13, "others": 1}


def test_the_question_for_a_told_length_asks_with_the_own_keys_too(text, caplog):
    """How far group P's stages may go is asked from the start of the text; it loads nothing, but has to ask for what the read behind it asks for."""
    from flliper.srt.managers import pdflip_store_told as told

    store, ids = Store(text.keys), RadixKey(text.ids, is_bigram=text.bigram)
    cc = SimpleNamespace(get_hash_str=get_hash_str, storage_backend=store, _presence_pool_transfers=lambda: None)
    assert told._anchored_pages_full_span(cc, ids, text.page, handoff_keys=text.keys[:-1]) == len(text.keys) and errors(caplog) == []
    store.asked.clear()
    assert told._anchored_pages_full_span(cc, ids, text.page, handoff_keys=text.keys[2:]) == len(text.keys)
    assert store.asked == text.keys and "- (a told length)" in errors(caplog)[0]


def test_the_list_a_read_carries_itself_is_compared_too(text, query, caplog):
    """Without an entry in the registry the read's own list counts, which the tree has cut."""
    op = query.op("pdflip-1-1", RadixKey(text.ids, is_bigram=text.bigram))
    op.pdflip_page_keys = text.keys[3:]
    store = Store(text.keys)
    query(store, op, text.page)
    assert store.asked == text.keys and len(errors(caplog)) == 1
