"""nemochonk-422b-1223: the K/V host copy grows with the index cap (1 Mi context without 6.4 GiB pinned at the boot)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

import test_formhp_hostkv_stage_1111 as HS
import test_formhp_k48_kvindex_1221 as KX
from flliper.srt import formhp_hostkv as HK
from flliper.srt import formhp_kv_index_vmm as KI

ROWS, BOOT = 100000, 20002


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    KI.reset_for_tests()
    HK.reset_for_tests()
    monkeypatch.setattr(KI, "wanted", lambda: True)
    monkeypatch.setattr(HK, "staged_on", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_AIR_TOKENS", "4000")
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_EVAL_TICKS", "1")
    HK.set_worker_inline(True)
    yield
    HK.set_worker_inline(False)
    KI.reset_for_tests()
    HK.reset_for_tests()


def _boot():
    drv = HS.FakeDriver()
    for _ in range(2):                                         # K and V of one layer
        HK.alloc_host_staged((ROWS, 512), BOOT, driver=drv, as_tensor=HS._as_tensor)
    return HK._STAGE


def test_the_boot_maps_what_262k_tokens_need_and_no_more(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_KVINDEX_HOST_ROWS", raising=False)
    assert KI.host_boot_rows(1048577) == 262146 and KI.host_boot_rows(262145) is None        # a small pool: whole, as before
    monkeypatch.setenv("FLLIPER_FORMHP_KVINDEX_HOST_ROWS", "0")
    assert KI.host_boot_rows(1048577) is None
    monkeypatch.delenv("FLLIPER_FORMHP_KVINDEX_HOST_ROWS")
    monkeypatch.setattr(KI, "wanted", lambda: False)
    assert KI.host_boot_rows(1048577) is None                                                 # nothing withholds the rows above: whole


def test_the_cover_follows_the_mapped_rows_and_what_was_offered_is_never_given_back():
    st = _boot()
    full = st.regions[0].rows_full
    first = KI._host_cover(0, 1, False)
    assert BOOT - 1 <= first < full - 1 and st.mapped_rows() < full
    more = KI._host_cover(first + 30000, 1, False)             # the page thread (inline here) maps, the next look offers
    assert more >= first + 30000
    before = st.mapped_rows()
    HK.give_prefetch(1 << 40)                                   # the host account wants everything back
    assert st.mapped_rows() == before
    assert KI._host_cover(full, 1, True) is None and st.mapped_rows() >= full                 # an allocation waits: all of it, now


def test_what_the_start_mapped_is_the_pools_before_anybody_has_set_a_level():
    """From the construction to the index cap's first beat (or the first K/V level) nothing said which rows the pool may hand out, and the host account's giver, asked for room while the weights still loaded, took all
    but a few thousand of them back: a prompt of that minute could have been given rows without memory. A level of its own goes below the start's rows as before.

    MUTANT (``alloc_host_staged`` leaves ``level_rows`` at 0): one chunk is left."""
    st = _boot()
    assert st.level_rows == BOOT <= st.mapped_rows()
    HK.give_prefetch(1 << 40)
    assert st.mapped_rows() >= BOOT
    HK.after_cap(4000, 1)
    assert st.level_rows < BOOT and st.mapped_rows() < BOOT


@pytest.mark.parametrize("row_bytes", [272, 512, 528])
@pytest.mark.parametrize("page", [1, 2, 4, 64])
def test_every_row_on_offer_has_its_whole_block_in_mapped_memory(row_bytes, page):
    """The stream fetches four rows at once. With 272 B a row 94 MiB end 128 B short of the block of row 362 374: that row must not be on offer."""
    from flliper.srt.formhp_kvstream import CELLS_PER_BLOCK as B

    drv = HS.FakeDriver()
    for _ in range(2):
        HK.alloc_host_staged((400000, row_bytes), 20002, driver=drv, as_tensor=HS._as_tensor)
    st, ends = HK._STAGE, set()
    for want in list(range(0, 390000, 7001)) + [362374]:
        cap = KI._host_cover(want // page, page, True)
        if cap is None:
            break
        assert (cap + 1) * page >= want // page * page + 1                      # what was asked for is on offer
        last = (cap + 1) * page - 1                                             # the highest row a page id <= cap holds
        end = (last // B + 1) * B * row_bytes                                   # where the fetch of its block ends
        assert end <= min(r.mapped_bytes for r in st.regions), (want, cap, end, st.regions[0].mapped_bytes)
        ends.add(st.regions[0].mapped_bytes % (B * row_bytes) != 0)
    assert row_bytes == 512 or True in ends                                     # (the mapping did end inside a block, or this shows nothing)


def test_without_a_staged_copy_the_host_stands_behind_every_row():
    assert KI._host_cover(10 ** 6, 1, True) is None


def test_the_controller_caps_at_the_boot_rows_and_grows_only_over_mapped_rows(monkeypatch):
    st = _boot()
    engaged = []
    monkeypatch.setattr(KI, "_engage", lambda alloc, pages, page: engaged.append((pages, st.mapped_rows())))
    monkeypatch.setattr(KI, "num_pages_of", lambda a: ROWS - 1)
    monkeypatch.setattr(KI, "_group_min", lambda sched, v: int(v))
    live = [0]
    monkeypatch.setattr(KI, "_live_count", lambda a, n: live[0])
    monkeypatch.setattr(KI, "_live_pages", lambda a: (live[0], live[0]))
    monkeypatch.setattr(KI, "_need_tokens", lambda s: 0)
    c = KI.KvIndexCtl()
    alloc = type("A", (), {"page_size": 1, "available_size": lambda self: (c.cap or ROWS) - live[0]})()
    sched = type("S", (), {"token_to_kv_pool_allocator": alloc})()
    assert c.tick(sched) == "shrink" and c.cap < ROWS - 1
    for n in range(5000, 90000, 5000):                         # a long prompt / answer fills the pool
        live[0] = n
        c.tick(sched)
        c.tick(sched)
        assert c.cap is None or c.cap >= n
    assert len(engaged) > 2 and all((p + 1) <= m for p, m in engaged)       # never a cap over rows the host copy has not mapped
