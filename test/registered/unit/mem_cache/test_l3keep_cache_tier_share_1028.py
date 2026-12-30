"""L3KEEP-1028 instrument: ``L3KEEP CACHE-SHARE`` -- one line per minute, the cached share split device / L2 / L3."""

import inspect
import os
import re
import time
import types
from unittest import mock

import pytest

from flliper.srt.mem_cache import cache_tier_share as cts


@pytest.fixture(autouse=True)
def _clean():
    cts.reset()
    with mock.patch.dict(os.environ, {"FLLIPER_L3KEEP_CACHE_SHARE_S": "60"}):
        yield
    cts.reset()


def _op(pages, l3fill):
    return types.SimpleNamespace(_pdflip_rs={"pages": pages, "l3fill_pages": l3fill})


def _field(line, key):
    m = re.search(r"(?<![\w.])%s=([0-9.]+)" % re.escape(key), line)
    assert m, (key, line)
    return float(m.group(1))


def test_one_line_per_window_with_the_tier_split():
    # formb139 shape: one read all from disk (182784), one half L2 (193280 over 3020 pages, 1510 from disk)
    cts.note_store_load(_op(2856, 2856), 182784)
    cts.note_store_load(_op(3020, 1510), 193280)
    assert cts.note_prefill_batch(2427, 376064, now=0.0) is None
    assert cts.note_prefill_batch(1000, 100000, now=30.0) is None
    line = cts.note_prefill_batch(573, 0, now=61.0)
    assert line is not None and line.startswith("L3KEEP CACHE-SHARE n=1 ")
    new, cached = 2427 + 1000 + 573, 376064 + 100000
    assert _field(line, "new") == new and _field(line, "cached") == cached
    assert _field(line, "l3_tok") == 182784 + 96640 and _field(line, "l2_tok") == 96640
    assert _field(line, "device_tok") == cached - 182784 - 193280
    assert abs(_field(line, "share") - 100.0 * cached / (new + cached)) < 0.06
    assert _field(line, "batches") == 3 and _field(line, "reads") == 2
    # the window restarts, the boot totals do not
    assert cts.note_prefill_batch(10, 0, now=62.0) is None
    line2 = cts.note_prefill_batch(10, 0, now=122.0)
    assert _field(line2, "new") == 20 and _field(line2, "boot_new") == new + 20


def test_device_never_negative_and_a_bad_operation_never_raises():
    cts.note_store_load(object(), 5000)          # no _pdflip_rs: counted as L2
    cts.note_store_load(None, "x")               # garbage: swallowed
    cts.note_prefill_batch(100, 1000, now=0.0)
    line = cts.note_prefill_batch(0, 0, now=60.0)
    assert _field(line, "device_tok") == 0 and _field(line, "l2_tok") == 5000


def test_period_zero_prints_nothing():
    with mock.patch.dict(os.environ, {"FLLIPER_L3KEEP_CACHE_SHARE_S": "0"}):
        assert cts.note_prefill_batch(1, 1, now=0.0) is None
        assert cts.note_prefill_batch(1, 1, now=1e6) is None


def test_both_sites_are_wired():
    from flliper.srt.managers.scheduler_components import metrics_reporter
    from flliper.srt.mem_cache import unified_radix_cache

    assert "_cts.note_prefill_batch(prefill_stats.log_input_tokens, prefill_stats.log_hit_tokens," in \
        inspect.getsource(metrics_reporter)
    assert "reqs=_cts.batch_reqs(batch)" in inspect.getsource(metrics_reporter)
    assert "_cts.note_store_load(operation, int(completed_tokens), req_id)" in inspect.getsource(unified_radix_cache)


# ----------------------------------------------------------------------------------------------- L3ANCHOR-1102
# THE >100 % COUNTER BUG: l3_tok counted when the READ landed, cached at the request's ADMISSION.

def _boot(line, key):
    return _field(line, "boot_" + key)


def test_the_old_definition_counts_a_read_beyond_the_admitted_prefix_as_l3_over_100_percent():
    """RED on the base (no request list): a 182784-token read lands, the request is admitted with cached=100000 (the
    state-aligned extent clamped to the deepest anchor): l3_tok 182784 against cached 100000 -- boot_l3 > boot_cached."""
    cts.note_store_load(_op(2856, 2856), 182784)
    cts.note_prefill_batch(5000, 100000, now=0.0)
    line = cts.note_prefill_batch(0, 0, now=61.0)
    assert _boot(line, "l3_tok") > _boot(line, "cached")           # the defect, kept for a caller without a request list


def test_per_request_attribution_caps_the_tiers_at_the_requests_cached_tokens():
    cts.note_store_load(_op(2856, 2856), 182784, "rid-a")
    cts.note_prefill_batch(5000, 100000, now=0.0, reqs=[("rid-a", 100000)])
    line = cts.note_prefill_batch(0, 0, now=61.0, reqs=[])
    assert _boot(line, "l3_tok") == 100000 and _boot(line, "unused_tok") == 82784
    assert _boot(line, "l3_tok") + _boot(line, "l2_tok") <= _boot(line, "cached")
    assert _field(line, "boot_l3") <= _field(line, "boot_share") + 1e-9


def test_l2_and_l3_split_is_kept_and_the_device_remainder_is_what_was_already_there():
    cts.note_store_load(_op(3020, 1510), 193280, "rid-b")                    # half from disk
    cts.note_prefill_batch(1000, 250000, now=0.0, reqs=[("rid-b", 250000)])
    line = cts.note_prefill_batch(0, 0, now=60.0, reqs=[])
    assert _boot(line, "l3_tok") == 96640 and _boot(line, "l2_tok") == 96640
    assert _boot(line, "device_tok") == 250000 - 193280 and _boot(line, "unused_tok") == 0


def test_a_read_in_an_earlier_window_is_attributed_at_its_batch_not_before():
    cts.note_store_load(_op(100, 100), 4096 * 3, "rid-c")
    cts.note_prefill_batch(10, 0, now=0.0, reqs=[("other", 0)])
    line1 = cts.note_prefill_batch(10, 0, now=61.0, reqs=[("other", 0)])
    assert _field(line1, "l3_tok") == 0                                     # its request has no batch yet
    cts.note_prefill_batch(10, 4096 * 3, now=62.0, reqs=[("rid-c", 4096 * 3)])
    line2 = cts.note_prefill_batch(0, 0, now=130.0, reqs=[])
    assert _field(line2, "l3_tok") == 4096 * 3 and _boot(line2, "orphan_tok") == 0


def test_a_second_batch_of_the_same_request_does_not_count_the_read_twice():
    cts.note_store_load(_op(100, 100), 8192, "rid-d")
    cts.note_prefill_batch(10, 8192, now=0.0, reqs=[("rid-d", 8192)])
    cts.note_prefill_batch(10, 12288, now=1.0, reqs=[("rid-d", 12288)])      # the next chunk: its prefix grew
    line = cts.note_prefill_batch(0, 0, now=61.0, reqs=[])
    assert _boot(line, "l3_tok") == 8192


def test_a_request_that_never_reaches_a_batch_is_an_orphan_not_a_share():
    cts.note_store_load(_op(100, 100), 50000, "rid-gone")
    cts.note_prefill_batch(10, 100, now=0.0, reqs=[("x", 100)])
    with mock.patch("time.monotonic", return_value=time.monotonic() + 1e6):   # (a bare 1e6 lies behind the clock of a machine that is up for 12 days)
        cts.note_prefill_batch(10, 100, now=61.0, reqs=[("x", 100)])
    line = cts.note_prefill_batch(0, 0, now=130.0, reqs=[])
    assert _boot(line, "orphan_tok") == 50000 and _boot(line, "l3_tok") == 0


def test_the_shares_can_never_exceed_the_cached_share_over_random_traffic():
    import random

    rnd = random.Random(1102)
    t = 0.0
    for i in range(400):
        rid = "r%d" % rnd.randrange(60)
        if rnd.random() < 0.6:
            tok = rnd.randrange(1, 300000)
            cts.note_store_load(_op(100, rnd.randrange(0, 101)), tok, rid)
        hit = rnd.randrange(0, 200000)
        cts.note_prefill_batch(rnd.randrange(0, 5000), hit, now=t, reqs=[(rid, hit)])
        t += 7.0
    line = cts.note_prefill_batch(0, 0, now=t + 100, reqs=[])
    assert _boot(line, "l2_tok") + _boot(line, "l3_tok") <= _boot(line, "cached")
    assert _field(line, "boot_l2") + _field(line, "boot_l3") <= _field(line, "boot_share") + 0.05


def test_batch_reqs_reads_host_values_only():
    class _T:
        def __len__(self):
            return 4096

    b = types.SimpleNamespace(reqs=[types.SimpleNamespace(rid="a", prefix_indices=_T()),
                                    types.SimpleNamespace(rid="b", prefix_indices=None)])
    assert cts.batch_reqs(b) == [("a", 4096), ("b", 0)]
    assert cts.batch_reqs(object()) == []
