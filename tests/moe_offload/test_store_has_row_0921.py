"""(21.09.): the sentinel reader that did not exist.

`mark_rows_written` has published since day one which store rows a
rank has written. `rows_written` reads this -- and had NULL CALLERS
(devindex, 21.09.). Group D therefore reads the whole checkpoint a second
time, even though P has the same experts in the shared tmpfs: fnFL2w1 237 s and
~14 GiB page cache against a container ceiling of ~93 GiB.

This test pins down the semantics of the reader BEFORE a consumer attaches
to it -- conservative in every uncertain direction, because the mistake "read
again" costs time and the mistake "skip it" loads a model with a
gap.

OPEN, and recorded here so no one overlooks it: the store holds
REPACKED bytes (`[presplit] layer N: repack + presplit at load`), the
checkpoint raw ones. A veto in the load path by checkpoint NAMES therefore
cannot map the two onto each other; the consumer of this reader must attach
AFTER model build and fill the post-repack tensors from the store.
"""

import os
import tempfile

from flliper.srt.layers.moe import expert_store as es


def test_store_has_row_is_conservative(monkeypatch):
    d = tempfile.mkdtemp()
    monkeypatch.setenv(es.STORE_DIR_ENV, d)
    es.forget_written_rows()

    # no sentinel -> "read from the checkpoint"
    assert es.store_has_row("L0", "w13_qweight", 5, 3) is False

    es.mark_rows_written(d, "L0", "w13_qweight", 0, [3, 5, 7])
    assert es.store_has_row("L0", "w13_qweight", 5, 3) is True
    # a row that nobody wrote
    assert es.store_has_row("L0", "w13_qweight", 6, 3) is False
    # another tensor attribute does NOT share the sentinel
    assert es.store_has_row("L0", "w2_qweight", 5, 3) is False

    # the cache must not miss a fresh publish
    es.mark_rows_written(d, "L0", "w13_qweight", 1, [6])
    assert es.store_has_row("L0", "w13_qweight", 6, 3) is True


def test_store_off_answers_false(monkeypatch):
    """Without a store there is nothing to skip."""
    monkeypatch.setenv(es.STORE_DIR_ENV, "")
    es.forget_written_rows()
    assert es.store_has_row("L0", "w13_qweight", 5, 3) is False


def test_an_unreadable_sentinel_loads_rather_than_raises(monkeypatch):
    """A broken sentinel is a loader, not a crash -- the checkpoint
    is still right there."""
    d = tempfile.mkdtemp()
    monkeypatch.setenv(es.STORE_DIR_ENV, d)
    es.forget_written_rows()
    path = es.store_path(d, "L0", "w13_qweight") + ".r0.written.json"
    with open(path, "w") as fh:
        fh.write("{ this is not json")
    assert es.store_has_row("L0", "w13_qweight", 5, 3) is False


def test_the_reader_is_exported():
    """A reader that cannot be imported is again left without
    a caller -- exactly the state that #75 ends."""
    for name in ("rows_written", "written_rows_cached",
                 "forget_written_rows", "store_has_row"):
        assert name in es.__all__, name
