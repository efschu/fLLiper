# SPDX-License-Identifier: Apache-2.0
"""nemochonk-422b-1223 (CPU only): the rows lent experts return to stay reserved at EVERY call, also while the same groups are under way."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import types

from flliper.srt import formhp_lend_rows as LR
from flliper.srt.layers.moe import formhp_bufswap_exec as BX


def test_the_standby_rows_are_reserved_beside_the_kept_book(monkeypatch):
    """MUTANT (r9b, device 23.12.): the second call returned the kept book alone -- STANDBY OVERWRITTEN, then every give-back refused."""
    book = {}
    monkeypatch.setattr(LR, "standby_rows", lambda: book)
    ex = types.SimpleNamespace(flights=[types.SimpleNamespace(rows=[(1, 0, 5)])], switched=[], drv=None)
    ex._lent_book = types.MethodType(BX.BufSwapHost._lent_book, ex)                # (the host's own: without it reserved() swallows the error and names no standby at all)
    ask = lambda: BX.BufSwapHost.reserved(ex)  # noqa: E731
    assert ask() == {(1, 0): {5}}
    book[(3, 0)] = [30]
    book[(1, 0)] = [7]
    for _ in range(3):
        assert ask() == {(1, 0): {5, 7}, (3, 0): {30}}
    book.clear()                                   # returned: the kept book never took the standby rows in
    assert ask() == {(1, 0): {5}}
    ex.flights = []
    assert ask() == {}


def test_a_kept_book_nobody_can_read_leaves_them_reserved_and_says_so(monkeypatch, caplog):
    """MUTANT (the error swallowed, as it was): not one row reserved, and not a word about it. The two tests with a stand-in that has no such book were red for it since 28.12.2026."""
    monkeypatch.setattr(LR, "standby_rows", lambda: {(3, 0): [30]})
    monkeypatch.setitem(BX.STATS, "lent_book_unread", 0)
    ex = object.__new__(BX.BufSwapHost)
    ex.drv, ex.flights, ex.switched = None, [types.SimpleNamespace(rows=[(1, 0, 5)])], []
    assert ex.reserved() == {(1, 0): {5}, (3, 0): {30}} and BX.STATS["lent_book_unread"] == 0
    ex._lent_book = lambda _lr: 1 / 0
    with caplog.at_level("ERROR"):
        assert ex.reserved() == {(1, 0): {5}, (3, 0): {30}} == ex.reserved()
    assert BX.STATS["lent_book_unread"] == 2 and sum("ZeroDivisionError" in r.getMessage() for r in caplog.records) == 1
