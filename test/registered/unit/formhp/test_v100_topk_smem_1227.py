# SPDX-License-Identifier: Apache-2.0
"""The widths flashinfer's radix kernel does not start at (kernels.ops.elementwise.topk_flashinfer.radix_need, .prefill_topk).

Its launch fills a block's shared memory with keys to the last byte and does not count the 16 bytes the kernel has there itself. Where the width is a little below a multiple of that many keys the card refuses the launch.
Measured: a prompt of 599 665 tokens, a pass of 8 063 rows in two halves; the first one ended at 595 698, 8 bytes too many, and the refusal ended the server; the 164 halves before it had 80 bytes and more to spare.

The library runs on a card only. The stand-in here selects in torch and refuses what a card with that much room refuses."""
import os
import sys
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.kernels.ops.elementwise import sdsa_topk as K  # noqa: E402
from flliper.kernels.ops.elementwise import topk_flashinfer as F  # noqa: E402
from flliper.srt.utils import cuda_tolerated  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402
from test_v100_topk_flashinfer_1223 import TOPK, Library, Recorder  # noqa: E402

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

ROOM = 101376                                                # what an RTX 5090 (and a 3080) says
SMALL = F.RADIX_FIXED_BYTES + 4 * 4100                       # a card whose blocks hold 4 100 keys: the edge lies at 8 200


class Card(Library):
    """The stand-in refuses a launch that needs more than ``room``; ``own`` = the bytes of its own the kernel really has. A refusal leaves its code on the thread, as CUDA does."""

    def __init__(self, room, own=F.RADIX_OWN_BYTES, also=()):
        super().__init__()
        self.room, self.own, self.also, self.pending = room, own, set(also), 0

    def radix_topk_ragged_transform(self, sc, out, *a):
        n = int(sc.shape[1])
        if F.radix_need(n, self.room) - (F.RADIX_OWN_BYTES if n > (self.room - F.RADIX_FIXED_BYTES) // 4 else 0) + self.own > self.room or n in self.also:
            self.calls.append(("refused", tuple(sc.shape), 0))
            self.pending = 1
            raise RuntimeError("Check failed: (status == cudaSuccess) is false: TopKRaggedTransform failed with error code invalid argument")
        super().radix_topk_ragged_transform(sc, out, *a)

    def clear(self, rts=None):
        had, self.pending = self.pending, 0
        return [had] if had else []


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    for name, new in (("_OFF", [None]), ("_ARMED", {}), ("_SAID", [])):
        monkeypatch.setattr(F, name, new)
    monkeypatch.setattr(F, "_stream_key", lambda d: 0x10)
    monkeypatch.delenv(F.ENV, raising=False)


@pytest.fixture
def card(monkeypatch):
    """-> armed(room, library): the boot's way, without its check."""
    def armed(room, lib):
        monkeypatch.setattr(F, "_room", lambda d: room)
        F._ARMED[0] = F._Armed(lib, "cpu")
        monkeypatch.setattr(cuda_tolerated, "clear_last_error", lib.clear)
        return lib
    return armed


def _step(rows, n):
    g = torch.Generator().manual_seed(n)
    sc = (torch.randn(rows, n, generator=g) * 64).round() / 64
    lens = torch.tensor([1, TOPK, TOPK + 1] + [n] * (rows - 3), dtype=torch.int32)
    return sc, lens


def test_the_widths_the_kernel_does_not_start_at():
    """The end of the measured half is one of them, the ends around it are not, nor are the shapes of the boot's check, the widths of the 23.12.2026 table, or the page table's."""
    no = [n for n in range(F.MIN_KEYS + 1, (1 << 20) + 1) if F.radix_need(n, ROOM) > ROOM]
    assert F.radix_need(595698, ROOM) == ROOM + 8 and 595698 in no
    assert not {591602, 599665, 446468, 1 << 20, 400000, 800000, *(n for n, _ in F.PREFILL_SHAPES)} & set(no)
    ranges = [n for a, n in zip([0] + no, no) if n != a + 1]
    assert len(no) == 3608 and len(ranges) == 41 and ranges[0] == 49641 and no[-1] == 1042608
    assert all(F.radix_need(n, ROOM) <= ROOM for n in range(1025, 24825))                                         # one block a row has no words of its own


def test_at_such_a_width_the_trees_kernel_is_taken_and_said_once(card, caplog):
    lib = card(ROOM, Card(ROOM))
    with caplog.at_level("INFO", logger=F.logger.name):
        got = [F.prefill_topk("cpu", n, TOPK) is None for n in (591602, 595698, 595698, 599665, 620501)]
    assert got == [False, True, True, False, True] and not lib.calls
    said = [r for r in caplog.records if "SDSA kernel takes the top-k over" in r.getMessage()]
    assert len(said) == 1 and said[0].levelname == "INFO" and "595698 keys a row" in said[0].getMessage() and "101384 bytes" in said[0].getMessage() and "101376" in said[0].getMessage()


def test_a_card_that_allows_more_is_asked_and_has_other_widths(card):
    card(2 * ROOM, Card(2 * ROOM))
    assert F.prefill_topk("cpu", 595698, TOPK) is not None and F.radix_need(595698, 2 * ROOM) <= 2 * ROOM
    full = 2 * ((2 * ROOM - F.RADIX_FIXED_BYTES) // 4)                                                            # two blocks, both filled to the last byte
    assert F.prefill_topk("cpu", full, TOPK) is None and F.prefill_topk("cpu", full + 1, TOPK) is not None and F.prefill_topk("cpu", 49648, TOPK) is not None
    card(0, Card(1 << 30))                                                                                        # off a card: no limit
    assert F.prefill_topk("cpu", 595698, TOPK) is not None


def test_the_limit_is_the_cards_own_word(monkeypatch):
    asked = []
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: asked.append(str(d)) or types.SimpleNamespace(shared_memory_per_block_optin=232448))
    assert F._room("cuda:0") == 232448 and asked == ["cuda:0"] and F._room("cpu") == 0


def test_a_refused_launch_is_computed_again_by_the_trees_kernel_and_ends_nothing(card, caplog):
    """A width the arithmetic has nothing against, refused all the same: the step's picks are the tree's kernel's, nothing is left on the thread, and the width stays there."""
    lib = card(ROOM, Card(ROOM, also=(9000, 9500)))
    out, picks = torch.full((6, TOPK), -7, dtype=torch.int32), []
    with caplog.at_level("INFO", logger=F.logger.name):
        for n in (9000, 9500):
            sc, lens = _step(6, n)
            run = F.prefill_topk("cpu", n, TOPK)
            assert run(sc, lens, out) is out
            picks.append(torch.equal(out, K.sdsa_topk_ref(sc, lens - 1, None, TOPK)))
            assert lib.pending == 0, "the next launch of anybody would end with this refusal"
            assert run(sc, lens, out) is out and F.prefill_topk("cpu", n, TOPK) is None                          # .. also for the caller that still holds the step
    assert picks == [True, True]
    said = [r for r in caplog.records if "was refused" in r.getMessage()]
    assert len(said) == 1 and said[0].levelname == "WARNING" and "9000 keys a row" in said[0].getMessage() and "invalid argument" in said[0].getMessage()
    sc, lens = _step(6, 9001)
    assert F.prefill_topk("cpu", 9001, TOPK)(sc, lens, out) is out and lib.calls[-1][0] == "radix"                # the others stay with the radix kernel


def _arm(monkeypatch, lib, room=SMALL):
    from pathlib import Path

    monkeypatch.setattr(F, "_load", lambda p: lib)
    monkeypatch.setattr(F, "_room", lambda d: room)
    monkeypatch.setattr(cuda_tolerated, "clear_last_error", lib.clear)
    monkeypatch.setattr(F, "MIN_KEYS", 100)
    shapes = ((101, 8), (900, 6))
    return F.arm("cpu", torch.empty(max(F.selftest_floats(1500, shapes), 8 * 8300)), 1500, TOPK, path=Path("/x/120f/cached_ops/topk/topk.so"), record=Recorder, shapes=shapes)


def test_the_boot_looks_at_the_last_width_that_starts_and_at_the_first_that_does_not(monkeypatch, caplog):
    lib = Card(SMALL)
    with caplog.at_level("INFO", logger=F.logger.name):
        txt = _arm(monkeypatch, lib)
    wide = [c for c in lib.calls if c[1][1] > 8000]
    assert [c[0] for c in wide] == ["radix", "refused"] and wide[1][1][1] == wide[0][1][1] + 1 == 8193
    assert "78 cases:" in txt and "8 x 8192 (the last width before" in txt and "8 x 8193 (refused, computed by the SDSA kernel)" in txt
    a = F._ARMED[0]
    assert not a.refused and not a.said and not caplog.records                                                    # a refusal that was asked for is no news


@pytest.mark.parametrize("own, says", [(0, "8193 keys a row need .* the launch was not refused"), (48, "8192 keys a row need .* the launch was refused: RuntimeError: Check failed")])
def test_a_library_that_computes_another_way_is_found_by_the_boot(monkeypatch, own, says):
    """A flashinfer that counts its words, and one that has more of them: the check says which width went another way, and its caller switches the library off."""
    with pytest.raises(RuntimeError, match=f"^ML5-TOPK-FLASHINFER SELFTEST {says}.*this flashinfer computes its blocks another way than 0.7.0"):
        _arm(monkeypatch, Card(SMALL, own=own))


def test_an_error_left_on_the_thread_is_the_checks_verdict_and_not_the_end_of_the_boot(monkeypatch):
    lib = Card(SMALL)
    real = K.sdsa_topk_slots

    def launch(*a, **k):                                                                                          # every kernel of ours asks for the last error behind its launch
        if lib.pending:
            raise RuntimeError("CUDA error: invalid argument")
        return real(*a, **k)
    monkeypatch.setattr(K, "sdsa_topk_slots", launch)
    monkeypatch.setattr(cuda_tolerated, "clear_last_error", lambda rts=None: [])
    from pathlib import Path

    monkeypatch.setattr(F, "_load", lambda p: lib)
    monkeypatch.setattr(F, "_room", lambda d: SMALL)
    monkeypatch.setattr(F, "MIN_KEYS", 100)
    with pytest.raises(RuntimeError, match="^ML5-TOPK-FLASHINFER SELFTEST a refused launch left its error behind: CUDA error: invalid argument"):
        F.arm("cpu", torch.empty(8 * 8300), 1500, TOPK, path=Path("/x/120f/cached_ops/topk/topk.so"), record=Recorder, shapes=((101, 8), (900, 6)))
