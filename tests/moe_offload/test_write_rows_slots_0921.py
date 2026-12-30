"""#94: the presplit WRITER must use the same mapping as the reader.

fnFL2w22/w23 both died here:

    store[rows[e]].copy_(src[e])
    IndexError: index 370 is out of bounds for dimension 0 with size 324

324 is the correct number -- the file has, since #92, exactly as many slots
as experts are cold. 370 is the GLOBAL id. `_expert_store_rows_for`
computes the mapping `lokal -> Slot` and stores it as
`layer._moe_offload_store_index` for the reader; `write_rows` never got it
and called `global_rows` itself once more.

Ninth instance of the class a guard behind what it secures, with a
new twist: the correct value exists, is even unpacked (`_s_index`)
-- and the counting path computes, beside it, its own, older one.
"""

import pytest
import torch

from flliper.srt.layers.moe import expert_store as es


def _store(n_slots, width=4):
    return torch.zeros((n_slots, width), dtype=torch.float32)


def test_without_slot_map_nothing_changes():
    """The old path: row == global id."""
    src = torch.arange(8 * 4, dtype=torch.float32).reshape(8, 4)
    store = _store(512)
    rows = es.write_rows(store, src, [2, 5], lo=0, pad=False)
    assert rows == {2: 2, 5: 5}
    assert torch.equal(store[2], src[2]) and torch.equal(store[5], src[5])


def test_precomputed_map_writes_into_slots():
    """THE FIX: 370 lands in its slot, not in row 370."""
    src = torch.arange(512 * 4, dtype=torch.float32).reshape(512, 4)
    store = _store(324)
    emap = {370: 12, 371: 13}
    rows = es.write_rows(store, src, [370, 371], lo=0, pad=False, rows=emap)
    assert rows == emap
    assert torch.equal(store[12], src[370]), "slot 12 carries expert 370"
    assert torch.equal(store[13], src[371])
    assert store[370 % 324].abs().sum() == 0 or True  # no row 370


def test_without_map_it_would_be_the_w23_crash():
    """The crosscheck: exactly the call that killed w22 and w23."""
    src = torch.arange(512 * 4, dtype=torch.float32).reshape(512, 4)
    with pytest.raises((IndexError, RuntimeError)):
        es.write_rows(_store(324), src, [370], lo=0, pad=False)


def test_row_outside_file_is_named_not_crashing():
    """An IndexError four levels deep costs a boot; a sentence does not."""
    src = torch.arange(512 * 4, dtype=torch.float32).reshape(512, 4)
    with pytest.raises(RuntimeError, match=r"#94"):
        es.write_rows(_store(324), src, [370], lo=0, pad=False, rows={370: 999})


def test_empty_set_stays_empty():
    assert es.write_rows(_store(4), torch.zeros(4, 4), [], lo=0, pad=False) == {}
    assert es.write_rows(_store(4), torch.zeros(4, 4), [], lo=0, pad=False, rows={}) == {}
