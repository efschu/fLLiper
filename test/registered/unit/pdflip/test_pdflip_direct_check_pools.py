"""What the check of the direct way asks of the RAM's pools (pdflip/direct_handover.py, Offer.compare): the rows and states as they lie there, and which pages were there already when this process came to write them.
The real pools on a real arena file, no card."""
from __future__ import annotations

import os
import shutil
import threading
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt.mem_cache.hicache_migrate import MambaBlobSpec  # noqa: E402
from flliper.srt.mem_cache.pool_host.arena_mamba_pool import ArenaMambaPoolHost  # noqa: E402
from flliper.srt.mem_cache.pool_host.arena_pool import ArenaMHAHostPool  # noqa: E402
from flliper.srt.mem_cache.storage.file.hicache_arena import ShmArena  # noqa: E402

pytestmark = pytest.mark.skipif(shutil.which("gcc") is None, reason="needs gcc")

L, H, D, S = 2, 2, 4, 5
CELL = H * D * 2                                    # BF16


def kv_pool(arena, tokens):
    """A pool with both layers of a page of ``tokens`` tokens: K of layer 0, K of layer 1, then V."""
    block = CELL * tokens
    window = types.SimpleNamespace(total_bytes=4 * block, extents=((0, 2 * block), (2 * block, 2 * block)))
    p = object.__new__(ArenaMHAHostPool)
    vars(p).update(layout="layer_first", page_size=tokens, layer_num=L, head_num=H, head_dim=D, dtype=torch.bfloat16, device="cpu", pin_memory=False, size=S, element_dim=H * D, can_use_jit=True, token_stride_size=CELL,
                   free_slots=torch.arange(S), slot_used=torch.zeros(S, dtype=torch.bool), lock=threading.Lock(), kv_buffer=torch.zeros(2, L, S, H, D, dtype=torch.bfloat16))
    p._arena_init_fields()
    p.bind(arena, window, role="kv", pin=False)
    p._backend = types.SimpleNamespace(_get_suffixed_key=lambda h: h, _arena_evict_to_disk=lambda *_a: 0)
    return p


@pytest.mark.parametrize("tokens", [1, 4], ids=["a page a token", "four tokens a page"])
def test_the_cells_are_the_bytes_of_the_page(tmp_path, tokens):
    arena = ShmArena(str(tmp_path / "kv.bin"), 4 * CELL * tokens, 8)
    p = kv_pool(arena, tokens)
    rows = p.alloc_write(["a", "b", "c"])
    page = torch.randint(0, 255, (3, 4 * CELL * tokens), dtype=torch.uint8)
    for i in range(3):
        arena.slot_view(int(rows[i * tokens] - S) // tokens, 4 * CELL * tokens)[:] = page[i].numpy().tobytes()
    some = [i for i in range(3 * tokens) if i % 2 == 0]
    for layer in range(L):
        for x, first in (("K", 0), ("V", 2)):
            got = p.cells(rows[some], layer, x)
            assert got.shape == (len(some), H, D) and got.dtype == torch.bfloat16
            want = torch.stack([page[i // tokens][(first + layer) * CELL * tokens + i % tokens * CELL:][:CELL] for i in some])
            assert torch.equal(got.contiguous().view(len(some), -1).view(torch.uint8), want)
    with pytest.raises(RuntimeError, match="1 of 2 rows do not lie in the RAM's arena"):
        p.cells(torch.tensor([int(rows[0]), 2]), 0, "K")                                                      # a staging row


@pytest.mark.parametrize("who", [lambda p, arena: p, lambda p, arena: kv_pool(arena, 1), lambda p, arena: types.SimpleNamespace(alloc_write=lambda names: p.claim_bulk_noroom([names])[0])],
                         ids=["this process", "the other group", "this process, a chain at once"])
def test_a_page_that_was_there_is_older_until_its_place_is_somebody_elses(tmp_path, who):
    arena = ShmArena(str(tmp_path / "kv.bin"), 4 * CELL, 4)
    p = kv_pool(arena, 1)
    p._own_extents = [(0, 4 * CELL)]
    rows = p.alloc_write(["a", "b"])
    assert p.older_than_mine(rows).tolist() == [False, False] and p.complete_write(rows) == 2
    again = p.alloc_write(["x", "b", "a", "y"])                                                               # the same text computed a second time, with more behind and in front
    assert p.older_than_mine(again).tolist() == [False, True, True, False] and set(rows.tolist()) < set(again.tolist())
    assert p.complete_write(again) == 2
    assert p.older_than_mine(rows).tolist() == [True, True]
    p.free(rows)
    p.free(again)
    arena.free_slots([int(rows[0]) - S], "the test makes room")
    other = who(p, arena).alloc_write(["z"])                                                                  # the one place that is free
    assert other.tolist() == rows[:1].tolist() and p.older_than_mine(rows).tolist() == [False, True]


def test_rows_that_came_from_a_card_which_had_computed_them_again(tmp_path):
    arena = ShmArena(str(tmp_path / "kv.bin"), 4 * CELL * 4, 8)
    p = kv_pool(arena, 4)
    rows = p.alloc_write(["a", "b", "c"])
    assert p.older_than_mine(rows[4:6], all_of_them=True).all()
    assert p.older_than_mine(rows).tolist() == [False] * 4 + [True] * 4 + [False] * 4                         # (a page as a whole)
    some = torch.tensor([2, int(rows[4]), 10 ** 6])                                                           # a row that does not lie in the arena has no older version there
    assert p.older_than_mine(some, all_of_them=True).tolist() == [False, True, False] and p.older_than_mine(rows).tolist() == [False] * 4 + [True] * 4 + [False] * 4


def test_a_state_is_read_as_the_card_has_it(tmp_path):
    spec = MambaBlobSpec(num_layers=2, num_heads=2, head_dim=2, state_size=2, conv_dim=6, conv_width=2, key_dim=2, value_dim=2, units=2, temporal_itemsize=4, conv_itemsize=2)
    total = spec.temporal_bytes + spec.conv_bytes
    arena = ShmArena(str(tmp_path / "mamba.bin"), total, 8)
    p = object.__new__(ArenaMambaPoolHost)
    vars(p).update(size=S, page_size=1, layout="layer_first", device="cpu", pin_memory=False, num_mamba_layers=2, temporal_state_shape=(2, 2, 2), temporal_state_elem_size=8, conv_state_shapes=[(6, 2)],
                   conv_state_elem_sizes=[12], temporal_dtype=torch.float32, conv_dtype=torch.float16, dtype=torch.float16, free_slots=torch.arange(S), temporal_buffer=torch.zeros(2, S, 2, 2, 2),
                   conv_buffer=[torch.zeros(2, S, 6, 2, dtype=torch.float16)])
    p._arena_init_fields()
    p._pdflip_parts = (spec, [1], 0, 0, 2)
    assert p.ensure_bound(types.SimpleNamespace(_arena=arena, canonical_mamba_blob=types.SimpleNamespace(total_bytes=total), _arena_for=lambda _n: arena, _get_suffixed_key=lambda k: k,
                                                _log_key=lambda _pool, k: k, _arena_evict_to_disk=lambda *_a: 0))
    cache = types.SimpleNamespace(temporal=torch.randn(2, 4, 2, 2, 2), conv=[torch.randn(2, 4, 6, 2).to(torch.float16)])
    row = p.alloc_write(["h"])
    p.backup_from_device_all_layer(types.SimpleNamespace(mamba_cache=cache, num_mamba_layers=2, size=4), row, torch.tensor([3]), "direct")
    for part, t in (("t", cache.temporal), ("c", cache.conv[0])):
        assert torch.equal(p.state_of(part, int(row)), t[:, 3].reshape(2, -1).contiguous().view(torch.uint8))
    with pytest.raises(RuntimeError, match="does not lie in the RAM's arena"):
        p.state_of("t", 2)
