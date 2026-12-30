"""
Copyright 2025 SGLang Team
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from flliper.srt.mem_cache import home_stream as _home
from flliper.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator, note_drawn

if TYPE_CHECKING:
    from flliper.srt.mem_cache.memory_pool import KVCache


class TokenToKVPoolAllocator(BaseTokenToKVPoolAllocator):
    """An allocator managing the indices to kv cache data."""

    def __init__(
        self,
        size: int,
        dtype: torch.dtype,
        device: str,
        kvcache: KVCache,
        need_sort: bool,
    ):
        super().__init__(size, 1, dtype, device, kvcache, need_sort)
        self.clear()

    def clear(self):
        # The padded slot 0 is used for writing dummy outputs from padded tokens.
        self.free_pages = torch.arange(
            1, self.size + 1, dtype=torch.int64, device=self.device
        )
        self.is_not_in_free_group = True
        self.free_group = []
        self.release_pages = torch.empty((0,), dtype=torch.int64, device=self.device)
        self.drawn = None
        self._notify_clear()
        try:   # KV-FREE-TRAIL (default on, FLLIPER_KV_FREE_TRAIL=0 = off): the trail of the last free() calls, read when the idle ledger disagrees
            from flliper.srt.mem_cache.allocator import free_trail as _ft

            _ft.attach(self)
        except Exception:  # noqa: BLE001
            pass

    def available_size(self):
        # To avoid minor "len(free_pages) * 1" overhead
        return len(self.free_pages) + len(self.release_pages)

    def alloc(self, need_size: int):
        if getattr(self, "_owner_placement", None) is not None:
            self._owner_placement_tick()
        if getattr(self, "_pdflip_low_first_every", 0):
            self._pdflip_low_first_tick()
        if self.need_sort and need_size > len(self.free_pages):
            self.merge_and_sort_free()

        if need_size > len(self.free_pages) and getattr(self, "_kv_room_hook", None) is not None:
            # FORMHP-KVINDEX (nemochonk-1221 k48 (iii) d): the index cap withholds the ids above it -- an allocation it would refuse
            # raises it first (the K/V first); the restored ids go to the free list, the check below then decides as always
            if self._kv_room_hook(need_size) and self.need_sort and need_size > len(self.free_pages):
                self.merge_and_sort_free()

        if need_size > len(self.free_pages):
            return None

        select_index = self.free_pages[:need_size]
        self.free_pages = self.free_pages[need_size:]
        note_drawn(self, select_index)
        return select_index

    def free(self, free_index: torch.Tensor):
        if free_index.numel() == 0:
            return

        _home.read_here(free_index)
        if self.is_not_in_free_group:
            trail = getattr(self, "_free_trail", None)
            if trail is not None:   # KV-FREE-TRAIL: which free() returned a slot twice (a reference + a short stack, no sync; free_trail.py)
                trail.note(free_index)
            if self.need_sort:
                self.release_pages = torch.cat((self.release_pages, free_index))
            else:
                self.free_pages = torch.cat((self.free_pages, free_index))
            # Grouped frees (the else branch) are notified once, when
            # free_group_end re-enters here with the concatenated indices.
            self._notify_free(free_index)
            if getattr(self, "_owner_placement", None) is not None:
                self._owner_placement_touch()
        else:
            self.free_group.append(free_index)

    def get_cpu_copy(self, indices, mamba_indices=None):
        return self._kvcache.get_cpu_copy(indices, mamba_indices=mamba_indices)

    def load_cpu_copy(self, kv_cache_cpu, indices, mamba_indices=None):
        return self._kvcache.load_cpu_copy(
            kv_cache_cpu, indices, mamba_indices=mamba_indices
        )


# qwen-1226 (FORMHP-HOME-STREAM): the lists are the planner's; whoever takes rows or gives them back does it on the planner's stream
_home.keep_home(TokenToKVPoolAllocator, "alloc", "free")
