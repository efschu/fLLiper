"""formhp-pf2b-runner-1108 S1f (part 5): the HOME MIRROR of a stage segment -- the persistent per-layer state a segment holds on its card during
an episode, and what it writes back to the home (the 5090, the decode owner). Pattern: pdflip/p_layer_split.py (HOME MIRROR, UPSTREAM TAKES):
every layer keeps one home; a card that executes a non-home layer holds a MIRROR (KV rows / GDN state in its own buffers) and writes every
chunk's new KV rows and the GDN state back to home, so home holds a complete copy before it runs, publishes or anchors anything.

Per non-host segment (layers [l0, l1) on a card):
* QSA layers: the PREFIX CELLS (V1, KV_IN at the episode start: the cached prefix's KV of the segment's QSA layers, copied from home -- the
  stage's attention reads its own pool; priced in full, ``prefix_cell_bytes``), the EPISODE CELLS (the new KV cells of this episode's tokens -- later micro-batches attend to earlier ones of the same episode;
  each micro-batch's cells also go home right away, KV_OUT) and the INDEXER KEYS of prefix + episode (the indexer scores every prefix key;
  64 B per token and layer); the selected PREFIX cells are staged per micro-batch through the ring the planner already counts;
* GDN layers: the SSM + conv state per request (STATE_IN at the start, STATE_OUT at the end).
Write-back = KV cells of every token of the episode for the segment's QSA layers + the GDN state per request and layer -- the same arithmetic
as p_layer_split.writeback_bytes (kv per token and layer x tokens + state per request and layer).
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

KV_CELL_BYTES = 1088          # QSA cell per token and layer (K + V fp8 / int8_g64 + scales), physik-5k / FORMHP-KVSTREAM
INDEXER_KEY_BYTES = 64        # indexer key per token and layer
GDN_STATE_BYTES = 48 * 128 * 128 * 4 + 61440   # SSM fp32 + conv per request and layer


@dataclasses.dataclass(frozen=True)
class Mirror:
    card: str
    l0: int
    l1: int
    attn_layers: int
    gdn_layers: int
    episode_cell_bytes: int
    prefix_cell_bytes: int        # V1 KV_IN: the cached prefix's cells of the QSA layers (home has them: no write-back)
    indexer_key_bytes: int
    state_bytes: int
    writeback_bytes: int

    @property
    def vram_bytes(self) -> int:
        return self.episode_cell_bytes + self.prefix_cell_bytes + self.indexer_key_bytes + self.state_bytes


def mirror(card: str, l0: int, l1: int, qsa: Sequence[bool], *, prefix: int, episode_tokens: int, requests: int = 1) -> Mirror:
    na = sum(1 for l in range(l0, l1) if qsa[l])
    ng = (l1 - l0) - na
    cells = na * int(episode_tokens) * KV_CELL_BYTES
    pcells = na * int(prefix) * KV_CELL_BYTES
    keys = na * (int(prefix) + int(episode_tokens)) * INDEXER_KEY_BYTES
    state = ng * max(1, int(requests)) * GDN_STATE_BYTES
    wb = na * int(episode_tokens) * KV_CELL_BYTES + ng * max(1, int(requests)) * GDN_STATE_BYTES
    return Mirror(card, int(l0), int(l1), na, ng, cells, pcells, keys, state, wb)
