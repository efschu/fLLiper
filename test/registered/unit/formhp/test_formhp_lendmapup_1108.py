# SPDX-License-Identifier: Apache-2.0
"""formhp-lendmapup-1108: a chunk-room lend beside the previous give-back's map-up in flight is never "booked as it is". CPU only.

230v7r (int 90c3334d8, log boot_weg2_dkrnfnvfp4bbar1sw311081355_90c3334d81_1108_135549.D.log): the give-back shrank the transient
12302 -> 10 MiB and started its map-up (GATE RELEASED ... mapup_pending=1 map_layers_left=46, lent_back=0/4741); the LONGREST lend "give 12302 MiB
(was 10) -> ok" found k_for(12302) == self.k (the lent k, the map-up not committed) and returned without a grow, while the map-up kept mapping the rows
back (card free 13243 -> 9450 -> 4315 -> 3455 MiB). CHUNK-FIT sized a 2560-row pass on the "lent" room (need 2194, avail 3221); VRAMLEDGER OOM booked=22181
vs torch 32111 MiB, then torch.OutOfMemoryError in chunk_fwd_o.
"""

from __future__ import annotations

import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_kv_elastic as KE  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import pytest  # noqa: E402

MIB = 1 << 20
LENT_K, FULL_K = 33, 128


def _ex(mapup: bool):
    calls = []
    ex = types.SimpleNamespace(transient=10 * MIB, k=LENT_K, tokens=4000, gdn=None, _handback=None, _owed_tail=None, _lending=False)
    if mapup:
        ex._mapup = {"k_to": FULL_K, "tokens_to": 4000}
    ex.k_for = lambda tokens, gdn=None: LENT_K            # the k of a 12302 MiB room = the lent k still in self.k

    def room_grow(old, nbytes, k_full):
        calls.append((old, nbytes, k_full))
        if ex.__dict__.get("_mapup") is not None:      # the real grow refuses beside a map-up (mapup_busy) or waits for it
            raise KE.ElasticRefused("a map-up to 128 rows runs on the map thread")
        return "grown"

    ex._room_grow = room_grow
    return ex, calls


def test_grow_beside_a_map_up_in_flight_takes_the_grow_path_not_the_residue_shortcut():
    ex, calls = _ex(mapup=True)
    with pytest.raises(KE.ElasticRefused):
        KE.HostKvElastic.set_transient(ex, 12302 * MIB)
    assert calls == [(10 * MIB, 12302 * MIB, LENT_K)]
    assert ex.transient == 10 * MIB                      # refused: the room stays as it was, nothing is booked as lent


def test_residue_without_a_map_up_is_still_booked_as_it_is():
    ex, calls = _ex(mapup=False)                         # formhp-vramfill-1027: same k, no map-up in flight -> no remap
    assert KE.HostKvElastic.set_transient(ex, 12302 * MIB) is None
    assert calls == [] and ex.transient == 12302 * MIB
