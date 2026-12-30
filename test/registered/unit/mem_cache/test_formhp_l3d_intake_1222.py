# SPDX-License-Identifier: Apache-2.0
"""nemochonk-1222 (v100): a conversation on the disk is found whichever way its ids reached the scheduler.

The ids of a request travel as one ``array('q')`` now and the images' pad values are written into the array (formhp_fast_intake; ``0`` = the code before: a list
through ``torch.as_tensor`` and ``tolist``). The disk tier names its files by a hash over exactly these ids (formhp_l3d.page_hexes / state_key), so a conversation an
earlier server wrote is only found if the ids are the same, bit for bit.

  * the former way writes, the short way finds -- to the deepest state, every row -- and the other way round (the switch may be thrown on a store that is in use);
  * the names themselves are pinned as literals: the code that makes them is the one of a1f1ae8c18 (the server that wrote the store in use), so whoever changes them
    makes every stored conversation unreadable and meets it here.

Two boots over one store on the real UnifiedRadixCache, the harness of test_formhp_l3d_1221. The writer is this tree with the switch off, not the earlier server. CPU."""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

from array import array

import pytest

from flliper.srt import formhp_fast_intake as FI
from flliper.srt import formhp_l3d as L3
from flliper.srt.managers import mm_utils as MU
from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalInputs

from test_formhp_l3d_1221 import P, _check_rows, _no_tier_left_behind, _Server, _turn  # noqa: F401 -- the fixture is autouse here too

IMG = 10
SPANS = ((40, 71), (104, 119))                     # two images: over page borders, and inside a page
HASHES = (0x1234567890ABCDEF, 0x0FEDCBA987654321)     # their content hashes, as the front sends them for a known image
TEXT = [1000 + (i * 37) % 911 for i in range(200)]
OUT = [9001, 9002, 9003, 9004, 9005, 9006]
TRACKS = ((68, 64), (130, 128), (200, 192))


def front_ids():
    ids = list(TEXT)
    for a, b in SPANS:
        ids[a:b + 1] = [IMG] * (b + 1 - a)
    return ids


def images():
    items = []
    for (a, b), h in zip(SPANS, HASHES):
        it = MultimodalDataItem(modality=Modality.IMAGE, offsets=[(a, b)], hash=h)
        it.set_pad_value()
        items.append(it)
    return MultimodalInputs(mm_items=items, im_token_id=IMG)


def intake(monkeypatch, way, mm):
    """What the scheduler makes of a request's ids (handle_generate_request): ``way`` "1" = the array, "0" = as before."""
    monkeypatch.setenv(FI.ENV, way)
    FI.reset_for_tests()
    ids = array("q", MU.MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(array("q", front_ids()), mm))
    monkeypatch.delenv(FI.ENV)
    FI.reset_for_tests()
    return ids


def boots(monkeypatch, tmp_path, writer, reader, spoil=None):
    (tmp_path / "l3").mkdir(exist_ok=True)
    root = tmp_path / "l3" / "nc-direct"
    mm = images()
    s1 = _Server(monkeypatch, root)
    _turn(s1, "a", list(intake(monkeypatch, writer, mm)), OUT, TRACKS, mm)
    assert s1.drain_persist() >= 1
    deepest = max(d for d, _ in s1.path_states())
    s2 = _Server(monkeypatch, root)
    again = images()
    ids = intake(monkeypatch, reader, again)
    if spoil is not None:
        spoil(ids)
    nxt = list(ids) + OUT + [7001 + i for i in range(40)]
    _req, _lk, rj = s2.arrive_and_restore("b-arrive", nxt, again)
    return s2, rj, deepest, nxt, again


@pytest.mark.parametrize("writer,reader", [("0", "1"), ("1", "0"), ("1", "1")])
def test_what_one_way_wrote_the_other_finds(monkeypatch, tmp_path, writer, reader):
    s2, rj, deepest, nxt, mm = boots(monkeypatch, tmp_path, writer, reader)
    assert rj is not None and rj.ok, (dict(s2.l3.stats), rj and rj.why)
    assert rj.d == deepest > SPANS[-1][1]
    r2 = s2.req("b", nxt, mm)
    assert len(r2.prefix_indices) == deepest
    _check_rows(s2, r2, nxt, deepest)


def test_mutant_one_id_off_is_not_found(monkeypatch, tmp_path):
    """The test above can tell: one position of the first image that carries another value, and nothing behind the page before it comes back."""
    monkeypatch.setattr(L3, "images_keyed", lambda req, ids: (True, ""))                 # the tier's own check of the images would refuse it before the names do

    def spoil(ids):
        ids[SPANS[0][0]] += 1

    _s2, rj, deepest, _nxt, _mm = boots(monkeypatch, tmp_path, "0", "1", spoil)
    assert rj is None or rj.d <= SPANS[0][0] < deepest


def test_the_names_on_the_disk_are_the_ones_of_the_store_in_use(monkeypatch):
    for way in ("0", "1"):
        ids = intake(monkeypatch, way, images())
        hexes = L3.page_hexes(ids, len(ids) // P, P, None)
        assert [h[:16] for h in hexes[:4]] + [hexes[-1][:16]] == NAMES
        assert L3.state_key(hexes[-1], ids[len(hexes) * P:])[:16] == STATE
        assert L3.page_hexes(list(ids), len(ids) // P, P, None) == hexes                 # a list names the same files
        assert L3.page_hexes(ids, len(ids) // P, P, "salt")[0] != hexes[0]                # another namespace never meets


#: the names of this conversation's files, by the code of a1f1ae8c18 (formhp_l3d.py and mem_cache/ unchanged since)
NAMES = ["405ef6f9685f59d7", "e5ce7eb03adc60fd", "2001fca15b654ac8", "9366e7f4ce9ea003", "be23f76ffc51d388"]
STATE = "fa46f718891dbab9"
