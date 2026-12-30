# SPDX-License-Identifier: Apache-2.0
"""pd-v100 (22.12.2026): prompts with IMAGES in the disk tier (FORMHP-L3D).

Until 29e490000e both ends of the tier left at once for a request with images (formhp_l3d ``_queue_path`` / ``on_arrival``: ``multimodal_inputs
is not None``), so a conversation with images was computed again from its first token after every restart (operation 22.12.: 153 943 tokens
with five images, held by the card alone).

The key is the tree's: the pad value of each image's content hash over its positions (``pad_input_ids``), hashed by the page chain. Driven on
the real UnifiedRadixCache through two boots over one store (the harness of test_formhp_l3d_1221), the images through the runtime's own item
class and padding. CPU only.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import types
from array import array

import pytest
import torch

from flliper.srt import formhp_l3d as L3
from flliper.srt.managers.mm_utils import MultiModalityDataPaddingPatternMultimodalTokens
from flliper.srt.managers.schedule_batch import Modality, MultimodalDataItem, MultimodalInputs, Req
from flliper.srt.pdflip import vision_rank_runner as vrr
from flliper.srt.sampling.sampling_params import SamplingParams

from test_formhp_l3d_1221 import P, _check_rows, _no_tier_left_behind, _Server, _turn  # noqa: F401 -- the fixture is autouse here too

IMG = 10                       # the placeholder token of the processor ([IMG])
A, B = 40, 103                 # the image's positions, both ends included
TRACKS = ((36, 32), (130, 128), (200, 192))
OUT = [9001, 9002, 9003, 9004, 9005, 9006]
NEXT = OUT + [7001 + i for i in range(40)]          # the next turn: the answer and new text behind it (deeper than every state of the first)


def _pixels(seed):
    return torch.randn(3, 28, 28, generator=torch.Generator().manual_seed(seed))


def _mm(seed, spans=((A, B),)):
    """The request's images as the tokenizer hands them over: a fresh item object each time, hashed from its pixels."""
    items = []
    for i, (a, b) in enumerate(spans):
        it = MultimodalDataItem(modality=Modality.IMAGE, feature=_pixels(seed + i), offsets=[(a, b)])
        it.set_pad_value()
        items.append(it)
    return MultimodalInputs(mm_items=items, im_token_id=IMG)


def _text(n=200, spans=((A, B),)):
    ids = [1000 + (i * 37) % 911 for i in range(n)]
    for a, b in spans:
        ids[a:b + 1] = [IMG] * (b + 1 - a)
    return ids


def _prompt(mm, n=200, spans=((A, B),)):
    """The ids the scheduler queues: the model's ``pad_input_ids``."""
    return MultiModalityDataPaddingPatternMultimodalTokens().pad_input_tokens(_text(n, spans), mm)


def _boot1(monkeypatch, root, mm, prompt):
    s1 = _Server(monkeypatch, root)
    _turn(s1, "a", prompt, OUT, TRACKS, mm)
    n = s1.drain_persist()
    return s1, n


def _root(tmp_path):
    (tmp_path / "l3").mkdir(exist_ok=True)
    return tmp_path / "l3" / "nc-direct"


def test_the_same_image_comes_back_after_a_restart(monkeypatch, tmp_path):
    root = _root(tmp_path)
    mm = _mm(1)
    s1, n = _boot1(monkeypatch, root, mm, _prompt(mm))
    assert n >= 1 and s1.l3.stats["images_persist"] >= 1 and s1.l3.stats["images_refused"] == 0, dict(s1.l3.stats)
    deepest = max(d for d, _sid in s1.path_states())
    s2 = _Server(monkeypatch, root)
    again = _mm(1)                                                   # the same picture in the next request: another object, the same content
    nxt = _prompt(again) + NEXT
    req, lk, rj = s2.arrive_and_restore("b-arrive", nxt, again)
    assert lk is not None and rj is not None and rj.ok, dict(s2.l3.stats)
    assert rj.d == deepest > B, (rj.d, deepest)
    r2 = s2.req("b", nxt, again)
    assert len(r2.prefix_indices) == deepest
    _check_rows(s2, r2, nxt, deepest)                                # the image's rows included, byte for byte


def _another_image_never_meets(monkeypatch, root, first, first_ids, other, other_ids):
    _boot1(monkeypatch, root, first, first_ids)
    s2 = _Server(monkeypatch, root)
    s2.arrive_and_restore("b-arrive", other_ids + NEXT, other)
    r2 = s2.req("b", other_ids + NEXT, other)
    got = len(r2.prefix_indices)
    assert got <= A, f"{got} rows of a prompt with ANOTHER image were taken (its image starts at {A})"
    return s2, got


def test_two_images_under_the_same_text_never_meet(monkeypatch, tmp_path):
    x, y = _mm(1), _mm(2)
    px, py = _prompt(x), _prompt(y)
    assert px[:A] == py[:A] and px[B + 1:] == py[B + 1:] and px[A] != py[A], "the text is the same, only the picture differs"
    s2, got = _another_image_never_meets(monkeypatch, _root(tmp_path), x, px, y, py)
    assert got == 32, got                                            # the text before the image is still found (its state at 32)
    assert s2.l3.stats["images_lookup"] >= 1


def test_mutant_without_the_image_in_the_key_the_wrong_picture_is_served(monkeypatch, tmp_path):
    """The placeholder ids as the tokenizer wrote them, the check switched off: the other image takes the first one's rows."""
    monkeypatch.setattr(L3, "images_keyed", lambda req, ids: (True, ""))
    x, y = _mm(1), _mm(2)
    with pytest.raises(AssertionError, match="ANOTHER image"):
        _another_image_never_meets(monkeypatch, _root(tmp_path), x, _text(), y, _text())


def test_placeholder_ids_are_refused_by_name_at_both_ends(monkeypatch, tmp_path, caplog):
    root = _root(tmp_path)
    s1, _n = _boot1(monkeypatch, root, _mm(1), _text())              # ids nobody padded
    assert s1.l3.stats["images_refused"] >= 1 and s1.l3.stats["images_persist"] == 1, dict(s1.l3.stats)   # the chunk in FRONT of the image only
    with monkeypatch.context() as m:                                 # even a lookup without the check finds no row of the image: none was written
        m.setattr(L3, "images_keyed", lambda req, ids: (True, ""))
        s2 = _Server(monkeypatch, root)
        _req, _lk, rj = s2.arrive_and_restore("b0", _text() + NEXT, _mm(2))
        assert rj is not None and rj.d == 32 <= A, rj and rj.d
    mm = _mm(1)
    _boot1(monkeypatch, root, mm, _prompt(mm))                       # a store that has the padded chain
    s2 = _Server(monkeypatch, root)
    with caplog.at_level("WARNING"):
        _req, lk, rj = s2.arrive_and_restore("b", _text() + NEXT, _mm(1))
    assert lk is None and rj is None and s2.l3.stats["lookups"] == 0 and s2.l3.stats["images_refused"] == 1
    assert any("IMAGES rid=b not in the disk tier (lookup): item 0: positions 40..103 do not carry its content hash" in r.getMessage()
               for r in caplog.records), [r.getMessage() for r in caplog.records]


def test_images_keyed_reads_every_image_its_own_hash_and_only_the_positions_it_has(monkeypatch):
    spans = ((8, 23), (40, 71))
    mm = _mm(5, spans)
    ids = array("q", _prompt(mm, 90, spans))
    req = types.SimpleNamespace(rid="r", multimodal_inputs=mm)
    assert L3.images_keyed(req, ids) == (True, "")
    assert L3.images_keyed(req, list(ids)) == (True, "")             # a plain list too
    assert L3.images_keyed(req, ids[:50]) == (True, "") and L3.images_keyed(req, ids[:30]) == (True, "")   # a chunk's path: inside / before an image
    swapped = array("q", ids)
    swapped[60] = ids[10]                                            # one position carries the OTHER image's value
    ok, why = L3.images_keyed(req, swapped)
    assert not ok and "item 1: positions 40..71" in why, why
    mm.mm_items[0].pad_value = 1_000_007                             # a pad value that is not its content's
    assert not L3.images_keyed(req, ids)[0]
    mm = _mm(5, spans)
    mm.mm_items[1].hash = None
    assert "own content hash" in L3.images_keyed(types.SimpleNamespace(multimodal_inputs=mm), ids)[1]
    mm = _mm(5, spans)
    mm.mm_items[1].offsets = None
    assert "names no positions" in L3.images_keyed(types.SimpleNamespace(multimodal_inputs=mm), ids)[1]
    assert L3.images_keyed(types.SimpleNamespace(multimodal_inputs=None), ids) == (True, "")               # text
    monkeypatch.setenv("FLLIPER_MM_SKIP_COMPUTE_HASH", "1")          # ids drawn per request: nothing to find again
    assert "per request" in L3.images_keyed(types.SimpleNamespace(multimodal_inputs=_mm(5, spans)), ids)[1]


def test_the_switch_leaves_images_out_as_before(monkeypatch, tmp_path):
    root = _root(tmp_path)
    monkeypatch.setenv(L3.ENV_IMAGES, "0")
    mm = _mm(1)
    s1, n = _boot1(monkeypatch, root, mm, _prompt(mm))
    assert n == 0 and s1.l3.stats["persist_queued"] == 0
    monkeypatch.delenv(L3.ENV_IMAGES)
    s1, n = _boot1(monkeypatch, root, mm, _prompt(mm))               # default ON
    assert n >= 1
    monkeypatch.setenv(L3.ENV_IMAGES, "0")
    s2 = _Server(monkeypatch, root)
    _req, lk, _rj = s2.arrive_and_restore("b", _prompt(_mm(1)) + NEXT, _mm(1))
    assert lk is None and s2.l3.stats["lookups"] == 0


# ------------------------------------------------------------------------------------------------------------- the image stage and the tier
def _waiting(ids, mm, rid="v"):
    req = Req(rid=rid, origin_input_text="", origin_input_ids=array("q", ids), sampling_params=SamplingParams(temperature=0, max_new_tokens=8))
    req.extra_key = None
    req.multimodal_inputs = mm
    return req


def _stage(solo=True):
    return types.SimpleNamespace(_formhp_solo=solo)


def _read_back(s, req):
    """The read thread's part of a held request, then the scheduler's (the insert)."""
    s.l3.service(s.sched)
    rj = s.l3.restore_q.popleft()
    s.l3._restore(rj)
    rj.ok = True
    s.l3.done_q.append(rj)
    s.l3.service(s.sched)


def test_the_tower_waits_for_the_disk_and_is_not_loaded_for_an_image_it_brings_back(monkeypatch, tmp_path):
    root = _root(tmp_path)
    mm = _mm(1)
    _boot1(monkeypatch, root, mm, _prompt(mm))
    s2 = _Server(monkeypatch, root)
    req = _waiting(_prompt(_mm(1)) + NEXT, _mm(1))
    s2.l3.on_arrival(req)
    assert L3.holds(req)
    assert vrr.stage_skip_verdict(_stage(), req) == (vrr.WAIT, 0, "l3d")
    stage, wait = vrr.skip_cached(_stage(), [req])
    assert stage == [] and wait == [req] and not getattr(req, "_pdflip_vision_skip", False)
    _read_back(s2, req)
    verdict, covered, _src = vrr.stage_skip_verdict(_stage(), req)
    assert verdict == vrr.SKIP and covered > B, (verdict, covered)
    stage, wait = vrr.skip_cached(_stage(), [req])
    assert (stage, wait) == ([], []) and req._pdflip_vision_skip is True and vrr.pending_items(req) == []
    # MUTANT: the stage as it was (blind to the tier): the tower for an image the disk was bringing back
    blind = _waiting(_prompt(_mm(1)) + NEXT, _mm(1), rid="blind")
    assert vrr.stage_skip_verdict(_stage(solo=False), blind)[0] == vrr.STAGE


def test_another_image_is_staged_at_once(monkeypatch, tmp_path):
    root = _root(tmp_path)
    mm = _mm(1)
    _boot1(monkeypatch, root, mm, _prompt(mm))
    s2 = _Server(monkeypatch, root)
    monkeypatch.setenv(L3.ENV_MIN_GAIN, "48")                        # the text before the image (32) is not worth a read
    other = _waiting(_prompt(_mm(2)) + NEXT, _mm(2))
    s2.l3.on_arrival(other)
    assert not L3.holds(other) and vrr.stage_skip_verdict(_stage(), other)[0] == vrr.STAGE


def test_without_the_tier_the_stage_decides_as_before():
    L3._reset_for_tests()
    req = _waiting(_prompt(_mm(1)), _mm(1))
    assert vrr.stage_skip_verdict(_stage(), req) == (vrr.STAGE, 0, "local")
    req.prefix_indices = torch.arange(B + 1)
    assert vrr.stage_skip_verdict(_stage(), req) == (vrr.SKIP, B + 1, "local")


def test_the_minute_line_counts_the_images(monkeypatch, tmp_path, caplog):
    mm = _mm(1)
    s1, _n = _boot1(monkeypatch, _root(tmp_path), mm, _prompt(mm))
    with caplog.at_level("INFO"):
        s1.l3._min_line(s1.l3.t_min + 60.0)
    line = [r.getMessage() for r in caplog.records if " MIN state=" in r.getMessage()][-1]
    assert "images persist/lookup/refused=" in line and not line.endswith("=0/0/0"), line
