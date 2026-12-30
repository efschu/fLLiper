"""formhp-mtp-dvocab-1105 (D4 fix 3): the MTP draft head over Basalt's draft vocabulary. CPU + Triton interpreter.

Danger directions pinned: (a) the drafter's pick must map back to the RIGHT vocabulary id (subset logits == the full head's columns at the
subset's rows; top-k index -> hot_token_id -> id); (b) a foreign / broken id file or an ineligible worker leaves the full head untouched;
(c) the subset head reads the target's weight in place (no copy, no second owner).
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from flliper.srt import formhp_mtp_basalt as mb
from flliper.srt.speculative import formhp_mtp_draft_vocab as dv


@pytest.fixture
def formb_mtp(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP", "1")
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    monkeypatch.setenv("FLLIPER_FORMHP_MTP_RING", "1")
    monkeypatch.delenv("FLLIPER_FORMHP_MTP_DRAFT_VOCAB", raising=False)
    return monkeypatch


def _ids_file(tmp_path, ids, monkeypatch=None):
    p = tmp_path / mb.BASALT_FILES["draft_vocab"]
    p.parent.mkdir(parents=True, exist_ok=True)
    np.asarray(ids, dtype="<i4").tofile(p)
    if monkeypatch is not None:
        sha = dict(mb.BASALT_SHA256)
        sha["draft_vocab"] = mb.sha256_of(str(p))
        monkeypatch.setattr(mb, "BASALT_SHA256", sha)
    return p


def test_load_ids_unique_sorted_and_refusals(tmp_path, monkeypatch):
    # Basalt's layout: base ids ascending, added ids after them (not sorted) -- kept unique and sorted for row locality
    p = _ids_file(tmp_path, [3, 7, 9, 40, 2, 9, 41], monkeypatch)
    assert dv.load_ids(str(p), 50).tolist() == [2, 3, 7, 9, 40, 41]
    with pytest.raises(ValueError, match="outside the vocabulary"):
        dv.load_ids(str(p), 41)
    sha = dict(mb.BASALT_SHA256)
    sha["draft_vocab"] = "0" * 64
    monkeypatch.setattr(mb, "BASALT_SHA256", sha)
    with pytest.raises(ValueError, match="sha256"):
        dv.load_ids(str(p), 50)
    with pytest.raises(FileNotFoundError):
        dv.load_ids(str(tmp_path / "nope.bin"), 50)
    q = tmp_path / "odd.bin"
    q.write_bytes(b"\x01\x00\x00")
    with pytest.raises(ValueError, match="int32"):
        dv.load_ids(str(q), 50, verify=False)


def _head(v=500, h=256, seed=1, dtype=torch.bfloat16):
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(v, h, generator=g) * 0.05).to(dtype)
    return SimpleNamespace(weight=w)


def test_subset_logits_are_the_full_heads_columns():
    base = _head()
    ids = torch.tensor([0, 5, 17, 99, 250, 499])
    x = (torch.randn(3, 256, generator=torch.Generator().manual_seed(2)) * 0.5).to(torch.bfloat16)
    full = (x.float() @ base.weight.float().t())
    got = dv.subset_logits(x, base.weight, ids).float()
    assert torch.allclose(got, full[:, ids], rtol=1e-2, atol=1e-2)


def test_kernel_in_the_interpreter_matches_the_reference(monkeypatch):
    pytest.importorskip("triton")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    base = _head(v=300, h=256, seed=3)
    ids = torch.tensor(sorted(set(np.random.default_rng(4).integers(0, 300, 130).tolist())))
    x = (torch.randn(20, 256, generator=torch.Generator().manual_seed(5)) * 0.5).to(torch.bfloat16)   # 20 rows: two row tiles
    ref = dv.subset_logits_reference(x, base.weight, ids).float()
    try:
        got = dv.subset_logits(x, base.weight, ids).float()
    except Exception as exc:  # noqa: BLE001 -- interpreter limits on some hosts
        pytest.skip(f"triton interpreter unavailable: {type(exc).__name__}: {exc}")
    assert got.shape == (20, ids.numel())
    assert torch.allclose(got, ref, rtol=2e-2, atol=2e-2)
    assert torch.equal(got.argmax(-1), ref.argmax(-1))


def test_the_logits_processor_takes_the_subset_head_and_the_pick_maps_back():
    # the LogitsProcessor's head dispatch (no .weight -> quant_method.apply), then the worker's hot-token map: the drafter's pick is
    # the id of the full head's best row among the subset (danger direction (a))
    from flliper.srt.layers.logits_processor import LogitsProcessor, should_apply_lm_head_quant_method

    base = _head()
    ids = torch.tensor([1, 4, 8, 16, 64, 128, 256, 400])
    head = dv.DraftVocabHead(base, ids)
    assert not hasattr(head, "weight") and not should_apply_lm_head_quant_method(head, head.quant_method)
    assert head.base_weight() is base.weight and list(head.parameters()) == []        # in place, no second owner (c)
    x = (torch.randn(4, 256, generator=torch.Generator().manual_seed(6)) * 0.5).to(torch.bfloat16)
    logits = LogitsProcessor._compute_lm_head(SimpleNamespace(use_fp32_lm_head=False), x, head, None)
    assert logits.shape == (4, ids.numel())
    topk_index = torch.softmax(logits.float(), -1).argmax(-1, keepdim=True)
    picked = ids[topk_index].flatten()                                                  # eagle_worker_v2: self.hot_token_id[topk_index]
    full = (x.float() @ base.weight.float().t())
    mask = torch.full_like(full, float("-inf"))
    mask[:, ids] = 0
    assert torch.equal(picked, (full + mask).argmax(-1))


class _Algo:
    def __init__(self, eagle=True, eagle3=False):
        self._e, self._e3 = eagle, eagle3

    def is_eagle(self):
        return self._e

    def is_eagle3(self):
        return self._e3

    def __str__(self):
        return "EAGLE3" if self._e3 else "NEXTN"


def _worker(lm_head, **kw):
    w = SimpleNamespace(speculative_algorithm=_Algo(), topk=1, hot_token_id=None, _spec_solo_active=True, _spec_solo_is_host=True,
                        server_args=SimpleNamespace(speculative_use_rejection_sampling=False, max_running_requests=6),
                        draft_runner=SimpleNamespace(model=SimpleNamespace(lm_head=lm_head)))
    for k, v in kw.items():
        setattr(w, k, v)
    return w


def test_install_sets_the_head_and_the_map(tmp_path, formb_mtp):
    base = _head(v=60, h=64)
    _ids_file(tmp_path, [50, 2, 7, 7, 33], formb_mtp)
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_BASALT_DIR", str(tmp_path))
    w = _worker(base)
    head = dv.install(w)
    assert isinstance(head, dv.DraftVocabHead) and w.draft_runner.model.lm_head is head
    assert w.hot_token_id.tolist() == [2, 7, 33, 50] and head.ids is w.hot_token_id
    assert head.base_weight().data_ptr() == base.weight.data_ptr()                     # the target's table, read in place


@pytest.mark.parametrize("change,why", [
    ({"env": "0"}, "FLLIPER_FORMHP_MTP_DRAFT_VOCAB=0"),
    ({"topk": 2}, "topk 2"),
    ({"hot_token_id": torch.tensor([1, 2])}, "token-map"),
    ({"rejection": True}, "rejection sampling"),
    ({"algo": _Algo(eagle3=True)}, "chain only"),
    ({"shadow": True}, "shadow"),
    ({"fp32": True}, "16-bit head"),
    ({"no_formb": True}, "Form B MTP drafter"),
])
def test_ineligible_workers_keep_the_full_head(tmp_path, formb_mtp, change, why, caplog):
    base = _head(v=60, h=64, dtype=torch.float32 if change.get("fp32") else torch.bfloat16)
    _ids_file(tmp_path, [1, 2, 3], formb_mtp)
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_BASALT_DIR", str(tmp_path))
    if "env" in change:
        formb_mtp.setenv("FLLIPER_FORMHP_MTP_DRAFT_VOCAB", change["env"])
    if change.get("no_formb"):
        formb_mtp.setenv("FLLIPER_FORMHP_DRAFTER", "dflash2")
    w = _worker(base)
    if "topk" in change:
        w.topk = change["topk"]
    if "hot_token_id" in change:
        w.hot_token_id = change["hot_token_id"]
    if change.get("rejection"):
        w.server_args.speculative_use_rejection_sampling = True
    if "algo" in change:
        w.speculative_algorithm = change["algo"]
    if change.get("shadow"):
        w._spec_solo_is_host = False
    before = w.hot_token_id
    assert why in (dv.eligibility(w) or "")
    assert dv.install(w) is None
    assert w.draft_runner.model.lm_head is base and w.hot_token_id is before


def test_a_missing_or_foreign_file_keeps_the_full_head(tmp_path, formb_mtp):
    base = _head(v=60, h=64)
    formb_mtp.setenv("FLLIPER_FORMHP_MTP_BASALT_DIR", str(tmp_path))
    w = _worker(base)
    assert dv.install(w) is None and w.draft_runner.model.lm_head is base and w.hot_token_id is None   # missing
    _ids_file(tmp_path, [1, 2, 3])                                                                       # present, not Basalt's
    assert dv.install(w) is None and w.draft_runner.model.lm_head is base and w.hot_token_id is None
