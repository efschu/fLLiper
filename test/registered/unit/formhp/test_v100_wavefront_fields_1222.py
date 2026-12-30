"""nemochonk-1222 (v100 fields) -- every field of the Mistral operating ForwardBatch is known to the wavefront cut.

Device, candidate 1832d5e34e, 22.12.2026 (boot_nemochonk_formb5_v100_1832d5e34e_pdv100cand_1222_000735.D.log):
    FORMHP-PFOVERLAP FALLBACK reason=field:mamba_track_mask_cpu count=1
All 80 rounds of >= 1728 tokens in the acceptance ran sequentially. The operating part of the same boot counted 48 rounds with
field:mamba_track_mask_cpu and 1 with field:pdflip_turn_tracks. The guard in ``formhp_pf_overlap.batch_refusal`` refuses every set field it does not
know, and it names only the FIRST one in declaration order. Fixing only that field would let ``reqs`` (set by init_new on every extend) take its
place on the next boot. The fix of 14.11. (28809df21f) knew both fields but never reached this line.


  1. Every dataclass field of ForwardBatch is in exactly ONE class of the cut. The tables are disjoint and name only real fields.
     MUTANT: a ForwardBatch with one more field fails that check, and the cut refuses the field by name.
  2. The operating batch is built by the REAL ``ForwardBatch.init_new`` from the real ScheduleBatch dataclass. Its extend state is set as
     prepare_for_extend leaves it on a Form B host: the mamba extra buffer with the track tensors and their plain-list mirrors, the MTP worker's
     FULL capture, and the streamed KV's end lengths. The cut does not refuse it. Every field it sets lands in the children by its class: sliced,
     rewritten, or the identical object. MUTANT: the cut without ``mamba_track_mask_cpu`` refuses it with the device's reason.
  3. Every copied field passes unchanged into both children, and every refused field is refused by its own name.
  4. Attributes outside the dataclass: the parent's per-forward caches stay out of the children. Every such attribute the source tree assigns is
     classified (a static scan). MUTANT: a new assignment fails the scan.
  5. The FIELDS line names every set field by class once, and later only new names.
"""

from __future__ import annotations

import dataclasses
import itertools
import os
import re
import typing
from types import SimpleNamespace

import pytest
import torch

from flliper.srt import formhp_pf_overlap as pfo
from flliper.srt.managers.schedule_batch import ScheduleBatch
from flliper.srt.model_executor import forward_batch_info as fbi
from flliper.srt.speculative.spec_info import SpeculativeAlgorithm
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

#: the device's round: "round=2 mode=sequential tokens=8192 ... ranges=1" after "FALLBACK reason=field:mamba_track_mask_cpu"
T_BOOT = 8192
M_CUT = 4096          # the range policy's cut of 8192 rows (K=2: 4096 | 4096)
TRACK_CHUNK = 64      # the mamba cache chunk the track lands on
PASSING = ("token", "token_last_axis", "rewritten", "parent_only", "copied")
DATA_CLASSES = PASSING + ("refused",)


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI_FRONT", raising=False)
    monkeypatch.delenv("FLLIPER_FORMHP_PF_OVERLAP_MULTI", raising=False)
    pfo.reset_fields_census()
    yield
    pfo.reset_fields_census()


def _classify_all(cls) -> typing.Dict[str, str]:
    """{field: class} of every dataclass field of ``cls``; AssertionError naming the fields the cut does not know (what the mutant must fail)."""
    out = {f.name: pfo.field_class(f.name) for f in dataclasses.fields(cls)}
    unknown = sorted(n for n, c in out.items() if c not in DATA_CLASSES)
    assert not unknown, f"ForwardBatch fields the wavefront cut does not know: {unknown}"
    return out


# 1. the classification ----------------------------------------------------------------------------------------------------------------
def test_every_forward_batch_field_is_in_exactly_one_class():
    classes = _classify_all(fbi.ForwardBatch)
    assert pfo.unclassified_fields() == []
    names = set(classes)
    tables = {"token": pfo._TOKEN_FIELDS, "token_last_axis": pfo._TOKEN_LAST_AXIS, "rewritten": pfo._REWRITTEN,
              "parent_only": pfo._PARENT_ONLY, "copied": pfo._COPIED, "refused": tuple(pfo._REFUSED)}
    for (a, x), (b, y) in itertools.combinations(tables.items(), 2):
        assert not set(x) & set(y), (a, b, set(x) & set(y))
    for k, t in tables.items():
        assert set(t) <= names, (k, set(t) - names)      # no stale name in a table
    assert sum(len(set(t)) for t in tables.values()) == len(names)
    # the per-request tables of the multi cut name copied / rewritten fields only
    for name in pfo._PER_REQ_A + pfo._ROLL_REQ:
        assert classes[name] in ("copied", "rewritten"), name
    # the attributes outside the dataclass are no fields
    assert not (set(pfo._DYN_DROPPED) | set(pfo._DYN_REFUSED)) & names
    # every refused entry names its path
    assert all(isinstance(v, str) and v for v in list(pfo._REFUSED.values()) + list(pfo._DYN_REFUSED.values()) + list(pfo._DYN_DROPPED.values()))


def test_mutant_an_unknown_field_fails_the_check_and_is_refused_by_name(monkeypatch):
    FB2 = dataclasses.make_dataclass("FB2", [("brand_new_field", typing.Optional[int], dataclasses.field(default=None))], bases=(fbi.ForwardBatch,))
    with pytest.raises(AssertionError, match="brand_new_field"):
        _classify_all(FB2)
    assert pfo.unclassified_fields(FB2) == ["brand_new_field"]
    fb = _operating_batch(monkeypatch, cls=FB2)
    assert pfo.batch_refusal(fb) is None                  # unset: the default
    fb.brand_new_field = 7
    assert pfo.batch_refusal(fb) == "field:brand_new_field"
    with pytest.raises(pfo.ForwardBatchSplitRefused, match="field:brand_new_field"):
        pfo.build_children(fb, M_CUT, track_chunk=TRACK_CHUNK)


# 2. the operating batch through the real init_new -----------------------------------------------------------------------------------------
def _req(rid: str, total: int) -> SimpleNamespace:
    """A text request as the scheduler holds it: no LoRA, no images, no logprobs, no embeddings."""
    return SimpleNamespace(lora_id=None, rid=rid, token_type_ids=None, bootstrap_room=None, grammar=None, multimodal_inputs=None,
                           dimensions=None, return_pooled_hidden_states=False, multi_item_delimiter_indices=None,
                           origin_input_ids=list(range(total)), output_ids=[], full_untruncated_fill_ids=None)


def _schedule_batch(spans, track) -> ScheduleBatch:
    """The ScheduleBatch of a Form B host's text EXTEND as prepare_for_extend leaves it (schedule_batch.py, prepare_for_extend: the lists from
    :3946, the tensors from :4205, the track block from :4241). The real dataclass with its defaults, plus the extend's state. The mamba extra buffer
    is on (Mistral's GDP state): the radix track tensors and their plain-list mirrors. No turn anchor. ``spans`` = ((prefix, extend), ...)."""
    reqs = [_req(f"r{i}", p + n) for i, (p, n) in enumerate(spans)]
    sb = ScheduleBatch(reqs=reqs)
    T = sum(n for _, n in spans)
    ends = [p + n for p, n in spans]
    sb.forward_mode = fbi.ForwardMode.EXTEND
    sb.input_ids = torch.arange(T, dtype=torch.int64)
    sb.req_pool_indices = torch.arange(3, 3 + len(spans), dtype=torch.int64)
    sb.req_pool_indices_cpu = torch.arange(3, 3 + len(spans), dtype=torch.int64)
    sb.seq_lens = torch.tensor(ends, dtype=torch.int64)
    sb.seq_lens_cpu = torch.tensor(ends, dtype=torch.int64)
    sb.orig_seq_lens = torch.tensor(ends, dtype=torch.int32)
    sb.out_cache_loc = torch.arange(1000, 1000 + T, dtype=torch.int64)
    sb.seq_lens_sum = sum(ends)
    sb.extend_lens = [n for _, n in spans]
    sb.prefix_lens = [p for p, _ in spans]
    sb.extend_logprob_start_lens = [n for _, n in spans]
    sb.extend_num_tokens = T
    sb.multimodal_inputs = [None] * len(spans)
    sb.mamba_track_indices = torch.arange(20, 20 + len(spans), dtype=torch.int64)
    sb.mamba_track_mask = torch.tensor(list(track))
    sb.mamba_track_seqlens = torch.tensor(ends, dtype=torch.int64)
    sb.mamba_track_mask_cpu = list(track)
    sb.mamba_track_seqlens_cpu = list(ends)
    sb.spec_algorithm = SpeculativeAlgorithm.EAGLE            # the MTP drafter rides EAGLE's v2 worker
    sb.capture_hidden_mode = fbi.CaptureHiddenMode.FULL      # eagle_worker_v2: the target extend captures FULL for the draft prefill
    sb.sampling_info = SimpleNamespace(grammars=None)
    return sb


def _operating_batch(monkeypatch, *, cls=fbi.ForwardBatch, spans=((0, T_BOOT),), track=None):
    """The real ``init_new`` (forward_batch_info.py) on the operating ScheduleBatch. The padding mask is on (Form B seats: num_token_non_padded), and
    the streamed KV's persistent staging is on (kvs_end_lens, formhp-stagepersist-1103: default on under --formhp)."""
    from flliper.srt import formhp_kvstream as kvs

    monkeypatch.setattr(fbi, "enable_num_token_non_padded", lambda: True)
    monkeypatch.setattr(kvs, "wanted", lambda: True)
    monkeypatch.setattr(kvs, "persist_on", lambda: True)
    runner = SimpleNamespace(device="cpu", use_ngram_embedding=False, model_is_mrope=False,
                             server_args=SimpleNamespace(enable_lora=False, attention_backend="torch_native"))
    sb = _schedule_batch(spans, track if track is not None else (True,) * len(spans))
    return cls.init_new(sb, runner)


def _set_names(fb) -> typing.Set[str]:
    return {n for ns in pfo.fields_census(fb).values() for n in ns}


def _val(x):
    if isinstance(x, torch.Tensor):
        return x.reshape(-1).tolist() if x.dim() else int(x)
    return x


def _rewritten(c, name, *, n, prefix):
    """The rewrite rule of a one-request child of ``n`` rows at ``prefix`` (the batch the scheduler builds at that chunk)."""
    want = {"seq_lens": [prefix + n], "seq_lens_cpu": [prefix + n], "seq_lens_sum": prefix + n, "orig_seq_lens": [prefix + n],
            "extend_num_tokens": n, "extend_seq_lens": [n], "extend_seq_lens_cpu": [n], "extend_prefix_lens": [prefix],
            "extend_prefix_lens_cpu": [prefix], "extend_start_loc": [0], "extend_logprob_start_lens_cpu": [n],
            "num_token_non_padded": n, "num_token_non_padded_cpu": n, "forward_metadata_ready": False,
            "forward_metadata_planned_bs": None, "forward_metadata_planned_num_tokens": None, "forward_metadata_replan_equivalent": False}
    if name in want:
        assert _val(getattr(c, name)) == want[name], (name, _val(getattr(c, name)), want[name])
        return True
    return False


def test_the_operating_extend_is_cut_and_every_set_field_lands_by_its_class(monkeypatch):
    fb = _operating_batch(monkeypatch)
    sets = _set_names(fb)
    # what the operating batch carries (the device named the first of them; reqs / kvs_end_lens / the mirrors came after it in declaration order)
    assert {"mamba_track_mask_cpu", "mamba_track_seqlens_cpu", "reqs", "rids", "kvs_end_lens", "capture_hidden_mode", "spec_algorithm",
            "mamba_track_mask", "num_token_non_padded"} <= sets, sets
    census = pfo.fields_census(fb)
    assert not census.get("refused") and not census.get("unknown") and not census.get("dynamic"), census
    assert pfo.batch_refusal(fb) is None                  # RED on 7eb1a1e675 .. a7187528ce: "field:mamba_track_mask_cpu" (the device)
    a, b = pfo.build_children(fb, M_CUT, track_chunk=TRACK_CHUNK)
    carriers = []
    for i, (c, lo, hi) in enumerate(((a, 0, M_CUT), (b, M_CUT, T_BOOT))):
        for name in sorted(sets):
            k = pfo.field_class(name)
            v, pv = getattr(c, name), getattr(fb, name)
            if k == "token":
                assert torch.equal(v, pv[..., lo:hi] if name == "positions" else pv[lo:hi]), name
            elif k == "copied":
                assert v is pv, name                      # the identical object (one request: the same for both chunks)
            elif k == "parent_only":
                assert v is None, name
            elif k == "rewritten":
                if name.startswith("mamba_track_"):
                    continue                              # below: exactly one child carries the track
                assert _rewritten(c, name, n=hi - lo, prefix=lo), name
            else:
                pytest.fail(f"the operating batch sets {name} of class {k}")
        if c.mamba_track_mask is not None:
            carriers.append(i)
            assert c.mamba_track_mask_cpu == _val(c.mamba_track_mask) == [True]
            assert c.mamba_track_seqlens_cpu == _val(c.mamba_track_seqlens)
            assert c.mamba_track_indices is fb.mamba_track_indices or _val(c.mamba_track_indices) == _val(fb.mamba_track_indices)
        else:
            assert c.mamba_track_mask_cpu is None and c.mamba_track_seqlens_cpu is None and c.mamba_track_indices is None
    assert carriers == [1]                                # the tracked boundary (8192) lies in range B
    assert fb.mamba_track_mask_cpu == [True] and fb.mamba_track_seqlens_cpu == [T_BOOT]   # the parent is untouched


def test_mutant_without_the_mirror_the_operating_extend_is_refused_with_the_device_reason(monkeypatch):
    fb = _operating_batch(monkeypatch)
    monkeypatch.setattr(pfo, "_REWRITTEN", tuple(n for n in pfo._REWRITTEN if n != "mamba_track_mask_cpu"))
    monkeypatch.setattr(pfo, "_PASSING", pfo._PASSING - {"mamba_track_mask_cpu"})
    assert pfo.batch_refusal(fb) == "field:mamba_track_mask_cpu"     # the device line


def test_the_operating_multi_request_extend_is_cut_inside_its_first_request(monkeypatch):
    """A chunk that carries the rest of one prompt and the head of the next one (formhp-latte-1029)."""
    fb = _operating_batch(monkeypatch, spans=((2048, 4992), (0, 3200)), track=(True, True))   # 8192 rows, track ends on the 64-grid
    census = pfo.fields_census(fb)
    assert not census.get("refused") and not census.get("unknown") and not census.get("dynamic"), census
    assert pfo.multi_refusal(fb) is None
    a, b = pfo.build_children_multi(fb, 2496, track_chunk=TRACK_CHUNK)   # on the chunk grid (track_grid)
    for name in pfo._PER_REQ_A:
        pv = getattr(fb, name, None)
        if pv is None:
            continue
        av = getattr(a, name)
        if pfo.field_class(name) == "rewritten":          # orig_seq_lens: r0's entry, rewritten to A's end
            assert _val(av) == [2048 + 2496], name
        else:                                             # A carries r0's entry, B the parent's
            assert (_val(av) == _val(pv)[:1]) if not isinstance(pv, list) else (av == pv[:1]), name
            assert getattr(b, name) is pv or _val(getattr(b, name)) == _val(pv), name
    assert a.extend_seq_lens_cpu == [2496] and b.extend_seq_lens_cpu == [2496, 3200]
    assert _val(a.req_pool_indices_cpu) == _val(a.req_pool_indices) == [3] and _val(b.req_pool_indices_cpu) == _val(b.req_pool_indices) == [3, 4]
    assert torch.equal(a.input_ids, fb.input_ids[:2496]) and torch.equal(b.input_ids, fb.input_ids[2496:])
    for c in (a, b):                                      # the mirrors follow their tensors
        if c.mamba_track_mask is None:
            assert c.mamba_track_mask_cpu is None and c.mamba_track_seqlens_cpu is None
        else:
            assert c.mamba_track_mask_cpu == [bool(x) for x in _val(c.mamba_track_mask)]
            assert c.mamba_track_seqlens_cpu == _val(c.mamba_track_seqlens)


# 3. every copied field passes, every refused field is refused by its own name --------------------------------------------------------------
#: copied fields with a rule of their own: the mode / size of the cut, the logprob refusal, the host check's slot, the runner's slot operations
_COPIED_OWN_RULE = {"forward_mode", "batch_size", "return_logprob", "req_pool_indices", "mamba_cow_src_indices", "mamba_cow_dst_indices",
                    "mamba_clear_indices"}


@pytest.mark.parametrize("name", sorted(set(pfo._COPIED) - _COPIED_OWN_RULE))
def test_a_copied_field_reaches_both_children_unchanged(monkeypatch, name):
    fb = _operating_batch(monkeypatch)
    token = SimpleNamespace(sentinel=name)
    setattr(fb, name, token)
    assert pfo.batch_refusal(fb) is None
    a, b = pfo.build_children(fb, M_CUT, track_chunk=TRACK_CHUNK)
    assert getattr(a, name) is token and getattr(b, name) is token


def test_the_slot_operations_of_the_runner_never_reach_range_b(monkeypatch):
    fb = _operating_batch(monkeypatch)
    fb.mamba_cow_dst_indices = torch.tensor([5])
    a, b = pfo.build_children(fb, M_CUT, track_chunk=TRACK_CHUNK)
    assert a.mamba_cow_dst_indices is fb.mamba_cow_dst_indices and b.mamba_cow_dst_indices is None
    for name in ("mamba_cow_src_indices", "mamba_clear_indices"):
        fb2 = _operating_batch(monkeypatch)
        setattr(fb2, name, torch.tensor([5]))
        assert pfo.batch_refusal(fb2) == f"field:{name}"


@pytest.mark.parametrize("name", sorted(pfo._REFUSED))
def test_a_refused_field_set_on_the_operating_extend_is_refused_by_its_name(monkeypatch, name):
    monkeypatch.setenv("FLLIPER_FORMHP_PF_OVERLAP_LOGPROB", "0")                  # on, a pass that is asked for probabilities is cut like every other: test_formhp_pf_overlap_logprob_1225
    fb = _operating_batch(monkeypatch)
    setattr(fb, name, [SimpleNamespace(sentinel=name)])
    want = f"field:{name}"
    if name in ("top_logprobs_nums", "token_ids_logprobs", "extend_input_logprob_token_ids_gpu"):
        assert pfo.batch_refusal(fb) == want              # without return_logprob still refused by its name
        fb.return_logprob = True
        want = "logprob"                                  # with it, the logprob refusal comes first
    assert pfo.batch_refusal(fb) == want
    with pytest.raises(pfo.ForwardBatchSplitRefused, match=want):
        pfo.build_children(fb, M_CUT, track_chunk=TRACK_CHUNK)


def test_the_last_axis_and_parent_only_fields(monkeypatch):
    fb = _operating_batch(monkeypatch)
    fb.mrope_positions = torch.arange(3 * T_BOOT).reshape(3, T_BOOT)
    fb.mm_input_embeds = torch.zeros(T_BOOT, 4)
    a, b = pfo.build_children(fb, M_CUT, track_chunk=TRACK_CHUNK)
    assert torch.equal(a.mrope_positions, fb.mrope_positions[..., :M_CUT]) and torch.equal(b.mrope_positions, fb.mrope_positions[..., M_CUT:])
    assert a.mm_input_embeds is None and b.mm_input_embeds is None and fb.mm_input_embeds is not None


# 4. attributes outside the dataclass ------------------------------------------------------------------------------------------------------
def test_the_parents_per_forward_caches_stay_out_of_the_children(monkeypatch):
    fb = _operating_batch(monkeypatch)
    fb._qsa_lens_checked = [T_BOOT]                       # cached by COUNT: a child of 4096 rows would read 8192
    fb._formhp_kvs_meta = (("cpu", (T_BOOT,), (T_BOOT,)), torch.zeros(3))
    fb._attn_output = torch.zeros(T_BOOT, 4)
    assert pfo.batch_refusal(fb) is None
    a, b = pfo.build_children(fb, M_CUT, track_chunk=TRACK_CHUNK)
    for c in (a, b):
        for name in pfo._DYN_DROPPED:
            assert name not in vars(c), name
    assert fb._qsa_lens_checked == [T_BOOT]               # the parent keeps its own
    assert pfo.fields_census(fb)["dropped"] == ["_qsa_lens_checked", "_formhp_kvs_meta", "_attn_output"]


@pytest.mark.parametrize("name", sorted(pfo._DYN_REFUSED))
def test_an_attribute_of_another_path_is_refused_by_name(monkeypatch, name):
    fb = _operating_batch(monkeypatch)
    setattr(fb, name, object())
    assert pfo.batch_refusal(fb) == f"attr:{name}"


def test_an_unknown_attribute_is_carried_and_named(monkeypatch):
    fb = _operating_batch(monkeypatch)
    fb.zz_not_in_any_table = 3
    assert pfo.batch_refusal(fb) is None                  # carried as copy.copy always did ...
    assert pfo.fields_census(fb)["dynamic"] == ["zz_not_in_any_table"]   # ... and named on the FIELDS line


_ASSIGN = re.compile(r"\b(?:forward_batch|fb)\.([A-Za-z_][A-Za-z_0-9]*)\s*=(?!=)")
_SETATTR = re.compile(r"setattr\(\s*(?:forward_batch|fb)\s*,\s*[\"']([A-Za-z_][A-Za-z_0-9]*)[\"']")


def _scan_attrs(roots) -> typing.Set[str]:
    """The attribute names the source assigns on a forward batch (``forward_batch.X =`` / ``fb.X =`` / ``setattr(forward_batch, "X"``)."""
    out = set()
    for root in roots:
        for dirpath, _dirs, files in os.walk(root):
            for f in files:
                if not f.endswith(".py"):
                    continue
                with open(os.path.join(dirpath, f), encoding="utf-8", errors="replace") as fh:
                    src = fh.read()
                out.update(_ASSIGN.findall(src))
                out.update(_SETATTR.findall(src))
    return out


def _check_attrs(names) -> None:
    fields = {f.name for f in dataclasses.fields(fbi.ForwardBatch)}
    blind = sorted(n for n in names - fields if pfo.field_class(n) not in ("dropped", "refused"))
    assert not blind, f"attributes set on a forward batch outside its dataclass that the wavefront cut does not know: {blind}"


def test_every_attribute_the_tree_sets_on_a_forward_batch_is_classified(tmp_path):
    srt = os.path.dirname(pfo.__file__)
    names = _scan_attrs([srt])
    assert {"_formhp_kvs_meta", "_qsa_lens_checked", "hisparse_coordinator"} <= names   # the scan sees the known ones
    _check_attrs(names)
    # MUTANT: one new assignment in the tree fails the scan
    (tmp_path / "new_path.py").write_text("def f(forward_batch):\n    forward_batch.brand_new_attr = 1\n")
    with pytest.raises(AssertionError, match="brand_new_attr"):
        _check_attrs(_scan_attrs([srt, str(tmp_path)]))


# 5. the device line ----------------------------------------------------------------------------------------------------------------------
def test_the_fields_line_names_every_set_field_once_and_then_only_new_ones(monkeypatch, caplog):
    import logging

    fb = _operating_batch(monkeypatch)
    with caplog.at_level(logging.INFO, logger=pfo.logger.name):
        assert pfo.batch_refusal(fb) is None
    lines = [r.getMessage() for r in caplog.records if "FIELDS" in r.getMessage()]
    assert len(lines) == 1, lines
    line = lines[0]
    assert line.startswith("FORMHP-PFOVERLAP FIELDS first: token [input_ids out_cache_loc positions] | rewritten [")
    for name in ("mamba_track_mask_cpu", "mamba_track_seqlens_cpu", "reqs", "kvs_end_lens"):
        assert name in line, name
    assert "refused [" not in line and "unknown [" not in line and "unclassified ForwardBatch fields: none" in line
    assert pfo.note_fields(fb) is None                    # nothing new
    fb.pdflip_turn_tracks = [object()]                    # the PD form's turn anchor (1 of 128 rounds on the device)
    fb.zz_dyn = 1
    line2 = pfo.note_fields(fb)
    assert line2 == "FORMHP-PFOVERLAP FIELDS new: rewritten [pdflip_turn_tracks] | dynamic [zz_dyn]", line2      # cut since nemochonk-1222 (turn_refusal) ...
    assert pfo.batch_refusal(fb) == "field:pdflip_turn_tracks"                    # ... but only a descriptor that can be
