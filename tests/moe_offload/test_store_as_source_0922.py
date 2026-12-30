"""the shared store is SOURCE, not just target.

The trigger is a finding on disk I/O (22.09.).
The code graph confirmed it -- `write_rows` had exactly one caller
and no counterpart.
"""
import inspect

import pytest
import torch

from flliper.srt.layers.moe import expert_offload as eo
from flliper.srt.layers.moe import expert_store as es


def test_fill_rows_fetches_the_rows():
    store = torch.arange(12, dtype=torch.float32).reshape(4, 3)
    dst = torch.zeros(2, 3)
    g = es.fill_rows(store, dst, {0: 3, 1: 1})
    assert g == {0: 3, 1: 1}
    assert torch.equal(dst[0], store[3])
    assert torch.equal(dst[1], store[1])


def test_row_without_evidence_is_not_read():
    # A fresh store file is zeroed, and zeroed weights look like
    # like weights. Only the sentinel distinguishes them.
    store = torch.ones(4, 3)
    dst = torch.zeros(2, 3)
    g = es.fill_rows(store, dst, {0: 3, 1: 1}, valid=[1])
    assert g == {1: 1}
    assert torch.equal(dst[0], torch.zeros(3)), "row 3 had no evidence"
    assert torch.equal(dst[1], torch.ones(3))


def test_row_outside_file_is_named():
    with pytest.raises(RuntimeError, match="#109"):
        es.fill_rows(torch.zeros(2, 3), torch.zeros(1, 3), {0: 7})


def test_fill_rows_is_counterpart_of_write_rows():
    # Writing and reading must mean the same mapping, otherwise the
    # Store moved after a boot pair (#94 on the read side).
    store = torch.zeros(5, 3)
    src = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    rows = {0: 4, 1: 2}
    es.write_rows(store, src, [0, 1], 0, True, rows=rows)
    back = torch.zeros(2, 3)
    es.fill_rows(store, back, rows)
    assert torch.equal(back, src)


def test_presplit_calls_adoption_branch():
    src = inspect.getsource(eo.presplit_expert_offload_after_repack)
    assert "_fill_experts_from_store" in src, (
        "the presplit fetches nothing from the store -- then D reads the shards "
        "next from disk, as measured in w52"
    )
    # AND BEFORE write_rows / before copying into the GPU buffer: `t` must
    # filled, BEFORE the resident rows from it to the card
    # go, otherwise the buffer carries randomness.
    i_fill = src.index("_fill_experts_from_store")
    i_write = src.index("_es.write_rows(")
    i_buf = src.rindex("buf[:R].copy_")
    assert i_fill < i_write, "filled only after writing"
    assert i_fill < i_buf, "filled only after copying to the card"


def test_adoption_branch_runs_only_under_placeholders():
    src = inspect.getsource(eo.presplit_expert_offload_after_repack)
    i = src.index("_fill_experts_from_store")
    before_text = src[max(0, i - 400):i]
    assert "weights_are_placeholder" in before_text, (
        "without this guard, even a normally loaded rank would its "
        "overwrite real bytes with store rows"
    )


def test_without_map_all_reported_missing(monkeypatch):
    monkeypatch.setattr(es, "expert_map", lambda: None)
    g, f = eo._fill_experts_from_store(
        torch.zeros(2, 3), torch.zeros(4, 3), "/nx", "L0", "w", 0, 4, True
    )
    assert (g, f) == (0, 4), "without a card, nothing may count as filled"


# --- THE ORDER that was wrong ------------------------------


def test_placeholder_guard_is_before_the_loader():
    """`process_weights_after_loading` runs INSIDE
    `loader.load_model`. If `arm_placeholder` only becomes true at "Load weight end",
    the state during the presplit is False -- then neither the
    store write guard nor the store read path applies.
    """
    import inspect

    from flliper.srt.model_executor import model_runner as mr

    src = inspect.getsource(mr.ModelRunner.load_model)
    i_arm = src.index("arm_placeholder")
    i_load = src.index("self.loader.load_model(")
    assert i_arm < i_load, (
        "arm_placeholder is behind the loader -- the presplit sees the "
        "placeholder state then not"
    )
    # and the condition must check the load_format, not only the flag
    before_text = src[max(0, i_arm - 400):i_arm]
    assert "dummy" in before_text and "load_format" in before_text
