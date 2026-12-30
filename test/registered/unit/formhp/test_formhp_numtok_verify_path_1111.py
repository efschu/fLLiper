"""formhp-numtok-verify-path-1111: the TARGET_VERIFY stretch around ``ForwardBatch.init_new`` passes the
``formhp_record_reads.HostInputFence``, and the DFlash verify plumbing keeps its prep key shape-pinned.

Three things are pinned here (companion to test_formhp_numtok_dev_1111.py, which covers the builder itself):

(a) ``_dff_key`` in speculative/dflash_worker_v2.py starts with ``(bs, int(self.block_size), ...)`` and the
    verify input is sliced out of ``_draft_block_tokens_buf`` (shape ``(cap, block_size)``), so the number of
    verify elements per round is fixed at bs * block_size by the key + the buffer -- the prep key cannot see a
    different element count than the recorded stretch writes. Checked on the file TEXT (open + regex), the
    worker module itself stays un-imported (heavy).

(b) the WHOLE TARGET_VERIFY path through ``ForwardBatch.init_new`` runs under an ACTIVE HostInputFence("meta")
    without a refusal, and leaves ``num_token_non_padded`` a 0-dim int32 scalar on the target device.
    PATH CHOSEN: the REAL CPU RUN, not the AST-scan fallback. A probe (venv python 3.12, CPU, device "meta")
    ran init_new end to end in ~1 s after import with a SimpleNamespace-style fake batch/runner and no fence
    refusal, so the fallback (ast walk over init_new + DFlashVerifyInput.prepare_for_verify with an allowlist
    of host->device sites) is not needed and was not added. The fake mirrors what a real verify batch carries:
    forward_mode TARGET_VERIFY, meta tensors for input_ids/seq_lens/req_pool_indices/out_cache_loc, a CPU
    seq_lens_cpu mirror, spec_info with ``positions`` (that is how DFlashVerifyInput arrives; it also keeps
    init_new on its decode-like positions branch ``clamp_position`` instead of the extend branch, which a
    TARGET_VERIFY round never takes), sampling_info None, empty batch size bs=2 with 6 input tokens.

Also pinned: inside ``init_new`` the assignment ``ret.num_token_non_padded =`` happens EXACTLY once, at the
``num_token_non_padded_device`` call -- the device builder is the single writer on this path.
"""

from __future__ import annotations

import inspect
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.model_executor import forward_batch_info as fbi  # noqa: E402
from flliper.srt.speculative import formhp_record_reads as rrd  # noqa: E402


def _worker_src() -> str:
    """Text of speculative/dflash_worker_v2.py without importing it: resolve next to forward_batch_info."""
    p = Path(fbi.__file__).resolve().parent.parent / "speculative" / "dflash_worker_v2.py"
    assert p.is_file(), f"worker source not found at {p}"
    return p.read_text()


def test_dff_key_pins_bs_and_block_size_in_order():
    src = _worker_src()
    # The prep key must open with bs first, block_size second: the recorded verify input has bs * block_size
    # elements, so a key that omitted either could collide across shapes.
    m = re.search(
        r"_dff_key\s*=\s*\(\s*bs\s*,\s*int\(self\.block_size\)\s*,", src
    )
    assert m is not None, "_dff_key no longer opens with (bs, int(self.block_size), ...)"


def test_verify_input_sliced_from_draft_block_buf():
    src = _worker_src()
    # The verify input of every round is the row-slice of the stable draft-block buffer ...
    assert "draft_tokens = self._draft_block_tokens_buf[:bs]" in src
    # ... and that buffer is allocated (cap, block_size) by _ensure_draft_block_buffers, so the slice holds
    # exactly bs * block_size elements -- the same bs and block_size the _dff_key above pins.
    body = re.search(
        r"def _ensure_draft_block_buffers\(self, bs: int\) -> None:(.*?)\n    def ",
        src,
        re.S,
    )
    assert body is not None, "_ensure_draft_block_buffers not found in the worker"
    assert re.search(
        r"self\._draft_block_tokens_buf\s*=\s*torch\.empty\(\s*\(new_cap,\s*block_size\)",
        body.group(1),
    ), "_draft_block_tokens_buf no longer shaped (cap, block_size)"


def test_init_new_verify_path_passes_host_input_fence(monkeypatch):
    monkeypatch.setattr(fbi, "enable_num_token_non_padded", lambda: True)

    class FakeBatch:
        # Only the attributes init_new actually reads on the TARGET_VERIFY stretch are set for real;
        # everything else it touches resolves to None through __getattr__, matching an idle optional field.
        def __init__(self):
            self.forward_mode = fbi.ForwardMode.TARGET_VERIFY
            self.input_ids = torch.zeros((6,), dtype=torch.int64, device="meta")
            self.seq_lens = torch.full((2,), 5, dtype=torch.int32, device="meta")
            self.seq_lens_cpu = torch.full((2,), 5, dtype=torch.int32)
            self.req_pool_indices = torch.zeros((2,), dtype=torch.int32, device="meta")
            self.out_cache_loc = torch.zeros((6,), dtype=torch.int64, device="meta")
            self.seq_lens_sum = None
            self.sampling_info = None
            self.spec_info = SimpleNamespace(
                positions=torch.zeros((2,), dtype=torch.int64, device="meta")
            )
            self.reqs = [
                SimpleNamespace(lora_id=None, rid="r0", token_type_ids=None)
            ]

        def __getattr__(self, name):
            return None

    class FakeRunner:
        device = "meta"
        use_ngram_embedding = False
        model_is_mrope = False
        server_args = SimpleNamespace(enable_lora=False)

    batch = FakeBatch()
    with rrd.HostInputFence("meta") as fence:
        ret = fbi.ForwardBatch.init_new(batch, FakeRunner())

    assert fence.refused is None
    assert ret.forward_mode == fbi.ForwardMode.TARGET_VERIFY
    t = ret.num_token_non_padded
    assert t is not None
    assert t.dtype == torch.int32
    assert t.dim() == 0
    assert t.device.type == "meta"
    assert ret.num_token_non_padded_cpu == 6


def test_num_token_non_padded_assigned_once_in_init_new():
    src = inspect.getsource(fbi.ForwardBatch.init_new)
    # Exactly one writer on this path: the device builder call. (num_token_non_padded_cpu is a plain int
    # mirror; its assignment line does not match the pattern below.)
    hits = re.findall(r"ret\.num_token_non_padded\s*=", src)
    assert len(hits) == 1, f"expected one writer, found {len(hits)}"
    assert "num_token_non_padded_device(" in src
