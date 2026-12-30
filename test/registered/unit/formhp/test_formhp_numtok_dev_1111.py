"""formhp-numtok-dev-1111: ``num_token_non_padded`` is built ON THE DEVICE (``torch.full`` fill kernel, no host tensor, no H2D copy)
so the C++ round engine's prep recording (formhp_record_reads.HostInputFence) accepts the prep stretch again -- the old
``torch.tensor(num_tokens).to(device)`` in ForwardBatch.init_new was a host input and killed the prep keys bs1/bs2
(``stage=full OFF by=key_dead``, boot 5bea29e637).

The builder returns a FRESH tensor on every call on purpose: ForwardBatch.prepare_mlp_sync_batch (the extend-idle conversion,
forward_batch_info.py:1393) and frozen_kv_mtp_utils.py:134 write ``num_token_non_padded`` in place, so a shared/cached buffer
would corrupt other batches -- there is deliberately NO module-level cache.

Pinned here:
  * the device builder passes the HostInputFence and yields a 0-dim int32 scalar on the target device;
  * the fence really refuses the old host form (control);
  * every call is a fresh tensor and an in-place write on one call's tensor leaves the next call's tensor untouched;
  * init_new calls the device builder and no longer builds the scalar through ``torch.tensor(num_tokens ...)``;
  * the known in-place writers are still there (the reason for no sharing) and the module keeps no cache.
"""

from __future__ import annotations

import inspect

import pytest

torch = pytest.importorskip("torch")

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=30, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from flliper.srt.model_executor import forward_batch_info as fbi  # noqa: E402
from flliper.srt.speculative import formhp_record_reads as rrd  # noqa: E402
from flliper.srt.speculative.formhp_round_record import RecordUnsupported  # noqa: E402


def test_fence_accepts_device_built_scalar():
    with rrd.HostInputFence("meta"):
        t = fbi.num_token_non_padded_device(7, "meta")
    assert t.dtype == torch.int32
    assert t.dim() == 0
    assert t.device.type == "meta"


def test_fence_refuses_the_old_host_form():
    with rrd.HostInputFence("meta"):
        with pytest.raises(RecordUnsupported):
            torch.tensor(7, dtype=torch.int32).to("meta", non_blocking=True)


def test_each_call_is_fresh_and_correct():
    a = fbi.num_token_non_padded_device(7, "cpu")
    b = fbi.num_token_non_padded_device(7, "cpu")
    assert a is not b
    assert int(a) == 7
    a.fill_(3)
    assert int(b) == 7              # writing a in place does not touch b: no shared buffer behind the calls
    assert a.dtype == torch.int32
    assert a.dim() == 0


def test_init_new_uses_the_device_builder():
    src = inspect.getsource(fbi.ForwardBatch.init_new)
    assert "num_token_non_padded_device(" in src
    assert "torch.tensor(num_tokens" not in src


def test_known_inplace_writers_exist_so_no_sharing():
    src = inspect.getsource(fbi)
    assert "self.num_token_non_padded.fill_(" in src          # prepare_mlp_sync_batch still writes the scalar in place
    assert not hasattr(fbi, "_NTNP_CACHE")                    # and the module keeps no shared buffer for it
