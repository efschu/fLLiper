"""formhp-downpack-1111: the DOWN mailbox put-seam read-back / repair (the PACK_OR_COPY verdict of DOWN-GATE-DIAG).

A transient pack/copy fault that zeroes a mailbox row's gs13/gs2 words is repaired from the proven-finite converted fields right
after the put; a bad SOURCE word is left to the conversion gate (counted src_bad). The mutant (switch off) leaves the zero in place.
"""
from __future__ import annotations

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(__file__)


def _codec_mb(slots=8, seats=4):
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, slots, seats)
    mb = sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, slots, seats)
    return codec, mb


def _converted(n=4, seed=9):
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    fields, exact = mv.cpu_to_marlin_stacked(nz._ggml_experts(n, seed))
    return {f: t.contiguous().clone() for f, t in fields.items()}, exact.contiguous().clone()


def _zero_gs(codec, rows, i):
    for f in ("gs13", "gs2"):
        off, nb = codec.offsets[f]
        rows[i, sc._HDR_BYTES + off:sc._HDR_BYTES + off + nb] = 0


def _gs(mb, seat, k):
    cols = sc.mailbox_word_cols(mb.codec, mb.rows(seat, sc.DOWN, k, 1))
    return {f: float(cols[f].reshape(-1)[0]) for f in ("gs13", "gs2") if f in cols}


def _put(mb, fields, exact, n=4):
    mb.put_fields_run(1, sc.DOWN, 0, 11, [28] * n, [488, 294, 100, 200][:n], fields, exact)


def test_switch_default_on(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    assert sc.put_verify_on() is True
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", "0")
    assert sc.put_verify_on() is False


def test_clean_put_counts_verified_no_repair(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    sc.put_verify_reset()
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    _put(mb, fields, exact)
    assert sc._PUT_VERIFY["verified"] == 4
    assert sc._PUT_VERIFY["repaired"] == 0
    for k in range(4):
        w = _gs(mb, 1, k)
        assert all(np.isfinite(v) and v != 0 for v in w.values())


def test_transient_pack_fault_is_repaired(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    sc.put_verify_reset()
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    real = sc.pack_fields_rows

    def faulty(codec_, fields_, exact_, rows, *a, **k):
        real(codec_, fields_, exact_, rows, *a, **k)
        _zero_gs(codec_, rows, 1)                     # the device copy fault: row 1's gs words land zero

    monkeypatch.setattr(sc, "pack_fields_rows", faulty)
    _put(mb, fields, exact)
    assert sc._PUT_VERIFY["repaired"] >= 1, sc._PUT_VERIFY
    assert sc._PUT_VERIFY["still_bad"] == 0, sc._PUT_VERIFY
    w = _gs(mb, 1, 1)
    assert all(np.isfinite(v) and v != 0 for v in w.values()), w   # row 1 restored from the converted fields
    sc.mailbox_rows_scale_gate(mb.codec, mb.rows(1, sc.DOWN, 0, 4),
                               [f"layer=28 expert={e}" for e in (488, 294, 100, 200)], "DOWN mailbox")


def test_mutant_switch_off_leaves_the_zero(monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", "0")
    sc.put_verify_reset()
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    real = sc.pack_fields_rows

    def faulty(codec_, fields_, exact_, rows, *a, **k):
        real(codec_, fields_, exact_, rows, *a, **k)
        _zero_gs(codec_, rows, 1)

    monkeypatch.setattr(sc, "pack_fields_rows", faulty)
    _put(mb, fields, exact)
    assert sc._PUT_VERIFY["repaired"] == 0
    w = _gs(mb, 1, 1)
    assert w["gs13"] == 0 and w["gs2"] == 0           # the zero stays: the commit-entry gate would drop the job
    with pytest.raises(sc.ScaleNonfiniteError):
        sc.mailbox_rows_scale_gate(mb.codec, mb.rows(1, sc.DOWN, 1, 1), ["layer=28 expert=294"], "DOWN mailbox")


def test_bad_source_word_is_not_repaired(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    sc.put_verify_reset()
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    fields["gs13"][1] = 0                             # the SOURCE itself is bad: the conversion gate's case, not the put's
    real = sc.pack_fields_rows

    def faulty(codec_, fields_, exact_, rows, *a, **k):
        real(codec_, fields_, exact_, rows, *a, **k)

    monkeypatch.setattr(sc, "pack_fields_rows", faulty)
    _put(mb, fields, exact)
    assert sc._PUT_VERIFY["src_bad"] >= 1, sc._PUT_VERIFY
    assert sc._PUT_VERIFY["repaired"] == 0