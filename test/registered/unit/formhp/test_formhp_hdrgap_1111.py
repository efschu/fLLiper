"""formhp-hdrgap-1111 (A3, review R3 Expertentausch): the mailbox row is ``[header _HDR_BYTES | payload]``; ``codec.offsets`` are PAYLOAD-relative.

Three readers / writers sat 64 bytes off the pack side (``_byte_cols(codec, rows, base=_HDR_BYTES, f)``):
  * ``mailbox_word_cols`` (the gate + the DOWN-GATE-DIAG) read the gs words at ``offset`` instead of ``_HDR_BYTES + offset``;
  * ``_gs_words_crc`` (the put-time crc, P3) the same;
  * the Put-Verify repair packed into the WHOLE row (``codec.pack(.., dst[i])``): the payload landed 64 B early over the header = a torn row.
Pack -> the gate reads the SOURCE values; a repaired row is byte-identical to a clean put.
"""
from __future__ import annotations

import zlib

import numpy as np
import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.test.ci.ci_register import register_cpu_ci

import test_formhp_nanscale_1029 as nz

register_cpu_ci(__file__)

H = sc._HDR_BYTES


def _codec_mb(slots=8, seats=4):
    codec = sc.MarlinPayloadCodec.from_block(nz._block(1))
    need = sc.SwapMailbox.bytes_needed(codec, slots, seats)
    return codec, sc.SwapMailbox(torch.zeros(need, dtype=torch.uint8), codec, slots, seats)


def _converted(n=4, seed=9):
    mv = sc.ExpertLayoutMover("cpu", mode="gpu")
    fields, exact = mv.cpu_to_marlin_stacked(nz._ggml_experts(n, seed))
    return {f: t.contiguous().clone() for f, t in fields.items()}, exact.contiguous().clone()


def _put(mb, fields, exact, n=4):
    mb.put_fields_run(1, sc.DOWN, 0, 11, [28] * n, [488, 294, 100, 200][:n], fields, exact)


def _src_words(fields, i, f):
    return fields[f][i].reshape(-1).to(torch.float32).numpy()


def test_pack_then_the_gate_reads_the_source_words(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    _put(mb, fields, exact)
    cols = sc.mailbox_word_cols(mb.codec, mb.rows(1, sc.DOWN, 0, 4))
    assert set(cols) == {"gs13", "gs2"}
    for f in ("gs13", "gs2"):
        for i in range(4):
            got = cols[f][i]
            assert np.all(np.isfinite(got)) and np.all(got != 0)
            np.testing.assert_array_equal(got, _src_words(fields, i, f))      # the SOURCE values, not 64 B of the field before them
    sc.mailbox_rows_scale_gate(mb.codec, mb.rows(1, sc.DOWN, 0, 4), [f"layer=28 expert={e}" for e in (488, 294, 100, 200)], "DOWN mailbox")


def test_the_gate_ignores_the_64_bytes_before_the_words(monkeypatch):
    """The old reader sat 64 B early: garbage / NaN in the bytes BEFORE the gs words (the tail of the previous field) tripped the gate."""
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    _put(mb, fields, exact)
    rows = mb.rows(1, sc.DOWN, 0, 4)
    off, _nb = codec.offsets["gs13"]                                         # gs2 follows gs13 directly: its 64 B before are gs13 itself
    rows[:, H + off - 64:H + off] = 0xFF                                      # NaN words in the 64 B before the first gs word
    sc.mailbox_rows_scale_gate(mb.codec, rows, [f"layer=28 expert={e}" for e in (488, 294, 100, 200)], "DOWN mailbox")


def test_a_zero_in_the_payload_gs_words_is_found_at_the_header_offset():
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    _put(mb, fields, exact)
    rows = mb.rows(1, sc.DOWN, 0, 4)
    off, nb = codec.offsets["gs2"]
    rows[2, H + off:H + off + nb] = 0
    with pytest.raises((sc.ScaleNonfiniteError, sc.ZeroGlobalsError), match="expert=100 gs2"):
        sc.mailbox_rows_scale_gate(mb.codec, rows, [f"layer=28 expert={e}" for e in (488, 294, 100, 200)], "DOWN mailbox")


def test_put_crc_covers_the_gs_words_at_the_header_offset(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    codec, mb = _codec_mb()
    fields, exact = _converted(4)
    _put(mb, fields, exact)
    row = mb.rows(1, sc.DOWN, 0, 1)[0]
    want = 0
    for f in ("gs13", "gs2"):
        want = zlib.crc32(fields[f][0].contiguous().view(torch.uint8).numpy().tobytes(), want)
    assert sc._gs_words_crc(codec, row) == want                               # the crc of the SOURCE words
    # a change of ONE gs byte flips it; a change 64 B before the words does not (that is the previous field's tail)
    off, _ = codec.offsets["gs13"]
    before = sc._gs_words_crc(codec, row)
    row[H + off - 1] ^= 0xFF
    assert sc._gs_words_crc(codec, row) == before
    row[H + off] ^= 0xFF
    assert sc._gs_words_crc(codec, row) != before


def test_repaired_row_is_byte_identical_to_a_clean_put(monkeypatch):
    monkeypatch.delenv("FLLIPER_FORMHP_SWAP_PUT_VERIFY", raising=False)
    sc.put_verify_reset()
    codec, clean = _codec_mb()
    fields, exact = _converted(4)
    _put(clean, fields, exact)
    ref = clean.rows(1, sc.DOWN, 0, 4).clone()
    codec2, mb = _codec_mb()
    real = sc.pack_fields_rows

    def faulty(codec_, fields_, exact_, rows, *a, **k):
        real(codec_, fields_, exact_, rows, *a, **k)
        for f in ("gs13", "gs2"):
            off, nb = codec_.offsets[f]
            rows[1, H + off:H + off + nb] = 0                                 # the device copy fault on row 1

    monkeypatch.setattr(sc, "pack_fields_rows", faulty)
    _put(mb, fields, exact)
    assert sc._PUT_VERIFY["repaired"] >= 1 and sc._PUT_VERIFY["still_bad"] == 0, sc._PUT_VERIFY
    got = mb.rows(1, sc.DOWN, 0, 4)
    # the repair wrote the PAYLOAD bytes [H, H+nbytes) and nothing in the header: row 1 == the clean row, header bytes untouched
    assert torch.equal(got[:, H:H + codec.nbytes], ref[:, H:H + codec.nbytes])
    assert torch.equal(got[:, :16], ref[:, :16]) and torch.equal(got[:, 32:H], ref[:, 32:H])   # bytes 16..31 = the writer mark (pid, ns)
