# SPDX-License-Identifier: Apache-2.0
"""desk/formhp-wna8-1031 (AWQ transient): the batched rows -> Marlin repack of a cold wave transposes its experts in bounded
sub-batches (``FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB``, default 8) straight into ONE preallocated output instead of one GPTQ-layout
copy of the whole wave (32 experts of AWQ g32: 52 MiB for w13 next to the wave's Marlin output).

Pinned on CPU (the numpy reference layout = ``gptq_marlin_repack``'s contract, via ``out=`` like the card): sub-batches of one
expert, of two, and the one-launch form give the per-expert reference's bytes for every descriptor Marlin computes; the largest
transposed copy is one sub-batch; and the prefill tier hook of the AWQ descriptor still prices exactly the Marlin chain (the
converter's copy is not a tier-call buffer). Plain pytest, never -n.
"""

from __future__ import annotations

import importlib.util
import os

import pytest
import torch

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.expfmt.kernel_impl import marlin_grouped as mg  # noqa: E402
from flliper.srt.expfmt.kernel_impl import marlin_grouped_batch as mgb  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "_grpconv_1031", os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_formhp_grpconv_1031.py"))
G = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(G)


@pytest.mark.parametrize("sub_mb", ["0", "0.0001", "0.06"])
@pytest.mark.parametrize("d", G.DESCS, ids=G.IDS)
def test_sub_batched_repack_gives_the_reference_bytes(d, sub_mb, monkeypatch):
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB", sub_mb)
    ex = G._experts(d, n=5, seed=11)
    gu, dn = G._rows(d, ex)
    G._same_block(mgb.rows_to_marlin(d, gu, dn, torch.bfloat16), mg.native_to_marlin(d, ex, torch.bfloat16))


def test_largest_copy_is_one_sub_batch(monkeypatch):
    d = G.DESCS[0]  # cyankiwi AWQ int-zp g32
    ex = G._experts(d, n=6, seed=5)
    gu, dn = G._rows(d, ex)
    seen = []
    real = mgb._ref_repack

    def spy(src, perm, size_k, size_n, b, out=None):
        seen.append((int(src.numel()) * 4, out is not None))
        return real(src, perm, size_k, size_n, b, out=out)

    monkeypatch.setattr(mgb, "_ref_repack", spy)
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB", "0")
    mgb.rows_to_marlin(d, gu, dn, torch.bfloat16)
    whole = max(s for s, _ in seen)
    seen.clear()
    one = whole // 6  # one expert's w13 copy
    monkeypatch.setenv("FLLIPER_FORMHP_GRPCONV_REPACK_SUB_MB", str(2 * one / 2**20))
    mgb.rows_to_marlin(d, gu, dn, torch.bfloat16)
    assert all(o for _s, o in seen), "every launch writes into the preallocated output"
    assert max(s for s, _ in seen) <= 2 * one < whole


def test_awq_prefill_tier_hook_is_still_the_marlin_chain():
    from flliper.srt.expfmt.entry import marlin_tier_transient_bytes
    from flliper.srt.expfmt.formats import grouped as GR

    fmt = GR.make_entry(G.DESCS[0])  # cyankiwi AWQ int-zp g32, no act_order
    for rows in (1, 1067, 2624, 10752):
        assert fmt.prefill_tier_transient_bytes(rows, 2560, 640, 10) == marlin_tier_transient_bytes(rows, 2560, 640, 10)
