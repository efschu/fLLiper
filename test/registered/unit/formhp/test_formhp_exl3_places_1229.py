# SPDX-License-Identifier: Apache-2.0
"""exl3_dense.expert_tensor_index: where the experts of an EXL3 checkpoint lie in its files is read out of the files' headers once, for all layers, and by nobody beside an answer. The checkpoint, the reader and the audit are
real (test_formhp_exl3_onematrix_1222, test_formhp_live_audit_exl3_1228)."""

from __future__ import annotations

import gc
import os

import pytest
import test_formhp_exl3_onematrix_1222 as X
import test_formhp_live_audit_exl3_1228 as A
from test_formhp_exl3_onematrix_1222 import ckpt  # noqa: F401
from test_formhp_live_audit_exl3_1228 import _clean  # noqa: F401

from flliper.srt.expfmt import entry
from flliper.srt.layers.moe import formhp_v100_experts_exl3 as XE
from flliper.srt.model_loader import exl3_dense as XD
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@pytest.fixture
def heads(monkeypatch):
    """The files whose headers have been read, one entry a reading; nobody in this process knows any place yet."""
    monkeypatch.setattr(XE, "_INDEX", {})
    gc.collect()
    said, real = [], XD._read_header
    monkeypatch.setattr(XD, "_read_header", lambda path: (said.append(os.path.basename(path)), real(path))[1])
    return said


def test_all_layers_are_read_at_once_and_everybody_has_the_same(ckpt, heads):  # noqa: F811
    d, _raw = ckpt
    whole = XD.expert_tensor_index(d)
    n = len(heads)
    assert n and {k[0] for k in whole} == {0, 1} and len(whole) == 2 * X.E * 2 * 3
    parts = [XD.expert_tensor_index(d, [l]) for l in (0, 1)]
    assert all({k[0] for k in p} == {l} for l, p in enumerate(parts)) and {**parts[0], **parts[1]} == whole
    assert XD.expert_tensor_index(d) is whole and len(heads) == n
    assert not XD.expert_tensor_index(d, kind="mtp") and len(heads) == 2 * n             # (another kind is another list)
    del whole
    assert XD.expert_tensor_index(d, [1]) == parts[1] and len(heads) == 3 * n            # (nobody held it: it takes no room for whoever has loaded his experts)


def test_an_expert_out_of_the_file_reads_the_headers_once(ckpt, heads):  # noqa: F811
    """... and not once a layer: whoever took one layer after the other had read all of them for each."""
    d, _raw = ckpt
    X._boot(d)
    XD.expert_bits(d)
    heads.clear()
    for l in (0, 1, 0, 1):
        for e in range(X.E):
            XE.expert_record(d, l, e, X.H, X.I)
    assert sorted(heads) == sorted(set(heads)) and heads


def test_a_card_that_computes_a_stage_reads_the_headers_once(ckpt, heads):  # noqa: F811
    """It asks for the layers of its stage at the start and for others when an expert of them has to be mended."""
    from flliper.srt.formhp_pd_room import Checkpoint

    d, raw = ckpt
    X._boot(d)
    c = Checkpoint(d, [1])
    n = len(heads)
    c.want([0]), c.want([0, 1])
    f = c.files
    assert n and len(heads) == n and f.known == {0, 1} and {l for l, _e in f.index} == {0, 1} and f.first == ("up",)
    path, off, nb = f.index[(0, 2)][("down", "trellis")]
    with open(path, "rb") as fh:
        assert os.pread(fh.fileno(), nb, off) == raw[(0, 2, "w2")]["trellis"].numpy().tobytes()


def test_the_audit_of_a_server_whose_host_knows_the_places_reads_no_header(ckpt, heads):  # noqa: F811
    d, _raw = ckpt
    X._boot(d)
    drv, reader = A.driver(d), entry.current().ops.cpu_row_reader(d)                     # (as the start leaves it: the host keeps where every tensor lies, formhp_ram_refill.attach_ram_source)
    places = reader.places_of
    reader.close()
    del reader
    heads.clear()
    got = A.audited(drv, d)
    assert got["findings"] == [] and sum(r["checked"] for r in got["res"].values()) == 7 and heads == []
    assert places(1, 2)
