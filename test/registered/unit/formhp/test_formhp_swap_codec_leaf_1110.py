# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-s5a-1110 (E): ``formhp_swap_codec`` is the ONE payload layout of every card (CPU only).

The V100 peer used to carry a restated copy of ``MarlinPayloadCodec`` (the former V100 payload module: ``PayloadSpec`` / ``PayloadTable``, and ``formhp_arena_1cat.marlin_payload_*``).
It is gone: the class lives in a leaf the host imports as a package member (``formhp_swap_cascade`` re-exports it) and the V100 files load BY PATH (no flliper).

* the host's names ARE the leaf's objects (``sc.MarlinPayloadCodec is leaf.MarlinPayloadCodec`` ...), the slot header's format-id offset is the cascade's ``_UP_FID_OFF``;
* ``from_layer_shapes`` builds the table ``from_blocks`` builds over real blocks (uniform = the plain codec, mixed = a table with ONE stride);
* ``record_views`` / ``pack_record`` over one payload buffer == ``payload_views`` / ``exact_view`` / ``pack`` over a one-row view (a reused buffer gives the bytes of a fresh one);
* loaded by path under a flliper-refusing finder (``python -I``) the leaf runs and refuses with its own ``SwapCodecError``; as a package member the refusal is the host's
  ``FormhpControlError`` (the cascade's tests expect that class).
"""
from __future__ import annotations

import json
import os
import pathlib
import subprocess
import sys
import types

import pytest
import torch

from flliper.srt.layers.moe import formhp_swap_cascade as sc
from flliper.srt.layers.moe import formhp_swap_codec as leaf
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MOE = pathlib.Path(leaf.__file__).resolve().parent


def _ns(shapes):
    ns = types.SimpleNamespace(**{f: torch.zeros((1,) + tuple(s), dtype=dt) for f, (s, dt) in shapes.items()})
    ns.fields = lambda: tuple(shapes)
    return ns


def test_the_hosts_names_are_the_leafs_objects():
    assert sc.MarlinPayloadCodec is leaf.MarlinPayloadCodec
    assert sc.payload_views is leaf.payload_views and sc.exact_view is leaf.exact_view and sc.block_fields is leaf.block_fields
    assert sc.MARLIN_FIELDS is leaf.MARLIN_FIELDS == ("w13", "w2", "s13", "s2", "gs13", "gs2")
    assert sc._UP_FID_OFF == leaf.FORMAT_ID_OFFSET and sc._HDR_BYTES == leaf.HDR_BYTES == leaf.HEADER_BYTES and sc._ALIGN == leaf._ALIGN


def test_from_layer_shapes_is_from_blocks():
    uniform = {l: {"w13": ((6, 20), torch.uint8), "w2": ((4, 18), torch.uint8), "tt": ((3,), torch.int32)} for l in (0, 1, 2)}
    a = leaf.MarlinPayloadCodec.from_layer_shapes(uniform)
    b = leaf.MarlinPayloadCodec.from_blocks({l: _ns(sh) for l, sh in uniform.items()})
    assert not a.layered and not b.layered and a.describe() == b.describe() and a.nbytes == b.nbytes and a.offsets == b.offsets
    mixed = dict(uniform)
    mixed[1] = {"w13": ((6, 30), torch.uint8), "w2": ((4, 18), torch.uint8), "tt": ((3,), torch.int32)}
    a = leaf.MarlinPayloadCodec.from_layer_shapes(mixed)
    b = leaf.MarlinPayloadCodec.from_blocks({l: _ns(sh) for l, sh in mixed.items()})
    assert a.layered and b.layered and a.nbytes == b.nbytes and a.exact_off == b.exact_off
    for l in mixed:
        assert a.for_layer(l).describe() == b.for_layer(l).describe() and a.for_layer(l).offsets == b.for_layer(l).offsets and a.for_layer(l).nbytes == a.nbytes
    with pytest.raises(sc.FormhpControlError, match="zero layers"):
        leaf.MarlinPayloadCodec.from_layer_shapes({})


def test_record_views_and_pack_record_equal_the_slot_functions():
    codec = leaf.MarlinPayloadCodec({"w13": ((6, 20), torch.uint8), "gs13": ((1,), torch.bfloat16), "w2": ((4, 18), torch.uint8), "gs2": ((1,), torch.bfloat16)})
    assert tuple(codec.fields) == ("w13", "w2", "gs13", "gs2")                                  # MARLIN_FIELDS first, in their order
    g = torch.Generator().manual_seed(5)
    f = {"w13": torch.randint(0, 256, (6, 20), generator=g, dtype=torch.int64).to(torch.uint8),
         "w2": torch.randint(0, 256, (4, 18), generator=g, dtype=torch.int64).to(torch.uint8),
         "gs13": torch.tensor([0.5], dtype=torch.bfloat16), "gs2": torch.tensor([2.0], dtype=torch.bfloat16)}
    ex = torch.tensor([0.0013, 0.00071], dtype=torch.float32)
    a = leaf.pack_record(codec, f, ex)
    ref = torch.zeros(codec.nbytes, dtype=torch.uint8)
    codec.pack({k: f[k] for k in codec.fields}, (0.0013, 0.00071), ref)
    assert torch.equal(a, ref)                                                                  # == the 3080's pack
    b = leaf.pack_record(codec, f, ex, out=torch.full((codec.nbytes,), 0x5A, dtype=torch.uint8))
    assert torch.equal(a, b)                                                                    # a reused buffer: the gaps zeroed
    views, got = leaf.record_views(codec, a)
    assert all(torch.equal(views[k], f[k]) for k in f) and torch.equal(got, ex)
    rows = a.reshape(1, -1)
    assert all(torch.equal(views[k], v[0]) for k, v in leaf.payload_views(codec, rows, 0).items()) and torch.equal(got, leaf.exact_view(codec, rows, 0)[0])
    assert views["w13"].data_ptr() == a.data_ptr()                                              # a VIEW of the buffer, no copy
    nan = leaf.pack_record(codec, f)
    assert bool(torch.isnan(leaf.record_views(codec, nan)[1]).all())                           # no exact pair = NaN NaN, the codec's rule
    with pytest.raises(sc.FormhpControlError, match="field gs2 missing"):
        leaf.pack_record(codec, {k: v for k, v in f.items() if k != "gs2"})
    with pytest.raises(sc.FormhpControlError, match="does not fit the codec"):
        leaf.pack_record(codec, dict(f, w13=f["w13"][:2]))
    with pytest.raises(sc.FormhpControlError, match="need uint8"):
        leaf.record_views(codec, a[:-64])


def test_format_id_stamp_and_check():
    slot = torch.zeros(leaf.HEADER_BYTES + 128, dtype=torch.uint8)
    leaf.check_format_id(slot, "gguf")                                                          # unstamped = the lane of today
    leaf.write_format_id(slot, "gguf")
    assert leaf.read_format_id(slot) == leaf.FORMAT_IDS["gguf"] == 2 and leaf.format_of_id(2) == "gguf" and leaf.format_of_id(99) is None
    leaf.check_format_id(slot, "gguf")
    with pytest.raises(sc.FormhpControlError, match="stamped format 'gguf'"):
        leaf.check_format_id(slot, "int4")
    with pytest.raises(sc.FormhpControlError, match="has no id"):
        leaf.format_id("nope")


def test_by_path_without_flliper_the_leaf_runs_and_refuses_with_its_own_error():
    """A ``python -I`` process whose meta-path REFUSES (and records) every flliper name loads the file by path -- the way the V100 ingest does -- and uses it."""
    script = r"""
import importlib.abc, importlib.util, json, sys

class Refuse(importlib.abc.MetaPathFinder):
    asked = []
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "flliper":
            Refuse.asked.append(name)
            raise ModuleNotFoundError("refused: " + name)
        return None
sys.meta_path.insert(0, Refuse())
spec = importlib.util.spec_from_file_location("formhp_swap_codec", sys.argv[1])
m = importlib.util.module_from_spec(spec)
sys.modules["formhp_swap_codec"] = m
spec.loader.exec_module(m)
import torch
c = m.MarlinPayloadCodec({"w13": ((4, 8), torch.uint8), "gs13": ((1,), torch.bfloat16)})
buf = m.pack_record(c, {"w13": torch.ones(4, 8, dtype=torch.uint8), "gs13": torch.ones(1, dtype=torch.bfloat16)})
views, ex = m.record_views(c, buf)
try:
    m.pack_record(c, {})
    err = "none"
except Exception as exc:
    err = type(exc).__name__
print("RESULT " + json.dumps({"nbytes": c.nbytes, "w13": list(views["w13"].shape), "err": err, "asked": Refuse.asked,
                              "named": sorted(k for k in sys.modules if k.split(".")[0] == "flliper")}))
"""
    r = subprocess.run([sys.executable, "-I", "-c", script, str(MOE / "formhp_swap_codec.py")], capture_output=True, text=True, timeout=300)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, (r.stdout[-1500:], r.stderr[-2500:])
    res = json.loads(line[-1][7:])
    assert res["asked"] == [] and res["named"] == [] and res["err"] == "SwapCodecError" and res["w13"] == [4, 8], res
    assert res["nbytes"] == leaf.MarlinPayloadCodec({"w13": ((4, 8), torch.uint8), "gs13": ((1,), torch.bfloat16)}).nbytes   # the same layout as the host's instance


def test_the_leaf_imports_no_flliper_and_the_package_error_is_the_hosts():
    import ast

    tree = ast.parse((MOE / "formhp_swap_codec.py").read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert not any(a.name.split(".")[0] == "flliper" for a in node.names), ast.dump(node)
        if isinstance(node, ast.ImportFrom) and node.level == 0:
            assert (node.module or "").split(".")[0] != "flliper", ast.dump(node)
    assert leaf._error() is sc.FormhpControlError
