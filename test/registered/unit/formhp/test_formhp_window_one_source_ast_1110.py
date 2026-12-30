# SPDX-License-Identifier: Apache-2.0
"""formhp-pfrefuse-1110 F1: ONE source for "is this a prefill window?". The AST scan over the three hot files forbids a SECOND copy of the wire rule:
every ``rows > max_decode_rows``-style comparison must go through ``FormhpExchangeGeometry.is_prefill_window`` -- except the method itself and the
dataclass' ``__post_init__`` (which normalize numbers, they do not classify a window). Behaviour part: ``partial_dtype`` follows that one method, so a
one-chunk window on no decode rung gets the PREFILL wire format on both sides. MUTANT "a second copy in the peer module" is caught by the same checker."""

from __future__ import annotations

import ast
import inspect
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_peer_pfgraph as PF  # noqa: E402
from flliper.srt import formhp_rows as R  # noqa: E402
from flliper.srt import formhp_worker_forward as WF  # noqa: E402
from flliper.srt.layers.moe import formhp_exchange as X  # noqa: E402
from flliper.test.ci.ci_register import register_cpu_ci  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

SRT = os.path.dirname(os.path.abspath(WF.__file__))                            # .../flliper/srt (formhp_worker_forward.py lives right there)
FILES = (os.path.join(SRT, "formhp_worker_forward.py"),
         os.path.join(SRT, "layers", "moe", "formhp_exchange.py"),
         os.path.join(SRT, "formhp_peer_pfgraph.py"),
         os.path.join(SRT, "layers", "moe", "formhp_v100_peer.py"))     # formhp-pfrefuse-v100-1110: the V100 process (python -I) restates the WIRE part only, the ladder part is rows_lib().window_class
OPS = (ast.Gt, ast.GtE, ast.Lt, ast.LtE)
ALLOW = {"FormhpExchangeGeometry.is_prefill_window": "the method IS the rule",
         "FormhpExchangeGeometry.__post_init__": "normalizes the boot numbers, classifies nothing",
         "Geometry.is_prefill": "the V100 process cannot import the exchange: the wire part of the ONE rule, then formhp_rows.window_class over the handshake ladder",
         "validate_handshake": "bounds the handshake's ladder entries, classifies no window"}


def _enclosing(tree, lineno):
    """The qualified name of the innermost def/class around ``lineno`` (ClassDef.FunctionDef, module level = the bare name)."""
    chain = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno <= lineno <= (node.end_lineno or node.lineno):
            chain.append(node)
    chain.sort(key=lambda n: n.lineno)
    return ".".join(n.name for n in chain[-2:])


def _violations(source, origin):
    """Every ordered comparison that names ``max_decode_rows`` outside the allowlist -- as ``file:line`` strings."""
    tree = ast.parse(source)
    out = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or not isinstance(node.ops[0], OPS):
            continue
        sides = [node.left, *node.comparators]
        hit = any((isinstance(s, ast.Attribute) and s.attr == "max_decode_rows") or (isinstance(s, ast.Name) and s.id == "max_decode_rows")
                  for s in sides)
        if hit and _enclosing(tree, node.lineno) not in ALLOW:
            out.append(f"{origin}:{node.lineno}")
    return out


def test_the_hot_files_carry_one_window_rule_only():
    for path in FILES:
        assert os.path.isfile(path), path
        hits = _violations(open(path).read(), os.path.basename(path))
        assert hits == [], f"{path}: a second copy of the window rule at {hits}"
    # the module objects behind those paths are the ones the runtime uses (no stale copy scanned)
    assert os.path.samefile(FILES[0], os.path.join(SRT, "formhp_worker_forward.py"))


def test_the_checker_itself_notices_a_restated_rule():
    src = "def forward(h, g):\n    rows = h.shape[0]\n    return rows > g.max_decode_rows\n"
    assert _violations(src, "sample.py") == ["sample.py:3"]
    allowed = "class FormhpExchangeGeometry:\n    def is_prefill_window(self, rows, n):\n        return n > 1 or rows > self.max_decode_rows\n"
    assert _violations(allowed, "sample.py") == []


@pytest.mark.parametrize("rows, n_chunks, bf16", [(84, 1, True), (8, 1, False), (6000, 3, True), (64, 1, False)])
def test_partial_dtype_follows_that_one_method(rows, n_chunks, bf16):
    g = X.FormhpExchangeGeometry(host_rank=0, peers=(1, 2), max_decode_rows=128, window_bytes=1 << 24, buffer_depth=2,
                                 prefill_partial_bytes=2, decode_partial_bytes=4, partial_slot_bytes=4,
                                 decode_buckets=tuple(range(1, 65)) + (80, 96, 128))
    want = torch.bfloat16 if bf16 else torch.float32
    assert g.partial_dtype(rows, n_chunks) is want
    assert g.is_prefill_window(rows, n_chunks) is bf16
    # the same verdict the peers take (window_class over the same ladder): one source, checked against the pure function
    assert g.is_prefill_window(rows, n_chunks) == (R.window_class(rows, n_chunks, 128, g.decode_buckets) == "prefill")


def test_the_peer_pieces_ask_the_geometry_and_nothing_else():
    src = inspect_source(PF.PeerPfPieces._pieces_serve)
    assert "is_prefill_window(" in src and "window_class(" not in src


def inspect_source(fn):
    import inspect

    return inspect.getsource(fn)


def test_the_v100_geometry_rule_is_the_wire_part_plus_the_one_classifier():
    """formhp-pfrefuse-v100-1110: ``Geometry.is_prefill`` of the V100 peer IS the exchange geometry's ``is_prefill_window`` (the wire rule, then ``window_class`` over the handshake
    ladder), no restated copy, and every consumer (pieces, eager path, partial bytes) goes through it."""
    from flliper.srt.layers.moe import formhp_v100_peer as V

    from flliper.srt.layers.moe.formhp_exchange import FormhpExchangeGeometry

    assert V.Geometry.is_prefill is FormhpExchangeGeometry.is_prefill_window
    assert "window_class(" in inspect.getsource(V.Geometry.is_prefill)
    assert "g.is_prefill(" in inspect.getsource(V.V100Peer._pieces_serve) or "self.g.is_prefill(" in inspect.getsource(V.V100Peer._pieces_serve)
    code = "\n".join(l for l in inspect.getsource(V.V100Peer._pieces_serve).splitlines() if not l.lstrip().startswith(("#", '"', "(wire", "format", "S4")))
    assert "partial_bytes_unequal" not in code.split('"""')[-1]           # the docstring names the removed escape, the CODE after it does not
