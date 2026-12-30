# SPDX-License-Identifier: Apache-2.0
"""v100lend-peer-1110 (contract, P4/P7): formhp_peer_rows as a module the V100 peer can load BY PATH.

Step 1: the module imported flliper by an absolute path (``environ``, ``formhp_swap_direct``, ``feature_effect``, ``formhp_control``), also inside functions
(contract N1). The V100 peer runs ``python -I`` and must never import flliper, so every one of these is PACKAGE-RELATIVE now (host-only functions raise ImportError
when the module is loaded by path, an instrument / env read catches it). The 3080 peer and the host import it as a package module as before (their tests run).
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import ast
import json
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt import formhp_peer_rows as pr  # noqa: E402

PR = pr
G = 2 << 20

SRT = pathlib.Path(pr.__file__).parent
PEER_ROWS = SRT / "formhp_peer_rows.py"


def _flliper_import_lines(src: str):
    bad = []
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] == "flliper":
            bad.append(node.lineno)
        elif isinstance(node, ast.Import) and any(a.name.split(".")[0] == "flliper" for a in node.names):
            bad.append(node.lineno)
        elif isinstance(node, ast.Call) and getattr(node.func, "attr", getattr(node.func, "id", "")) in ("import_module", "__import__"):
            if node.args and isinstance(node.args[0], ast.Constant) and str(node.args[0].value).startswith("flliper"):
                bad.append(node.lineno)
    return bad





# (the by-path premise -- the V100 peer loading formhp_peer_rows without the package -- is gone since S1: the peer imports the tree normally)
def test_the_ast_check_sees_an_absolute_import_inside_a_function():
    """The mutant of this file: an absolute import in a function body is found (the old lines 74 / 224 / 485 / 495 / 558)."""
    assert _flliper_import_lines("def f():\n    from flliper.srt.environ import envs\n") == [2]
    assert _flliper_import_lines("def f():\n    from .environ import envs\n") == []


_LOAD_BY_PATH = r"""
import importlib.abc, importlib.util, json, sys

class Refuse(importlib.abc.MetaPathFinder):
    asked = []
    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "flliper":
            Refuse.asked.append(name)
            raise ModuleNotFoundError("refused: " + name)
        return None
sys.meta_path.insert(0, Refuse())
spec = importlib.util.spec_from_file_location("formhp_peer_rows", sys.argv[1])
m = importlib.util.module_from_spec(spec)
sys.modules["formhp_peer_rows"] = m
spec.loader.exec_module(m)
out = {}
out["enabled"] = m.enabled()
out["cells"] = m.rows_cells(4, {0: 3, 2: 5}).tolist()
class L:
    def __init__(self, f): self.fields = f
out["tails"] = m.tail_ranges({0: (1000, L({"w13": (0, 100, 10)}))}, {0: 7})
m.reset_for_tests()
out["effect_silent"] = m._effect() is None          # fe import fails by ImportError: an instrument never raises
out["arena_of_none"] = m._arena_of(object()) is None
try:
    m.host_send(object(), None, 4, {0: 3}, m.OP_LEND)
    out["host_send"] = "no error"
except ImportError as exc:
    out["host_send"] = "ImportError"                  # host-only: a module loaded by path has no package to reach formhp_control through
except Exception as exc:
    out["host_send"] = type(exc).__name__
out["asked"] = Refuse.asked
out["named"] = sorted(k for k in sys.modules if k.split(".")[0] == "flliper")
print("RESULT " + json.dumps(out))
"""


def _by_path(env_extra=None):
    env = dict(os.environ)
    env.update(env_extra or {})
    r = subprocess.run([sys.executable, "-I", "-c", _LOAD_BY_PATH, str(PEER_ROWS)], capture_output=True, text=True, timeout=120, env=env)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("RESULT ")]
    assert line, (r.stdout[-1500:], r.stderr[-2500:])
    return json.loads(line[-1][7:])








def test_the_package_import_still_reaches_the_host_dependencies():
    """The 3080 / host side: relative imports resolve inside the package (the host's module objects, no copy)."""
    from flliper.srt.layers.moe import formhp_control as fc

    class Ctl:
        sent = []

        def preflight(self, n):
            return None

        def send(self, cells, digest, kind=None, job=0):
            Ctl.sent.append((kind, job, cells.tolist()))

    class LM:
        def host_tables(self):
            import numpy as np
            return np.zeros((1, 1), np.int64), np.zeros((1, 1), np.int64), np.zeros((1, 1), np.int64)

    import flliper.srt.layers.moe.formhp_control as _fc
    orig = _fc.tier_map_digest
    _fc.tier_map_digest = lambda lm, prefer_host=False: b"d"
    try:
        why, job = pr.host_send(Ctl(), LM(), 1, {0: 3}, pr.OP_LEND)
    finally:
        _fc.tier_map_digest = orig
    assert why is None and Ctl.sent and Ctl.sent[0][0] == fc.KIND_ROWS and Ctl.sent[0][2] == [[0, -1, 1, 3, 0]]


# ---------------------------------------------------------------------------------------------------------------------------------------------
# yield (pure, shared with the host) and codes
# ---------------------------------------------------------------------------------------------------------------------------------------------
def test_chunk_yield_edge_cases():
    y = PR.chunk_yield
    assert y(0, G, G) == G and y(0, G - 1, G) == 0 and y(1, G, G) == 0 and y(1, 2 * G, G) == G == y(0, 2 * G - 1, G)
    assert y(G, G, G) == 0 and y(5, 3, G) == 0                                    # empty / inverted spans give nothing
    assert y(3 * G + 5, 7 * G - 5, G) == 2 * G                                    # inward: [4G, 6G) -- the partial first (3) and last (6) chunk stay


def test_a_tail_smaller_than_a_chunk_yields_nothing_and_a_tail_to_the_layer_end_follows_the_formula():
    per = {"w13": 100 * 1024, "w2": 50 * 1024}
    assert PR.layer_tail_yield(0, 40, 39, 4, per, G) == 0                         # one expert: 400 KiB + 200 KiB, no whole chunk
    y = PR.layer_tail_yield(0, 40, 0, 4, per, G)
    assert y == PR.chunk_yield(0, 40 * 4 * per["w13"], G) + PR.chunk_yield(0, 40 * 4 * per["w2"], G) and y > 0
    assert PR.layer_tail_yield(8, 40, 40, 4, per, G) == 0 and PR.layer_tail_yield(8, 40, 50, 4, per, G) == 0
    layers = {0: (0, 40), 1: (160, 40)}
    assert PR.plan_yield(layers, {0: 0, 1: 0, 7: 0}, 4, per, G) == PR.layer_tail_yield(0, 40, 0, 4, per, G) + PR.layer_tail_yield(160, 40, 0, 4, per, G)


def test_the_codes_are_the_contracts_and_the_names_are_known():
    assert (PR.NACK_NO_GEOMETRY, PR.NACK_NO_BACKEND, PR.NACK_DENSE_ROWS, PR.NACK_LAYER_UNKNOWN) == (0xF001, 0xF002, 0xF003, 0xF004)
    assert (PR.NACK_BUSY, PR.NACK_DECOMMIT_FAILED, PR.NACK_REBACK_OOM, PR.NACK_SLOT_STATE, PR.NACK_RANGE_TABLE_FULL, PR.NACK_POOL_LIVE) == (0xF010, 0xF011, 0xF012, 0xF013, 0xF014, 0xF015)
    assert PR.nack_code_name(25) == "EXPERT" and PR.nack_code_name(0xF012) == "REBACK_OOM" and PR.nack_code_name(0xF999) == "0xF999"


def test_the_3080_pool_nacks_carry_the_contract_codes_too():
    """One code for both cards (closes R6): the 3080's refusals are coded, the live-expert detail stays (layer, expert, kept, slot)."""
    class L:
        def __init__(self, f): self.fields = f

    class Lib:
        ranges = []
        def fhpr_live(self): return 0
        def fhpr_reset(self): return 1
        def fhpr_add(self, b, n): return 0           # the range table is full
        def fhpr_blocks(self): return 0

    class TM:
        def host_tables(self):
            return np.zeros((1, 4), np.int64), np.zeros((1, 4), np.int64)
    PR.reset_for_tests()
    try:
        r = PR.apply(PR.rows_cells(1, {0: 2}), PR.OP_LEND, TM(), 1)
        assert r.nack and "no stage pool" in r.nack and r.detail[1] == PR.NACK_NO_BACKEND and PR.is_boot_code(r.detail[1])      # no allocator
        PR.register_geometry({}, 1, lib=Lib(), path="/x.so")
        r = PR.apply(PR.rows_cells(1, {0: 2}), PR.OP_LEND, TM(), 1)
        assert r.nack and "no born arena geometry" in r.nack and r.detail[1] == PR.NACK_NO_GEOMETRY and PR.is_boot_code(r.detail[1])   # no geometry
        PR.register_geometry({0: (0x1000, L({"w13": (0, 100, 8)}))}, 1, lib=Lib(), path="/x.so")
        r = PR.apply(PR.rows_cells(1, {5: 2}), PR.OP_LEND, TM(), 1)
        assert r.detail[:2] == (5, PR.NACK_LAYER_UNKNOWN)
        tm = TM()
        tm.host_tables = lambda: (np.array([[1, 0, 0, 0]]), np.array([[3, 0, 0, 0]]))     # expert 0 lives in slot 3 >= 2 kept
        r = PR.apply(PR.rows_cells(1, {0: 2}), PR.OP_LEND, tm, 1)
        assert r.detail == (0, 0, 2, 3), (r.nack, r.detail)
        tm.host_tables = lambda: (np.array([[0, 0, 0, 0]]), np.array([[0, 0, 0, 0]]))
        r = PR.apply(PR.rows_cells(1, {0: 2}), PR.OP_LEND, tm, 1)
        assert r.detail[1] == PR.NACK_RANGE_TABLE_FULL and not PR.is_boot_code(r.detail[1])
    finally:
        PR.reset_for_tests()


def test_the_peers_yield_is_the_hosts_formhp_peer_release_yield_on_a_shared_case_set():
    """S5b: ONE formula -- the peer's layer_tail_yield / chunk_yield DELEGATE to formhp_peer_release.yield_bytes (the household's); equal on a random case set."""
    import random

    from flliper.srt import formhp_peer_release as REL

    rnd = random.Random(1110)
    for _ in range(300):
        nsh = rnd.choice([1, 2, 4])
        per = {"w13": rnd.choice([409600, 204800, 51200]), "w2": rnd.choice([204800, 25600])}
        off, cap = rnd.randrange(0, 200), rnd.randrange(1, 130)
        kept = rnd.randrange(0, cap + 1)
        want = REL.yield_bytes(G, nsh, tuple(sorted(per.items())), off, cap, cap - kept)
        assert PR.layer_tail_yield(off, cap, kept, nsh, per, G) == want
    assert PR.chunk_yield(3, 6 * G + 5, G) == REL.yield_bytes(G, 1, (("x", 1),), 3, 6 * G + 2, 6 * G + 2)
