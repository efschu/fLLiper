# SPDX-License-Identifier: Apache-2.0
"""Nothing in the server asks the garbage collector for a list of objects while other threads work, but for the places named here.

``gc.get_objects()`` and ``gc.get_referrers()`` hand out a list that owns what is in it -- also a tuple another thread is just building with ``tuple(<iterator>)``. That tuple must have
one owner when it is cut to its size, or THAT thread ends with "SystemError: ../Objects/tupleobject.c:909: bad argument to internal function". The Qwen's server ended so on 27.12.2026;
which thread asks does not matter. To count the objects there is ``gc_instrument.objects_tracked``."""
from __future__ import annotations

import ast
import os

import flliper
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

NAMES = ("get_objects", "get_referrers")
ON_REQUEST = "a search somebody switches on for it, off by default: "
#: {file under flliper/: {function: (how many places, why it may)}}
ALLOWED = {
    "srt/pdflip/gc_instrument.py": {"objects_tracked": (1, "counts inside one call into C, the list is gone before another thread runs")},
    "srt/formhp_hostmem.py": {
        "torch_cpu_census": (1, ON_REQUEST + "FLLIPER_FORMHP_HOSTMEM_CENSUS_GIB / FLLIPER_PDFLIP_MEM_RANK_CENSUS_S"),
        "_owner_chain": (1, ON_REQUEST + "part of torch_cpu_census"),
    },
    "srt/formhp_pin_census.py": {"census": (1, ON_REQUEST + "FLLIPER_FORMHP_PF2B_PIN_CENSUS in the switch file")},
    "srt/formhp_peer_rows.py": {
        "leftover_tensors": (1, ON_REQUEST + "FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN"),
        "holder_chain": (1, ON_REQUEST + "part of leftover_tensors"),
        "refs": (1, ON_REQUEST + "part of leftover_tensors (_holder)"),
    },
    "srt/managers/pdflip_memory_saver.py": {"_name_kept_blocks": (4, ON_REQUEST + "FLLIPER_PDFLIP_TAG_POOL_NAME_KEPT")},
    "srt/pdflip/heap_census.py": {
        "timed_census": (1, ON_REQUEST + "FLLIPER_PDFLIP_SLEEP_HEAP_CENSUS"),
        "defer_census": (1, ON_REQUEST + "FLLIPER_PDFLIP_SLEEP_HEAP_CENSUS"),
    },
    "srt/pdflip/sleep_staging.py": {
        "live_cuda_tensors": (1, ON_REQUEST + "holder_report, with the recorded memory history (FLLIPER_PDFLIP_RANKDUMP_DIR)"),
        "_describe": (2, ON_REQUEST + "part of holder_report"),
    },
    "srt/mem_ledger/host_anon_644.py": {"live_cpu_storage_bytes": (1, ON_REQUEST + "FLLIPER_644_DISCRIMINATOR, once after the load")},
    "srt/layers/moe/fused_moe_triton/layer.py": {"*": (2, ON_REQUEST + "FLLIPER_CT_PRESPLIT_MEMSNAP, during the load")},
    "srt/pdflip/p_layer_stream.py": {"build_for_runner": (1, "once while the P group of a dual layout is built, before it serves, and only with its switch on")},
    "srt/formhp_pool_exit.py": {"_live_pools": (1, "at the end of the process: no request is worked on any more")},
}


def _places(path):
    """{innermost function: how often} of the two names, called or handed on."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    if not any(n in text for n in NAMES):
        return {}
    out = {}

    def walk(node, name):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else name
            hit = (isinstance(child, ast.Attribute) and child.attr in NAMES) or (isinstance(child, ast.Constant) and child.value in NAMES) \
                or (isinstance(child, ast.ImportFrom) and any(a.name in NAMES for a in child.names))
            if hit:
                out[inner] = out.get(inner, 0) + 1
            walk(child, inner)

    walk(ast.parse(text), "<module>")
    return out


def _all_places():
    root = os.path.dirname(os.path.abspath(flliper.__file__))
    found = {}
    for d, dirs, files in os.walk(root):
        dirs[:] = [x for x in dirs if x not in ("__pycache__", "test")]
        for f in files:
            if f.endswith(".py"):
                got = _places(os.path.join(d, f))
                if got:
                    found[os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/")] = got
    return found


def test_no_other_place_asks_for_the_objects():
    wrong = []
    found = _all_places()
    for path, places in found.items():
        may = ALLOWED.get(path, {})
        if "*" in may:
            places = {"*": sum(places.values())}
        wrong += [f"{path}: {fn} ({n} places, {may.get(fn, (0,))[0]} allowed)" for fn, n in places.items() if n > may.get(fn, (0,))[0]]
    assert not wrong, "gc.get_objects / gc.get_referrers can end another thread (see the top of this file; to count: gc_instrument.objects_tracked): " + "; ".join(wrong)
    gone = [f"{path}: {fn}" for path, may in ALLOWED.items() for fn in may if fn != "*" and fn not in found.get(path, {})] + [p for p in ALLOWED if p not in found]
    assert not gone, f"no longer there, take it off the list: {gone}"


def test_a_new_place_is_found(tmp_path):
    p = tmp_path / "x.py"
    p.write_text("import gc\nfrom gc import get_objects\ndef a():\n    return len(gc.get_objects())\ndef b(f=gc.get_referrers):\n    return getattr(gc, 'get_objects')\n# gc.get_objects()\n")
    assert _places(str(p)) == {"<module>": 1, "a": 1, "b": 2}


def test_what_is_on_request_is_off(monkeypatch):
    from flliper.srt.environ import envs
    from flliper.srt.pdflip import mem_rank

    for name in ("FLLIPER_FORMHP_HOSTMEM_CENSUS_GIB", "FLLIPER_FORMHP_PF2B_LEFTOVER_SCAN", "FLLIPER_PDFLIP_TAG_POOL_NAME_KEPT", "FLLIPER_PDFLIP_SLEEP_HEAP_CENSUS"):
        monkeypatch.delenv(name, raising=False)
        assert not getattr(envs, name).get(), name
    monkeypatch.delenv(mem_rank.CENSUS_ENV, raising=False)
    assert mem_rank.census_at_s() == 0.0
