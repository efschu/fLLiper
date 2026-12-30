"""(366) formhp-pf2b-v100fixed-dropguard-1129: the drop of an episode's own stage layers never raises on the allocator's refused block.

THE METAL (boot ..._7b9307e2de_1129_144844.D.log, image Z1E12, chain g25zr38k: FIXED_KEEP names no layer, every stage layer stands for its
episode only). All 9 episodes, both V100: "FORMHP-PF2B-STAGE card=v100a episode=4 why=break ... teardown_errors=1 first=AcceleratorError:
CUDA error: invalid argument", no "END: the episode's own stage layer(s) ... are dropped" line at all. ``drop_layers`` released the blocks and
then called ``torch.cuda.empty_cache()`` bare; the driver refuses one cached block on these cards (the stage's own give-back names the same
refusal: "GIVE-BACK empty_cache REFUSED rank=3 (AcceleratorError: CUDA error: invalid argument) ... 1054 MiB stay cached on the card").

Pinned (CPU; the device and the allocator calls are seams): the blocks go and the byte count comes back although ``empty_cache`` raises;
the refusal is counted and named for the END line with what went back and what stays cached; a clean ``empty_cache`` is named too; a CPU
device never touches the CUDA calls; unreadable counters do not raise either."""
from __future__ import annotations

import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

from flliper.srt import formhp_pf2b_v100fixed as VF  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

from test_formhp_pf2b_v100fixed_1125 import Form, Ing  # noqa: E402

CUDA = SimpleNamespace(type="cuda", index=0)


class AcceleratorError(RuntimeError):
    """Named like torch's error on the metal."""


@pytest.fixture(autouse=True)
def _clean():
    VF.reset_for_tests()
    yield
    VF.reset_for_tests()


def _stand(layers):
    ing, form = Ing(), Form()
    VF.ensure(ing, form, list(layers), torch.device("cpu"), free_fn=lambda: 1 << 40)
    return ing


def _allocator(monkeypatch, reserved, allocated, raise_exc=None):
    """torch.cuda's three calls as seams: reserved() answers the list in order (before, after)."""
    seq = list(reserved)
    calls = {"empty": 0}
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: seq.pop(0) if len(seq) > 1 else seq[0])
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: allocated)

    def empty():
        calls["empty"] += 1
        if raise_exc is not None:
            raise raise_exc

    monkeypatch.setattr(torch.cuda, "empty_cache", empty)
    return calls


def test_metal_the_refused_block_does_not_end_the_drop(monkeypatch):
    """The metal: empty_cache raises "CUDA error: invalid argument". The old code let it out of ``drop_layers``."""
    ing = _stand([37, 38, 39])
    one = VF.layer_bytes(ing)
    calls = _allocator(monkeypatch, [9664 << 20, 9664 << 20], 8609 << 20,
                       AcceleratorError("CUDA error: invalid argument\nCUDA kernel errors might be asynchronously reported"))
    assert VF.drop_layers(ing.x, [37, 38, 39], CUDA) == 3 * one
    assert calls["empty"] == 1 and sorted(VF.held(ing.x)) == []
    assert VF.STATS["ec_refused"] == 1 and VF.STATS["ec_calls"] == 1
    note = VF.last_drop_note()
    assert "empty_cache REFUSED (AcceleratorError: CUDA error: invalid argument)" in note
    assert "0 MiB went back to the driver before the refused block, 1055 MiB stay cached on the card (refused 1 of 1 drop(s))" in note
    assert "asynchronously" not in note, "only the first line of the driver's text"


def test_a_clean_empty_cache_is_named_with_what_went_back(monkeypatch):
    ing = _stand([28])
    calls = _allocator(monkeypatch, [3734 << 20, 2383 << 20], 2383 << 20)
    assert VF.drop_layers(ing.x, [28], CUDA) == VF.layer_bytes(ing)
    assert calls["empty"] == 1 and VF.STATS.get("ec_refused", 0) == 0
    assert VF.last_drop_note() == "; empty_cache handed 1351 MiB to the driver, 0 MiB stay cached"


def test_nothing_dropped_or_a_cpu_device_never_calls_the_allocator(monkeypatch):
    ing = _stand([1, 2])
    calls = _allocator(monkeypatch, [1 << 30, 1 << 30], 1 << 30, AcceleratorError("must not be called"))
    assert VF.drop_layers(ing.x, [7], CUDA) == 0, "no such layer stood: nothing to hand back"
    assert VF.drop_layers(ing.x, [1], torch.device("cpu")) == VF.layer_bytes(ing)
    assert calls["empty"] == 0 and VF.last_drop_note() == ""


def test_unreadable_counters_do_not_raise_either(monkeypatch):
    ing = _stand([5])
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda dev=None: (_ for _ in ()).throw(RuntimeError("no device")))
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda dev=None: (_ for _ in ()).throw(RuntimeError("no device")))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: (_ for _ in ()).throw(AcceleratorError("CUDA error: invalid argument")))
    assert VF.drop_layers(ing.x, [5], CUDA) == VF.layer_bytes(ing)
    assert "empty_cache REFUSED" in VF.last_drop_note() and "0 MiB went back" in VF.last_drop_note()


def test_the_end_lines_carry_the_note():
    """Both END sites of formhp_pf2b_compute_1cat print ``VF.last_drop_note()`` behind 'stand on' -- the line that was missing on the metal."""
    import flliper.srt.formhp_pf2b_compute_1cat as C

    src = open(C.__file__, encoding="utf-8").read()
    assert src.count("stand on%s (formhp-pf2b-v100fixed-episodic-1126)") == 2
    assert src.count("sorted(VF.held(lib)), VF.last_drop_note())") == 2
