"""(365) formhp-pf2b-fixedline-1129: the FORMHP-PF2B-V100FIXED BOOT line says what really stands on the card.

THE METAL. Z1E11 29.11., chain g25zr38k (FLLIPER_FORMHP_PF2B_FIXED_KEEP=v100b:28-28,v100a:37-37 = no stage layer stands for
good; "FORMHP-V100-BOOK ... card=v100b ... stage_mib=1300", "2240 free homes"): "FORMHP-PF2B-V100FIXED BOOT rank 4 card=v100b: the stage
layers [28, 29] stand whole on this card (0 ms) -- no record is read inside an episode". Nothing had been loaded (0 ms: boot_fixed_layers
loads the KEEP range only); the line named the cut and read as the very defect the chain removes (no CPU experts in
the decode -- stage layers that stand for good take the decode's expert homes).

Pinned: the three forms of the line (all of the cut kept = the old text, a part kept, nothing kept), the failure form, unreadable inputs."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from flliper.srt import formhp_pf2b_compute_1cat as C  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=5, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass


def test_metal_nothing_kept_is_not_called_standing():
    ln = C.boot_fixed_line(4, "v100b", [28, 29], (28, 28), 0.2, "")
    assert "stand whole" not in ln, ln
    assert ln.startswith("FORMHP-PF2B-V100FIXED BOOT rank 4 card=v100b: NO stage layer stands on this card for good (0 ms)")
    assert "the cut [28,29) is the episode's" in ln and "loaded at its LEND, dropped at its END" in ln
    assert "FLLIPER_FORMHP_PF2B_FIXED_KEEP" in ln and "the decode's expert homes" in ln


def test_the_whole_cut_kept_reads_as_before():
    """The form of every boot without FIXED_KEEP (the keep range is the spec's range): the old text, which the log tools read."""
    ln = C.boot_fixed_line(3, "v100a", [37, 40], (37, 40), 812.4, "")
    assert ln == ("FORMHP-PF2B-V100FIXED BOOT rank 3 card=v100a: the stage layers [37, 40] stand whole on this card (812 ms) -- no record "
                  "is read inside an episode")
    assert C.boot_fixed_line(3, "v100a", [37, 40], (30, 44), 812.4, "") == ln, "a keep wider than the cut is the whole cut"


def test_a_part_kept_names_both_parts():
    ln = C.boot_fixed_line(3, "v100a", [37, 40], (37, 38), 301.0, "")
    assert "the stage layers [37,38) of the cut [37,40) stand whole on this card for good (301 ms)" in ln
    assert "the cut's other layers are the episode's" in ln


def test_a_failed_boot_load_keeps_its_reason():
    ln = C.boot_fixed_line(4, "v100b", [28, 29], (28, 28), 3.0, "this member has no arena io with a form store and field-shaped buffers")
    assert ln.endswith("not loaded at the boot -- this member has no arena io with a form store and field-shaped buffers; the first ARM loads them")


@pytest.mark.parametrize("layers,keep", [(None, None), ([28, 29], None), (None, (28, 28)), ([28], (28, 28))])
def test_unreadable_inputs_fall_back_to_the_old_form(layers, keep):
    ln = C.boot_fixed_line(4, "v100b", layers, keep, 1.0, "")
    assert "stand whole on this card (1 ms)" in ln
