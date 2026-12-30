"""The W56 line of the corridor pass says per card what becomes of the user's reserve. On a card whose measured awake rest is booked it is charged in the
budget itself, on top of that rest, and the corridor pass sees 0 (else it would count twice). The line names neither flag as a lever that makes the pass
actuate: the reserve is memory for the user's other programs and nothing else."""
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.pdflip import launcher as L  # noqa: E402

U5090 = "GPU-3a000004-0000-4000-8000-000000000004"
U3080 = "GPU-6a000006-0000-4000-8000-000000000006"


def _cards():
    return L.order_cards([
        L.Card(nvml_index=0, uuid=U5090, name="NVIDIA GeForce RTX 5090", total_mib=32607, reserved_mib=499),
        L.Card(nvml_index=1, uuid=U3080, name="NVIDIA GeForce RTX 3080", total_mib=20480, reserved_mib=425),
    ])


def _w56(lines):
    got = [ln for ln in lines if "PDFLIP-BUDGET corridor-constrained" in ln and "W56" in ln]
    assert len(got) == 1, lines
    return got[0]


def test_the_reserve_comes_on_top_of_the_booked_rest_and_the_line_says_so():
    lines, plain = [], []
    with_reserve = {U5090: 1800, U3080: 1400}
    kw = dict(corridor_constrain=True, booked_rest_mib=[3191, 2079], booked_rest_provenance="RECORD test", charge_driver_carve=True)
    out = L.budgets_from_dc(_cards(), {U5090: 894, U3080: 794}, lines.append, "D", user_reserve_by_card=with_reserve, **kw)
    assert out == [28016 - 1800, 17176 - 1400]
    assert L.budgets_from_dc(_cards(), {U5090: 894, U3080: 794}, plain.append, "D", user_reserve_by_card={}, **kw) == [28016, 17176]
    w = _w56(lines)
    assert "nvml0 1800 MiB charged on top of the measured awake rest 3191 MiB, it stays free" in w
    assert "nvml1 1400 MiB charged on top of the measured awake rest 2079 MiB, it stays free" in w
    # no reserve-as-lever advice: neither flag spelling, no "actuate" hint
    assert "--user-reserve-mib" not in w and "--rank-user-reserve-mib" not in w and "actuate" not in w


def test_a_card_without_reserve_says_zero():
    lines = []
    L.budgets_from_dc(_cards(), {U5090: 894, U3080: 794}, lines.append, "D", corridor_constrain=True,
                      user_reserve_by_card={}, booked_rest_mib=[3191, 2079], booked_rest_provenance="RECORD test")
    w = _w56(lines)
    assert "nvml0 0 MiB;" in w and "charged on top" not in w

