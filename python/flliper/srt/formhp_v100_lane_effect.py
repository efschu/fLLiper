"""FEATURE-EFFECT v100-lane (formhp-v100-directlane-1107, F10): does the V100 seat's swap lane carry the halves, and at what rate?

BEFORE (230v5i / 230v5k): every V100 half travelled through the host-RAM mailbox as a FLIP (``mail_only_seats``): the mailbox lane filled after 96
halves, the cascade could not relieve the V100 x16 seat (68-82 % of the rounds' last seat at bs >= 3). NOW the halves whose other end is the 5090
ride the ring / zone lane profile of ``formhp_swap_cascade.SwapBar1Lanes`` (``formhp_swap_lane_profile``) (DOWN: 5090 posted writes into the V100's BAR1 staging, UP: the V100 pushes into the host-owned zone).

HYPOTHESIS: per direction the lane moves a job's halves at >= ``SOLL_GBPS`` of the seat's link class (x16: 12 GB/s, x4: 3.7 GB/s;
 PCIe 3.0 x16 ~12-13 GB/s, 13.1 GB/s byte-exact V100 -> 5090 BAR1 in the 06.11. T2 slot;
formhp-v100-lanebw-1107: before, the design guess was half of it and boot 230v7b ran at 0.2-3 GB/s) and refuses nothing: no checksum refusal, no NACK of the
peer. Metric = GB/s of one job's lane unit (bytes / seconds of the staging unit, the DMA + gather time, not the job's wall time). Extras per
window: halves / MB over the lane per seat and direction, the rate p50 per class, jobs (commits) that used a lane, the named refusals (lane full =
halves that went to the mailbox because the lane's slots were taken, checksum, peer NACK, lane off). HARM = a rate p50 under the Soll, a checksum
refusal or a NACK; OK otherwise. Not booked: a boot without a V100 lane (the 3-card form; nothing to judge). No on/off switch (an instrument of a removed path's replacement)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

from flliper.srt import feature_effect as fe

NAME = "v100-lane"
#: THE one place of the link rates: formhp_swap_lane_profile.SOLL_GBPS and the cascade's STEPS
#: ``link=`` field are these very numbers (imported, not copied)
SOLL_GBPS = {"x16": 12.0, "x4": 3.7}
#: HARM is a p50 under this share of the link (the lane shares the route stream with decode / prefill work; the number is the link, 100 % is not
#: reachable by a job with a gather in front of it) -- a named threshold, shown in every verdict; below it the verdict names the share in %
HARM_FRAC = 0.8


def _verdict(f: "fe.Feature", win_s: float) -> Tuple[str, str, str]:
    c = f.counters
    w = max(float(win_s), 1e-6)
    seats = sorted({k.split("_seat")[1] for k in c if "_seat" in k})
    per = []
    for s in seats:
        per.append(f"seat{s}[down={int(c.get('down_halves_seat' + s, 0))}h/{c.get('down_bytes_seat' + s, 0.0) / 1e6:.0f}MB"
                   f"({c.get('down_bytes_seat' + s, 0.0) / 1e6 / w:.1f}MB/s) up={int(c.get('up_halves_seat' + s, 0))}h/"
                   f"{c.get('up_bytes_seat' + s, 0.0) / 1e6:.0f}MB({c.get('up_bytes_seat' + s, 0.0) / 1e6 / w:.1f}MB/s) "
                   f"commits={int(c.get('commits_seat' + s, 0))}]")
    refusals = {k[len("refused_"):]: int(v) for k, v in c.items() if k.startswith("refused_")}
    rates = {}
    bad = []
    for cls, soll in SOLL_GBPS.items():
        for d in ("down", "up"):
            v = f.samples.get(f"{d}_gbps:{cls}", [])
            if v:
                p50 = fe.pct(v, 0.5)
                rates[f"{d}_{cls}_p50_gbps"] = fe.fmt(p50)
                rates[f"{d}_{cls}_p50_pct_of_link"] = f"{100.0 * p50 / soll:.0f}"
                if p50 < HARM_FRAC * soll:
                    bad.append(f"{d} {cls} p50 {fe.fmt(p50)} GB/s = {100.0 * p50 / soll:.0f} % of the {soll:g} GB/s link (HARM under {100 * HARM_FRAC:.0f} %)")
    extra = (" ".join(per) or "no lane unit in the window") + " rates=" + (",".join(f"{k}={v}" for k, v in rates.items()) or "-") \
        + " refusals=" + (",".join(f"{k}:{n}" for k, n in sorted(refusals.items())) or "0")
    hard = refusals.get("checksum", 0) + refusals.get("nack", 0)
    if hard:
        return "HARM", f"{hard} lane refusal(s) by the integrity check / the peer (checksum={refusals.get('checksum', 0)}, nack={refusals.get('nack', 0)})", extra
    if bad:
        return "HARM", "; ".join(bad), extra
    if not seats:
        return "OK", "no V100 lane unit in the window", extra
    return "OK", f"{len(seats)} V100 seat(s) moved halves over their lane, refusals {sum(refusals.values())}", extra


def _reg() -> None:
    fe.register(NAME, "lane_gbps_per_job", HARM_FRAC * SOLL_GBPS["x16"], None, cost="a_gather_two_checksum_launches_one_chunk_copy_two_fences_and_a_flag_word_per_row",
                lower_is_better=False, physics_src="V100->5090 BAR1 13.1 GB/s byte-exact (T2 06.11.); x16 ~12, x4 ~3.7 GB/s", verdict_fn=_verdict,
                main_key="*_gbps:*")   # formhp-fefix-1109: the rates are booked per direction and link class, never under 'metric'


#: formhp-growlane-price-1107: the MEASURED host -> V100 write rate (GB/s, EWMA over the lane's own put_runs units, all link classes together);
#: the grow's lane price reads it (None = not measured yet)
DOWN_GBPS: Dict[str, Optional[float]] = {"ewma": None, "n": 0}


def measured_down_gbps() -> Optional[float]:
    """The put_runs rate only (the lane's write units, WITHOUT PREPARE / LAND / COMMIT and the wait for the boundary): a bound for a log line, no price."""
    return DOWN_GBPS["ewma"]


#: formhp-growlane-price-1107 (review A1): the END-TO-END rate of a lane wait -- landed victims x bytes / the grow's wait_ms (PREPARE, LAND, COMMIT and the
#: wait for the cascade's boundary included). 230v7b: the puts ran 4.68 GB/s p50, the real lane waits 1.1-9.3 s (p90 18.5 s). The grow's price reads THIS.
E2E_GBPS: Dict[str, Optional[float]] = {"ewma": None, "n": 0}


def note_e2e(nbytes: int, seconds: float) -> None:
    """One end-to-end probe: ``nbytes`` landed in ``seconds``. ``nbytes`` == 0 is a RATE-0 probe (a wait that moved nothing): it pulls the rate down
    (review A1-rest) -- a lane that waited and landed nothing is not fast."""
    if nbytes >= 0 and seconds > 0.0:
        r = float(nbytes) / float(seconds) / 1e9
        E2E_GBPS["ewma"] = r if E2E_GBPS["ewma"] is None else 0.7 * float(E2E_GBPS["ewma"]) + 0.3 * r
        E2E_GBPS["n"] = int(E2E_GBPS["n"]) + 1


def measured_e2e_gbps() -> Optional[float]:
    return E2E_GBPS["ewma"]


def _rate(direction: str, link_class: str, seat: int, n: int, nbytes: int, seconds: float) -> None:
    try:
        if direction == "down" and seconds > 0.0 and nbytes > 0:
            r = float(nbytes) / float(seconds) / 1e9
            DOWN_GBPS["ewma"] = r if DOWN_GBPS["ewma"] is None else 0.8 * float(DOWN_GBPS["ewma"]) + 0.2 * r
            DOWN_GBPS["n"] = int(DOWN_GBPS["n"]) + 1
    except Exception:  # noqa: BLE001 -- an instrument
        pass
    try:
        _reg()
        fe.count(NAME, f"{direction}_halves_seat{int(seat)}", float(n))
        fe.count(NAME, f"{direction}_bytes_seat{int(seat)}", float(nbytes))
        if seconds > 0.0 and nbytes > 0:
            fe.observe(NAME, float(nbytes) / float(seconds) / 1e9, key=f"{direction}_gbps:{link_class}")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_down(seat: int, link_class: str, n: int, nbytes: int, seconds: float) -> None:
    """One the ring / zone lane's ``put_runs`` unit: ``n`` halves, ``nbytes`` written into the V100's staging in ``seconds``."""
    _rate("down", link_class, seat, n, nbytes, seconds)


def note_up(seat: int, link_class: str, n: int, nbytes: int, seconds: float) -> None:
    """One the ring / zone lane's ``land_runs`` unit: ``n`` halves landed from the UP zone."""
    _rate("up", link_class, seat, n, nbytes, seconds)


def note_up_wire(seat: int, link_class: str, n: int, nbytes: int, seconds: float) -> None:
    """The V100 -> host direction at the link: ``n`` halves, ``nbytes`` over PREPARE sent -> acked (the ring / zone lane's ``note_up_wire``)."""
    try:
        _reg()
        if seconds > 0.0 and nbytes > 0:
            fe.observe(NAME, float(nbytes) / float(seconds) / 1e9, key=f"up_gbps:{link_class}")
    except Exception:  # noqa: BLE001 -- an instrument
        pass


def note_commit(seat: int, halves: int) -> None:
    """A job that moved ``halves`` halves over this seat's lane has committed (``CascadeSwapDriver._commit_finish``)."""
    if halves <= 0:
        return
    try:
        _reg()
        fe.count(NAME, f"commits_seat{int(seat)}")
    except Exception:  # noqa: BLE001
        pass


def refused(kind: str, n: int = 1) -> None:
    """A named refusal: ``lane_full`` (halves spilled to the mailbox), ``checksum`` (the lane switched itself off), ``nack`` (the peer refused a
    record), ``off`` (a plan found the seat's lane switched off)."""
    try:
        _reg()
        fe.count(NAME, "refused_" + str(kind), float(n))
    except Exception:  # noqa: BLE001
        pass
