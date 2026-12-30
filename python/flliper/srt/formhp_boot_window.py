# SPDX-License-Identifier: Apache-2.0
"""formhp-bootwindow-1125 (191): while the host BOOTS, its peers wait for it with the boot's deadline, not the serving one.

Measured 25.11. (D logs of the day, every boot of the Z1C chain): the host's FIRST forward stalls in one D2H of 128 ids
(``formhp_ple_resident.host_ids`` -> ``cuMemcpyDtoHAsync`` -> ioctl; py-spy of the boots, every other host thread idle, the
reserve-pin worker waiting for libcuda's lock behind it) -- ``FORMHP-PLE-WARM ... ids_ms=`` 45 / 1876 / 2248 / 9221 ms in the boots that came
up, 16536 / 24976 / 29079 / 43277 ms in the four that did not (``FORMHP-RESERVE-PIN rows=1024 ... ms=`` 1614-9596 against 16757-43305; P2B124:
277 ms). The peers wait for the next layer's request with the SERVING deadline (``FormhpPeerRuntime(deadline_s=10.0)``): ``FormhpPeerDeadline:
arrival wait on rank 0 exceeded its deadline after 10.0s ... the host really was silent`` -> every rank exits, the boot is lost. A boot whose
first forward took 9.6 s came up, one with 16.5 s did not: the same stall, decided by a deadline that is right for a serving host (a hang is
found in 10 s) and wrong for a booting one (cold host memory, cold files, first-use registrations; nobody waits for an answer yet).

The fix is the deadline, by one fact the host publishes and withdraws: a marker file beside the detach board from the host's detach until the
boot's verdict (``FORMHP-CXXWARM BOOT OK`` / ``FAIL``). A peer whose wait is about to start reads it (one ``stat``, cached 0.25 s) and waits
``FLLIPER_FORMHP_BOOT_WINDOW_DEADLINE_S`` (default 180 s) instead of its serving deadline. A marker whose writer is gone or that is older than
``FLLIPER_FORMHP_BOOT_WINDOW_CAP_S`` (default 900 s) counts for nothing: a leaked marker never relaxes a serving deadline for good.
Switch ``FLLIPER_FORMHP_BOOT_WINDOW`` (default ON). The stall itself stays named on the host (``FORMHP-PLE-WARM ... ids_ms=``,
``LOOP-ITER-SLOW-STACK``); this module makes it survivable, it does not hide it: the close line says how long the window stood."""

from __future__ import annotations

import logging
import os
import time
from typing import Optional, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-BOOTWINDOW"
ENV = "FLLIPER_FORMHP_BOOT_WINDOW"
ENV_DIR = "FLLIPER_FORMHP_BOOT_WINDOW_DIR"
ENV_DEADLINE_S = "FLLIPER_FORMHP_BOOT_WINDOW_DEADLINE_S"
ENV_CAP_S = "FLLIPER_FORMHP_BOOT_WINDOW_CAP_S"
DEFAULT_DIR = "/dev/shm/flliper-formhp"
DEFAULT_DEADLINE_S = 180.0
DEFAULT_CAP_S = 900.0
#: nemochonk-422b-1225: how long one rank of a SERVING server waits for another before it ends by name; read once at the start. On a host whose RAM is full the driver itself stood for longer than 10 s in
#: ``cudaMemGetInfo`` (a 3080: "peer 1 never acked table record ..."; the 5090's rank, too): slow, not dead. A rank that is GONE is found by its closed connection.
ENV_SERVING_S = "FLLIPER_FORMHP_SERVING_DEADLINE_S"


def _serving() -> float:
    try:
        return max(1.0, float(os.environ.get(ENV_SERVING_S, "") or 10.0))
    except ValueError:
        return 10.0


SERVING_DEADLINE_S = _serving()
NAME = "boot-window"
_CACHE_S = 0.25

_STATE = {"opened": 0.0, "path": "", "checked": 0.0, "booting": False, "said": False}


def on() -> bool:
    return str(os.environ.get(ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _f(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


def marker() -> str:
    return os.path.join(str(os.environ.get(ENV_DIR, "") or DEFAULT_DIR), NAME)


def open_host(why: str = "host boot") -> Optional[str]:
    """HOST, once its peers are detached: publish the marker (pid + wall time). Never raises. -> the path, or None."""
    if not on():
        return None
    p = marker()
    try:
        os.makedirs(os.path.dirname(p), exist_ok=True)
        tmp = f"{p}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()} {time.time():.3f} {why}\n")
        os.replace(tmp, p)
    except OSError as exc:
        logger.warning("%s not published (%s: %s): the peers wait with their serving deadline during this boot", MARK, type(exc).__name__, exc)
        return None
    _STATE["opened"], _STATE["path"] = time.monotonic(), p
    logger.info("%s OPEN pid=%d (%s): published %s -- until the boot's verdict the peers wait for this host with %.0f s (%s), not their "
                "serving deadline; ignored once its writer is gone or after %.0f s (%s); %s=0 = off (formhp-bootwindow-1125)", MARK,
                os.getpid(), why, p, _f(ENV_DEADLINE_S, DEFAULT_DEADLINE_S), ENV_DEADLINE_S, _f(ENV_CAP_S, DEFAULT_CAP_S), ENV_CAP_S, ENV)
    sync_all("window opened: " + why)   # formhp-bootwindow-1220: the host's own DONE floor
    return p


def close(why: str = "boot verdict") -> bool:
    """Any process of the boot (the host scheduler, the HTTP process that ran the warm phases): withdraw the marker. Never raises.
    -> True = a marker was there."""
    p = marker()
    try:
        age = time.time() - os.stat(p).st_mtime
        os.unlink(p)
    except OSError:
        return False
    logger.info("%s CLOSE (%s): withdrew %s after %.1f s -- the peers are back on their serving deadline", MARK, why, p, age)
    sync_all("window closed: " + why)   # formhp-bootwindow-1220: the host's DONE floor back to 0 (in this process; others at their next replay)
    return True


def read() -> Optional[Tuple[int, float]]:
    """(writer pid, age in s) of a marker that counts; None = none, its writer is gone, or it is older than the cap."""
    p = marker()
    try:
        st = os.stat(p)
        with open(p, encoding="utf-8") as fh:
            pid = int((fh.read(64).split() or ["0"])[0])
    except (OSError, ValueError):
        return None
    age = time.time() - st.st_mtime
    if pid <= 0 or age > _f(ENV_CAP_S, DEFAULT_CAP_S):
        return None
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return None
    except OSError:
        pass                    # (another user's pid: alive)
    return pid, age


def verdict_in() -> bool:
    """HOST: the window it opened is withdrawn -- the warm phases have their verdict, no kernel is compiled any more. False as well where none was ever opened. One ``stat``, asked once a prompt pass."""
    return _STATE["opened"] > 0.0 and read() is None


def host_booting() -> bool:
    """PEER: does a booting host's marker stand? One ``stat`` per 0.25 s."""
    if not on():
        return False
    now = time.monotonic()
    if now - _STATE["checked"] >= _CACHE_S:
        _STATE["checked"], _STATE["booting"] = now, read() is not None
    return bool(_STATE["booting"])


def deadline(serving_s: float, *, rank: object = "?") -> float:
    """PEER, before a wait for the host: the boot's deadline while the marker stands, else ``serving_s``."""
    if not host_booting():
        return float(serving_s)
    d = max(float(serving_s), _f(ENV_DEADLINE_S, DEFAULT_DEADLINE_S))
    if not _STATE["said"]:
        _STATE["said"] = True
        logger.info("%s rank %s: the host boots (%s) -- this rank waits for it with %.0f s instead of %.1f s until the marker is withdrawn",
                    MARK, rank, marker(), d, float(serving_s))
    return d


ENV_INROUND_S = "FLLIPER_FORMHP_PEER_INROUND_DEADLINE_S"


def device_deadline(serving_s: float) -> float:
    """(191b) The in-round deadline a peer BAKES into its captured wait kernels (``formhp_peer_graph``: ``PeerEndpointC.deadline_ns``, a
    kernel argument of the capture -- it cannot follow the marker afterwards). The four lost boots died HERE, not in a host-side wait: an
    idle pre-armed round has no host guard, "the device's own in-round deadlines and the EOF stay" -- ``FormhpPeerDeadline: arrival wait on
    rank 0 exceeded its deadline after 10.000003s: expected request of seq 1 (layer 1 of round 0) on slot 0 in the device window`` out of
    ``_serve_cpp`` -> ``_verdict`` (boots). So the baked figure is the boot's: ``FLLIPER_FORMHP_PEER_INROUND_DEADLINE_S``
    (default = the boot window's deadline, 180 s; 0 = the serving deadline as before). What it changes when SERVING: a host that is alive but
    silent in the middle of a round is waited for that long before the peer ends by name (it ended after 10 s) -- a host that is GONE is
    still found at once (the wake connection's EOF, the liveness check), and the host names its own stall (FORWARD-HANG 30 s, WEDGE)."""
    if not on():
        return float(serving_s)
    v = _f(ENV_INROUND_S, _f(ENV_DEADLINE_S, DEFAULT_DEADLINE_S))
    return float(serving_s) if v <= 0.0 else max(float(serving_s), v)


def guard(serving_guard_s: float, *, rank: object = "?") -> float:
    """PEER, the host-side guard of a started round: the boot's while the marker stands (2 x the boot deadline + 5, the guard's own rule)."""
    if not host_booting():
        return float(serving_guard_s)
    return max(float(serving_guard_s), 2.0 * deadline(0.0, rank=rank) + 5.0)


#: formhp-bootwindow-1220 (dflash): the HOST's half. Its DONE / partial-arrival deadlines (1 s, FORMHP_DOOR_DEADLINE_DONE_NS)
#: are kernel arguments of its captured graphs; device 20.12. lost a boot to them: the first DFlash round after 12 s of cold kernel
#: builds, "FormhpGraphWindowAborted: ... deadline_done raised by participant 4 at seq 0". While THIS host's window stands, the floor of those
#: deadlines is the boot's deadline, written into every registered window state (d_state[FORMHP_DSTATE_DEADLINE_NS]); at the warm phases'
#: verdict (close) it goes back to 0 -- the serving deadline. ``FLLIPER_FORMHP_BOOT_WINDOW_DONE=0`` = the host keeps its serving deadline.
ENV_DONE = "FLLIPER_FORMHP_BOOT_WINDOW_DONE"
_FLOOR = {"checked": 0.0, "ns": 0, "said": None}
_STATES = None


def _states():
    global _STATES
    if _STATES is None:
        import weakref

        _STATES = weakref.WeakSet()
    return _STATES


def host_floor_ns() -> int:
    """HOST: the floor of its DONE / partial-arrival deadlines -- the boot's deadline (ns) while the marker THIS process published still
    stands, else 0. One ``stat`` per 0.25 s."""
    # nemochonk-422b-1225: a serving deadline set above the default holds here too, for good ("deadline_done raised by participant 2": a 3080 late by more than the 1 s of the captured wait)
    base = int(SERVING_DEADLINE_S * 1e9) if SERVING_DEADLINE_S > 10.0 else 0
    if not on() or str(os.environ.get(ENV_DONE, "1") or "1").strip().lower() in ("0", "false", "no", "off"):
        return base
    path = _STATE.get("path") or ""
    if not path:
        return base
    now = time.monotonic()
    if now - _FLOOR["checked"] >= _CACHE_S:
        _FLOOR["checked"] = now
        # the marker counts as the peers read it (writer alive, younger than the cap): a leaked marker never relaxes the host for good
        _FLOOR["ns"] = int(_f(ENV_DEADLINE_S, DEFAULT_DEADLINE_S) * 1e9) if (os.path.exists(path) and read() is not None) else 0
    return max(base, int(_FLOOR["ns"]))


def _say(ns: int, why: str) -> None:
    if _FLOOR["said"] == ns:
        return
    _FLOOR["said"] = ns
    if ns:
        logger.info("%s DONE-FLOOR ON (%s): the host's captured DONE / partial-arrival waits wait at least %.0f s (d_state[FORMHP_DSTATE_DEADLINE_NS]) "
                    "until the warm phases' verdict, not their serving deadline -- a slow first round (cold kernel builds, sleeping peers) is "
                    "waited for, not a lost boot; %s=0 = off (formhp-bootwindow-1220)", MARK, why, ns / 1e9, ENV_DONE)
    else:
        logger.info("%s DONE-FLOOR OFF (%s): the host's DONE / partial-arrival waits are back on their serving deadline", MARK, why)


def register_state(state) -> None:
    """A window state (``formhp_graph_window.GraphState``) that the floor reaches; it takes the current floor at once. Never raises."""
    try:
        _states().add(state)
        sync_state(state, "a window state born in the boot window")
    except Exception:  # noqa: BLE001 -- the floor never breaks the window's construction
        logger.exception("%s: could not register a window state for the DONE floor", MARK)


def sync_state(state, why: str = "replay") -> None:
    """Write the floor into ``state`` when it differs from what the state holds (a device fill, no host read). Never raises."""
    try:
        ns = host_floor_ns()
        if int(getattr(state, "floor_ns", 0) or 0) != ns:
            state.set_deadline_floor(ns)
            _say(ns, why)
    except Exception:  # noqa: BLE001
        logger.exception("%s: the DONE floor could not be written", MARK)


def sync_all(why: str) -> None:
    """Every registered window state to the current floor (the cache dropped: the marker was just published / withdrawn)."""
    _FLOOR["checked"] = 0.0
    for st in list(_states()):
        sync_state(st, why)


def reset_for_tests() -> None:
    _STATE.update(opened=0.0, path="", checked=0.0, booting=False, said=False)
    _FLOOR.update(checked=0.0, ns=0, said=None)
