# SPDX-License-Identifier: Apache-2.0
"""formhp-image-phase-1129 (381), step 1 -- the PURE core of the image phase (no torch, no CUDA, no side effect; wired to nothing yet).

On request the server frees memory of a card and computes nothing meanwhile; when the other process has ended it goes on.
Layers and experts make the room: they go into the ring in host memory,
and to the NVMe disk where the ring has no room for them;
no shutdown, no llama-swap, the same server process, so that it goes on quickly; the image part is this tree's
``multimodal_gen`` (Qwen-Image 2.1, finished 8-bit files read file -> card).

Two decisions are made here, both pure:

1. WHAT THE 5090 GIVES (:func:`plan_release`). The image part needs N MiB on the card; the card has ``free``; the hard line (near-OOM, 400 MiB) stays.
   What is missing comes from SOURCES the server already knows how to give and take back, cheapest way back first:
     * ``dense-mirrored``  the dense weights of the layers PF2b's stage cards run (``formhp_pf2b_densefree.DenseFree``: pages back to the driver,
                           addresses kept, graphs stay valid; the pinned host mirror exists). Measured Z1E22: released 2600 MiB, reload 108 ms.
     * ``experts-room``    the expert rows of the 5090 (``HostKvElastic.set_transient``: the victims fall onto the copy they have, the hand-back fills
                           every free row in one batch since (376)). The distributor's lend cap: 12578 MiB. Measured: ~80 ms per GiB on the way back.
     * ``dense-rest``      (382) the dense weights of the OTHER layers, in whole layers, as many as are missing: no host mirror (the host has no
                           3.7 GiB to pin) -- written once to a file on the NVMe, read back at the end: 3.28 GB/s measured.
   and from sources that are NAMED but not built (never planned, listed in the refusal): the rest of the expert arena above the lend cap, the draft
   model, the K/V on the card.
   THE NUMBERS OF THE DAY (account of the 5090, Z1E22): free 1119 + dense-mirrored 2600 + experts-room 12578 = 16297 MiB against a need of 15927 (the
   image server's peak at 1024 x 1024, measured with the image service) + 400 = 16327: 30 MiB short without the third source -- with it ONE
   layer's dense weights (133 MiB) close the gap. A plan that is short says so by name instead of starting a phase that would run the card dry
   (an OOM is a booking error).

2. WHO WAITS AT THE ENTRY (:class:`EntryGate`). The two phases never run together: an image request waits until no text request runs; from the moment
   an image request waits, NEW text requests wait too (it cannot starve); while the phase stands further image requests join it -- at most
   ``max_images`` of them once a text request waits (text cannot starve either); the phase ends when no image request runs or may still join.

Fremdprojekte: gesucht -- llama-swap / Ollama / LocalAI tauschen ganze Modelle (Prozess beenden, neu laden: hier ausgeschlossen); ComfyUI's
``model_management`` laedt einzelne Modelle zwischen VRAM und RAM um, kennt aber weder Experten-Zeilen noch die Graph-Adressen dieses Servers. Uebernommen
wird nichts; benutzt werden die eigenen vorhandenen Bausteine (DenseFree, Raum-Leihe, Hauptverteiler)."""

from __future__ import annotations

import dataclasses
import math
import os
from typing import Any, Dict, List, Sequence, Tuple

MARK = "FORMHP-IMAGE-PHASE"
#: ``FLLIPER_FORMHP_IMAGE_PHASE`` (default ON): the image phase exists; 0 = image requests are refused by name
ENV = "FLLIPER_FORMHP_IMAGE_PHASE"
#: the free bytes that stay on the card behind the image part (VRAM rule 24.10.: hard is only near-OOM, 400 MiB)
HARD_LINE_MIB = 400.0
#: image requests that may join a standing phase once a text request waits (``FLLIPER_FORMHP_IMAGE_PHASE_MAX_IMAGES``)
MAX_IMAGES_ENV = "FLLIPER_FORMHP_IMAGE_PHASE_MAX_IMAGES"
MAX_IMAGES_DEFAULT = 8
#: measured ways back, ms per GiB (Z1E22 29.11.: dense reload 108 ms for 2600 MiB; hand-back fill 455-868 ms for 5.9-10.6 GiB)
DENSE_MIRROR_BACK_MS_PER_GIB = 42.0
ROOM_BACK_MS_PER_GIB = 80.0
#: (382) the spill file's way back: the NVMe read measured on the form cache's filesystem (29.11., formhp_dense_spill.SpillFile, O_DIRECT, 64-MiB
#: transfers: 2048 MiB read in 654 ms = 3.28 GB/s, written in 1210 ms = 1.77 GB/s, the host's page cache unchanged) + the H2D of the mirror's way
DENSE_FILE_BACK_MS_PER_GIB = 327.0 + DENSE_MIRROR_BACK_MS_PER_GIB


def enabled() -> bool:
    return str(os.environ.get(ENV, "1")).strip().lower() not in ("0", "false", "off", "no", "")


def max_images() -> int:
    try:
        return max(1, int(float(os.environ.get(MAX_IMAGES_ENV, "") or MAX_IMAGES_DEFAULT)))
    except (TypeError, ValueError):
        return MAX_IMAGES_DEFAULT


@dataclasses.dataclass(frozen=True)
class Source:
    """Something the 5090 can give for the pause. ``divisible``: any part of it can be given (rows); else all or nothing. ``built``: the server has the
    way out AND the way back today -- an unbuilt source is never planned, only named."""

    name: str
    mib: float
    back_ms_per_gib: float
    divisible: bool = False
    built: bool = True
    how: str = ""
    unit_mib: float = 0.0        # a divisible source gives whole units of this size (a layer's dense weights); 0 = any amount
    rank: int = 0                # (391) planned after every source of a lower rank, whatever its price (the decode's hottest rows leave last)


@dataclasses.dataclass(frozen=True)
class Step:
    name: str
    mib: float
    back_ms: float
    unit_mib: float = 0.0        # the source's unit (0 = none)

    @property
    def units(self) -> int:
        """Whole units of the source this step takes (a layer count); 0 for a source without a unit."""
        return int(round(self.mib / self.unit_mib)) if self.unit_mib > 0.0 else 0


@dataclasses.dataclass(frozen=True)
class ReleasePlan:
    need_mib: float
    free_mib: float
    line_mib: float
    steps: Tuple[Step, ...]
    short_mib: float
    unbuilt: Tuple[Source, ...]

    @property
    def ok(self) -> bool:
        return self.short_mib <= 0.0

    @property
    def release_mib(self) -> float:
        return float(sum(s.mib for s in self.steps))

    @property
    def back_ms(self) -> float:
        return float(sum(s.back_ms for s in self.steps))

    def mib_of(self, name: str) -> float:
        return float(sum(s.mib for s in self.steps if s.name == name))

    def units_of(self, name: str) -> int:
        return int(sum(s.units for s in self.steps if s.name == name))

    def line(self) -> str:
        steps = " + ".join(f"{s.name} {s.mib:.0f}" for s in self.steps) or "-"
        txt = (f"{MARK} PLAN need={self.need_mib:.0f} MiB + line {self.line_mib:.0f} against free {self.free_mib:.0f}: gives {steps} = "
               f"{self.release_mib:.0f} MiB, way back priced {self.back_ms:.0f} ms")
        if self.ok:
            return txt + " -> fits"
        named = ", ".join(f"{s.name} {s.mib:.0f}" for s in self.unbuilt) or "none"
        return txt + (f" -> SHORT by {self.short_mib:.0f} MiB: no phase is started (nothing is released for a phase that cannot fit); named but not "
                      f"built: {named}")


def plan_release(need_mib: float, free_mib: float, sources: Sequence[Source], line_mib: float = HARD_LINE_MIB) -> ReleasePlan:
    """What the card gives so that ``need_mib`` fit behind ``free_mib`` with ``line_mib`` left. The built sources, lowest rank first and within
    a rank the cheapest way back first (ties by name); a divisible source gives only what is still missing, an indivisible one all of it. Pure."""
    need, free, line = max(0.0, float(need_mib)), max(0.0, float(free_mib)), max(0.0, float(line_mib))
    lack = need + line - free
    steps: List[Step] = []
    for s in sorted((x for x in sources if x.built and float(x.mib) > 0.0), key=lambda x: (int(x.rank), float(x.back_ms_per_gib), x.name)):
        if lack <= 0.0:
            break
        take = min(float(s.mib), lack) if s.divisible else float(s.mib)
        if s.divisible and float(s.unit_mib) > 0.0:       # whole units: what is missing, rounded up to the next unit, never more than the source has
            take = min(float(s.mib), math.ceil(lack / float(s.unit_mib) - 1e-9) * float(s.unit_mib))
        steps.append(Step(s.name, take, take / 1024.0 * float(s.back_ms_per_gib), float(s.unit_mib) if s.divisible else 0.0))
        lack -= take
    return ReleasePlan(need, free, line, tuple(steps), max(0.0, lack), tuple(x for x in sources if not x.built and float(x.mib) > 0.0))


def host_sources(*, lend_cap_mib: float, dense_mirror_mib: float, dense_rest_mib: float = 0.0, dense_layer_mib: float = 0.0,
                 arena_rest_mib: float = 0.0, drafter_mib: float = 0.0, kv_mib: float = 0.0, arena_rest_built: bool = False) -> List[Source]:
    """The 5090's sources from the readings the caller has (the distributor's lend cap, the dense mirror's size, the account's items).
    ``dense_layer_mib`` = one layer's dense weights: the unit the other layers' dense weights are given in ((382): only as many layers as are missing
    leave the card -- their way back is the NVMe read)."""
    return [
        Source("dense-mirrored", dense_mirror_mib, DENSE_MIRROR_BACK_MS_PER_GIB, how="formhp_pf2b_densefree.DenseFree.release / reload (host mirror)"),
        Source("experts-room", lend_cap_mib, ROOM_BACK_MS_PER_GIB, divisible=True, how="HostKvElastic.set_transient; the hand-back's fill brings them back"),
        Source("dense-rest", dense_rest_mib, DENSE_FILE_BACK_MS_PER_GIB, divisible=True, unit_mib=dense_layer_mib,
               how="the other layers' dense weights: DenseFree.release(spill=formhp_dense_spill.SpillFile) -- written to the NVMe once, read back at the end"),
        # (391) the rows a prefill pass keeps on the card for the decoding seats (the hottest experts): no decode runs in the phase, so they may
        # go -- LAST (rank 1), only for a need the three sources above do not pay (2048 x 2048), so that the text server's first rounds after
        # an ordinary phase find them where they were
        Source("experts-rest", arena_rest_mib, ROOM_BACK_MS_PER_GIB, divisible=True, built=bool(arena_rest_built), rank=1,
               how="the expert rows above a pass's lend ceiling (ChunkFit.lend_extern(full_arena=True)); the hand-back's fill brings them back"),
        Source("drafter", drafter_mib, 1000.0, built=False, how="the draft model"),
        Source("kv", kv_mib, 1000.0, built=False, how="the K/V on the card (its host copy exists)"),
    ]


class EntryGate:
    """Who waits at the entry (pure counters; the caller owns the waiting). ``text_*`` = generate requests, ``image_*`` = image requests."""

    def __init__(self, max_images_per_phase: int = 0):
        self.max_images = int(max_images_per_phase) if int(max_images_per_phase) > 0 else max_images()
        self.text_running = 0
        self.text_waiting = 0
        self.image_running = 0
        self.image_waiting = 0
        self.phase = False
        self.joined = 0              # image requests that started in the standing phase
        self.counters: Dict[str, int] = {"phases": 0, "images": 0, "text_held": 0, "image_held": 0, "capped": 0}

    # -- text ---------------------------------------------------------------------------------------------------------------------
    def text_may_start(self) -> bool:
        """A text request runs unless a phase stands or an image request waits for one (it must not starve behind a stream of text)."""
        return not self.phase and self.image_waiting == 0

    def text_waits(self) -> None:
        self.text_waiting += 1
        self.counters["text_held"] += 1

    def text_started(self, waited: bool = False) -> None:
        if waited:
            self.text_waiting = max(0, self.text_waiting - 1)
        self.text_running += 1

    def text_done(self) -> None:
        self.text_running = max(0, self.text_running - 1)

    # -- image --------------------------------------------------------------------------------------------------------------------
    def image_asks(self) -> None:
        self.image_waiting += 1

    def image_may_start(self) -> bool:
        """An image request runs when no text request runs -- and, in a standing phase with text waiting, only while the phase's share is not used."""
        if self.text_running > 0:
            return False
        if self.phase and self.text_waiting > 0 and self.joined >= self.max_images:
            return False
        return True

    def image_started(self) -> bool:
        """-> True when THIS request begins a phase (the caller releases the card before it runs)."""
        begins = not self.phase
        if begins:
            self.phase = True
            self.joined = 0
            self.counters["phases"] += 1
        self.image_waiting = max(0, self.image_waiting - 1)
        self.image_running += 1
        self.joined += 1
        self.counters["images"] += 1
        return begins

    def image_held(self) -> None:
        self.counters["image_held"] += 1
        if self.phase and self.text_waiting > 0 and self.joined >= self.max_images:
            self.counters["capped"] += 1

    def image_done(self) -> None:
        self.image_running = max(0, self.image_running - 1)

    # -- the phase's end ----------------------------------------------------------------------------------------------------------
    def phase_may_end(self) -> bool:
        """The card goes back when no image request runs and none may still join (none waits, or the phase's share is used and text waits)."""
        if not self.phase or self.image_running > 0:
            return False
        if self.image_waiting == 0:
            return True
        return self.text_waiting > 0 and self.joined >= self.max_images

    def phase_ended(self) -> None:
        self.phase = False
        self.joined = 0

    def state(self) -> Dict[str, Any]:
        return {"phase": self.phase, "text_running": self.text_running, "text_waiting": self.text_waiting, "image_running": self.image_running,
                "image_waiting": self.image_waiting, "joined": self.joined, **self.counters}
