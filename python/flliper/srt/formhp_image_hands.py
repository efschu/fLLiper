# SPDX-License-Identifier: Apache-2.0
"""formhp-image-phase-1129 (386), step 3b of the image phase: the HANDS -- what ``formhp_image_exec.ImagePhaseExec`` does to the real server.

Each hand is one call into a component that already does that thing for the text server (nothing is rebuilt here):

  free_mib        ``torch.cuda.empty_cache()`` + the vram component's one reading place (``formhp_vram_mapper.frei``): the DRIVER's free bytes
                  -- the image part allocates from the driver, and its own ``load(budget_mib=)`` checks ``mem_get_info``.
  sources         the room the Hauptverteiler may still lend (``formhp_chunk_fit.room_ceiling_bytes`` - what is lent) and the census of the
                  host's dense weights (``formhp_pf2b_swapbuild.dense_need`` over every layer with a noted stage site; routers / shared
                  experts stay, as in a PF2b episode): mirrored in host RAM (a PF2b episode gave them once) / the rest (spill file).
  exchange_hold   ``formhp_pf2b_swapbuild.bufswap_hold`` / ``BufSwapHost.hold_for_pf2b(False)``: the continuous expert exchange launches
  exchange_idle   nothing and its loads in flight are drained (the same guard a PF2b place swap takes).
  room_ask        ``ChunkFit.lend_extern("image-phase", need)``: the Hauptverteiler decides the room, the arena executes.
  room_back       ``formhp_scheduler_hooks.handback_tick``: today's give-back (no prefill waits -> pass_end -> prefill-done -> room(cap, 0)).
  dense_release   ``DenseFree.release(tensors, episode, spill=)``: ONE release -- the mirrored block and, for what is still missing, whole
  dense_reload    layers of the rest (the highest layers first) into ``formhp_dense_spill.SpillFile`` in the server's writable store on the NVMe; ``reload()``.
  book            ``formhp_vram_ledger.hold("image part", MiB)``; once an image model was loaded in this process its residue stays booked
                  (384 MiB measured: CUDA kernels + a small allocator reserve that ``unload()`` keeps).
  model_*         ``flliper.multimodal_gen.inprocess.InProcessImageModel.from_env`` (contract: multimodal_gen/INPROCESS.md): never
                  ``distributed=True``; the need is the DRIVER view ``max(driver_load_peak_mib, driver_run_peak_mib)``.

``available(sched)`` says by name what is missing (no KVELASTIC executor, no armed household, no chunk fit) -- the intake refuses with it.
``FLLIPER_FORMHP_IMAGE_PHASE_MODEL=0``: the hands are built without the image part (dry phases only).

Third-party projects: none new -- the hands only call what is there (the memory book, KV-Elastic, DenseFree, the exchange's executor, the ledger) and the
image part (multimodal_gen)."""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional, Tuple

from flliper.srt import formhp_image_exec as IX
from flliper.srt import formhp_image_phase as IP

logger = logging.getLogger(__name__)

MARK = IP.MARK
MIB = 1 << 20
MODEL_ENV = "FLLIPER_FORMHP_IMAGE_PHASE_MODEL"
LEDGER_NAME = "image part"
#: (416) the Hauptverteiler's consumer name of the image part's room (another consumer names its own: ``RealHands.set_consumer``)
ROOM_CONSUMER = "image-phase"
#: (392) the dense weights that are OFF the card for the phase, booked like the room's rows (a lent scope with the ledger's room prefix: the entries'
#: use is less by it -- ``booked = entries - room + uses``). Device Z1E28: "OVERBOOKED card=0 role=host: booked 35990 MiB > NVML total 32607
#: MiB by 3383 MiB (a hold of 'image part' made it so; open scopes={'chunk room lent (held)': 12571, 'image part': 17576})" -- the image part was booked
#: on top of 4546 MiB of dense weights that had left the card.
LEDGER_DENSE_OUT = "chunk room lent: dense weights out (image phase)"
#: (399) the way back waits until the room's hand-back has closed (every displaced expert on the card again); 0 = the way back of before
SETTLE_ENV = "FLLIPER_FORMHP_IMAGE_PHASE_SETTLE"
#: the longest the step waits for a live side read to end before it leaves the return to the ticks
SETTLE_SIDE_WAIT_MS = 2000.0


def settle_on() -> bool:
    return str(os.environ.get(SETTLE_ENV, "1") or "1").strip().lower() not in ("0", "false", "off", "no")


#: (394) the FIRST image after a server start needs more than the warm figures of the image part's ``need_mib``: its kernels are loaded / built and
#: the fast paths' self checks compute the reference beside the fast way. Device Z1E29 30.11.: the card stood at 32109 MiB used (498 MiB free)
#: in one 100 ms sample of the first image, at 31317-31789 MiB in the four later 1024 x 1024 ones -- inside the hard line, by 98 MiB. The image
#: part's session (30.11.) names 800 MiB until it has measured the figure; a field ``driver_first_run_extra_mib`` in ``need_mib`` wins when
#: the image part carries one. 0 = the warm figures for every image.
FIRST_EXTRA_ENV = "FLLIPER_FORMHP_IMAGE_PHASE_FIRST_EXTRA_MIB"
FIRST_EXTRA_MIB = 800.0


def first_extra_mib() -> float:
    try:
        return max(0.0, float(os.environ.get(FIRST_EXTRA_ENV, "") or FIRST_EXTRA_MIB))
    except ValueError:
        return FIRST_EXTRA_MIB
#: what a release really gives the DRIVER, as a share of the tensors' nominal bytes: it unmaps whole 2-MiB granules inside the tensors' union,
#: tensors below a granule give nothing, and an allocation a tensor fills wholly keeps one granule mapped (389). Device Z1E26 30.11.:
#: planned 6095 MiB -> 5804 at the driver (0.952), a PF2b episode's block 2641 -> 2530 (0.958); a phase missed its need by
#: 61 MiB while the plan counted nominal bytes. The figure starts at REAL_RATIO and follows the LOWEST share a release of this boot measured
#: (``RealHands.real_ratio``); REST_SLACK_MIB goes on top of what the rest layers are asked for.
REAL_RATIO = 0.94
REST_SLACK_MIB = 64.0


#: (387) every released dense tensor is summed before it leaves and after it is back (default ON while the phase is new at the device; 0 = off).
#: An instrument: it names, it never repairs.
VERIFY_ENV = "FLLIPER_FORMHP_IMAGE_PHASE_VERIFY"
VERIFY_STATS: Dict[str, float] = {"runs": 0, "tensors": 0, "differ": 0, "ms": 0.0}


def verify_on() -> bool:
    return str(os.environ.get(VERIFY_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def checksum(t: Any, chunk_bytes: int = 64 << 20) -> int:
    """A wrap-around int64 sum over the tensor's bytes, in chunks (no temporary larger than a chunk on a card that is full)."""
    import torch

    u8 = t.detach().reshape(-1).view(torch.uint8)
    n = int(u8.numel())
    total = 0
    step = max(8, int(chunk_bytes) // 8 * 8)
    for a in range(0, n, step):
        part = u8[a: a + step]
        m = int(part.numel()) // 8 * 8
        if m:
            total += int(part[:m].view(torch.int64).sum().item())
        if m < int(part.numel()):
            total += int(part[m:].to(torch.int64).sum().item())
    return total & 0xFFFFFFFFFFFFFFFF


#: (390) where the image part's extra Python packages lie in the server container (multimodal_gen/requirements-bild.txt, a read-only bind);
#: appended at the END of the search path when the image part is first asked -- nothing of the server image is shadowed (the "--no-deps" rule)
EXTRA_SITE_ENV = "FLLIPER_IMAGE_EXTRA_SITE"
EXTRA_SITE_DEFAULT = "/opt/flliper/pictures"
#: the image part's own kernel cache (a directory that outlives the container); set for the duration of its calls only
IMAGE_TRITON_ENV = "FLLIPER_IMAGE_TRITON_CACHE_DIR"


def add_extra_site() -> str:
    """The image part's package directory at the END of ``sys.path`` (once). -> the directory, "" when there is none."""
    import sys

    d = str(os.environ.get(EXTRA_SITE_ENV, "") or EXTRA_SITE_DEFAULT)
    if not d or not os.path.isdir(d):
        return ""
    if d not in sys.path:
        sys.path.append(d)
    return d


class image_env:
    """The environment of the image part's calls, and only of them: its kernel cache directory (the server image sets TRITON_CACHE_DIR to a
    directory that dies with the container: the first image after every boot would compile for ~9 s, measured)
    and no reach to the hub. Restored on exit -- the text server's own environment is what it was."""

    KEYS = ("TRITON_CACHE_DIR", "HF_HUB_OFFLINE")

    def __enter__(self) -> "image_env":
        self.old = {k: os.environ.get(k) for k in self.KEYS}
        d = str(os.environ.get(IMAGE_TRITON_ENV, "") or "")
        if d and os.path.isdir(os.path.dirname(d.rstrip("/")) or "/"):
            try:
                os.makedirs(d, exist_ok=True)
                os.environ["TRITON_CACHE_DIR"] = d
            except OSError:
                pass
        os.environ["HF_HUB_OFFLINE"] = "1"
        return self

    def __exit__(self, *exc: Any) -> None:
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def model_on() -> bool:
    return str(os.environ.get(MODEL_ENV, "1") or "1").strip().lower() not in ("0", "false", "no", "off")


def _parts(sched: Any) -> Dict[str, Any]:
    """The components of this process the hands call (None where one is missing)."""
    out: Dict[str, Any] = {"ex": None, "hh": None, "fit": getattr(sched, "_formhp_chunk_fit", None), "df": None, "drv": None, "model": None}
    try:
        from flliper.srt import formhp_kv_elastic as KE

        out["ex"] = KE.installed()
    except Exception:  # noqa: BLE001
        pass
    try:
        from flliper.srt import formhp_vram_haus as VH

        out["hh"] = VH.get(0) if VH.enabled() else None
    except Exception:  # noqa: BLE001
        pass
    try:
        from flliper.srt import formhp_pf2b_densefree as DF

        out["df"] = DF.get()
    except Exception:  # noqa: BLE001
        pass
    try:
        from flliper.srt import formhp_pf2b_swapbuild as SB

        out["drv"] = SB._ING.get("driver") or getattr(out["ex"], "lendack_drv", None)
    except Exception:  # noqa: BLE001
        out["drv"] = getattr(out["ex"], "lendack_drv", None)
    try:
        out["model"] = sched.tp_worker.model_runner.model
    except Exception:  # noqa: BLE001
        pass
    return out


def available(sched: Any) -> Tuple[bool, str]:
    """Can this process run an image phase? -> (yes, the reason when not)."""
    p = _parts(sched)
    if p["ex"] is None:
        return False, "no KVELASTIC executor in this process (the 5090's expert rows cannot be lent)"
    if p["hh"] is None:
        return False, "no VRAM household armed for card 0 (the Hauptverteiler decides the room)"
    if p["fit"] is None or not callable(getattr(p["fit"], "lend_extern", None)):
        return False, "no chunk fit with lend_extern on this scheduler"
    return True, ""


class RealHands:
    """The hands over the real components. ``hands()`` gives the callables ``ImagePhaseExec`` takes."""

    def __init__(self, sched: Any):
        self.sched = sched
        self.phase_no = 0
        self.spill: Any = None
        self.spill_why = ""
        self.image_model: Any = None
        self.loaded_once = False
        self.residue_mib = 0.0
        self.first_image_done = False          # (394) no image of this process has been computed yet: the first one's need carries FIRST_EXTRA
        self.last_need: Dict[str, Any] = {}
        self.real_ratio = REAL_RATIO      # the lowest share of the nominal bytes a release of this boot gave the driver (never above REAL_RATIO)
        self.last_dense: Any = None
        # (416) who the phase is for: the Hauptverteiler's consumer name of the room and the ledger's name of the booking
        self.consumer = ROOM_CONSUMER
        self.ledger_name = LEDGER_NAME

    def set_consumer(self, consumer: str = "", ledger_name: str = "") -> None:
        """(416) The next phase is for ``consumer`` (``formhp_vram_yield``: another user of the card); no argument = the image part."""
        self.consumer = str(consumer or ROOM_CONSUMER)
        self.ledger_name = str(ledger_name or LEDGER_NAME)

    # -- readings ---------------------------------------------------------------------------------------------------------------------
    def free_mib(self) -> float:
        import torch

        try:
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 -- the reading below is what counts
            pass
        f = None
        try:
            from flliper.srt import formhp_vram_mapper as VM

            f = VM.frei(0, "image phase")
        except Exception:  # noqa: BLE001
            f = None
        if f is None:
            f = torch.cuda.mem_get_info()[0] / MIB
        return float(f)

    def _dense_census(self) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[int, Dict[str, Any]]]:
        """-> (every releasable dense tensor, the ones with a host mirror, the rest by layer). Empty when DenseFree is not installed."""
        p = _parts(self.sched)
        df, model = p["df"], p["model"]
        if df is None or model is None:
            return {}, {}, {}
        from flliper.srt import formhp_pf2b_swapbuild as SB
        from flliper.srt.formhp_pf2b_shells import layer_of

        layers = sorted({int(l) for l in (layer_of(q) for q in SB.host_site_paths(model)) if l is not None})
        if not layers:
            return {}, {}, {}
        srcs = dict(SB.dense_need(model, {1: layers}, moe_dense=False)[1])
        has = getattr(df, "mirrored", None)
        mirrored = {k: t for k, t in srcs.items() if callable(has) and has(k)}
        rest: Dict[int, Dict[str, Any]] = {}
        for k, t in srcs.items():
            if k in mirrored:
                continue
            l = layer_of(k.rsplit("/", 1)[0])
            rest.setdefault(int(l) if l is not None else -1, {})[k] = t
        return srcs, mirrored, rest

    @staticmethod
    def _mib(ts: Dict[str, Any]) -> float:
        return float(sum(int(t.numel()) * int(t.element_size()) for t in ts.values())) / MIB

    def _real_mib(self, ts: Dict[str, Any]) -> float:
        """What a release of ``ts`` is expected to give the DRIVER (see REAL_RATIO): the figure the plan and the layer choice count with."""
        return self._mib(ts) * float(self.real_ratio)

    def sources(self) -> List[IP.Source]:
        p = _parts(self.sched)
        ex = p["ex"]
        lend = rows_rest = 0.0
        try:
            from flliper.srt.formhp_chunk_fit import extern_room_ceiling_bytes, room_ceiling_bytes

            held = int(getattr(ex, "transient", 0) or 0)
            pass_top = int(room_ceiling_bytes(ex))
            lend = max(0, pass_top - held) / MIB
            # (391) above a pass's ceiling: the rows kept for the decoding seats -- a paused server can give them (the source 'experts-rest')
            rows_rest = max(0, int(extern_room_ceiling_bytes(ex)) - max(pass_top, held)) / MIB
        except Exception as exc:  # noqa: BLE001 -- named once; the plan then has no room to count on
            logger.warning("%s the room ceiling could not be read (%s: %s): the plan counts no expert rows", MARK, type(exc).__name__, str(exc)[:120])
        mirrored_mib = rest_mib = layer_mib = 0.0
        try:
            _all, mirrored, rest = self._dense_census()
            mirrored_mib = self._real_mib(mirrored)
            per = [self._real_mib(ts) for ts in rest.values()]
            rest_mib = float(sum(per))
            layer_mib = rest_mib / len(per) if per else 0.0
        except Exception as exc:  # noqa: BLE001 -- named; the plan then counts no dense weights
            logger.warning("%s the dense census could not be taken (%s: %s): the plan counts no dense weights", MARK, type(exc).__name__, str(exc)[:160])
        return IP.host_sources(lend_cap_mib=lend, dense_mirror_mib=mirrored_mib, dense_rest_mib=rest_mib, dense_layer_mib=layer_mib,
                               arena_rest_mib=rows_rest, arena_rest_built=True)

    # -- the exchange -----------------------------------------------------------------------------------------------------------------
    def exchange_hold(self, on: bool) -> None:
        drv = _parts(self.sched)["drv"]
        if on:
            from flliper.srt import formhp_pf2b_swapbuild as SB

            SB.bufswap_hold(drv)
            return
        bx = getattr(drv, "_bufswap", None) if drv is not None else None
        if bx is not None and callable(getattr(bx, "hold_for_pf2b", None)):
            bx.hold_for_pf2b(False, "image phase over")

    def exchange_idle(self) -> bool:
        from flliper.srt import formhp_pf2b_swapbuild as SB

        return SB.bufswap_hold(_parts(self.sched)["drv"]) is None

    # -- the room ---------------------------------------------------------------------------------------------------------------------
    def room_ask(self, need_mib: float, full_arena: bool = False) -> float:
        fit = _parts(self.sched)["fit"]
        held, note = fit.lend_extern(self.consumer, int(float(need_mib) * MIB), full_arena=bool(full_arena))
        self.last_room_note = note
        return float(held) / MIB

    def room_back(self) -> None:
        ex = _parts(self.sched)["ex"]
        if ex is None or int(getattr(ex, "transient", 0) or 0) <= 0:
            return
        from flliper.srt import formhp_scheduler_hooks as SH

        did = SH.handback_tick(self.sched, ex)
        logger.info("%s room back: the hand-back tick answered %r (room now %d MiB; the rows and their experts return by the ticks that follow)", MARK,
                    did, int(getattr(ex, "transient", 0) or 0) // MIB)

    def room_settle(self) -> Dict[str, Any]:
        """formhp-image-settle-1130 (399) THE WAY BACK'S LAST STEP: the open hand-back of the phase's room is DRIVEN TO ITS END here, on the scheduler
        thread, before the text server goes on.

        Device Z1E33 30.11. (chat requests, a text request right behind each image): the phase displaced 4750 experts of the 5090
        onto the CPU copy ("FORMHP-LEND-VICTIMS why=room victims=4750 partner=0 cpu=4750"), ``room_back`` only STARTED the give-back, the text
        request's prefill asked for a KV grow while the fill was copying ("ElasticRefused: the fill thread is finishing a batch"), the decode's own
        gate let go after 3.5 ms ("GATE RELEASED ... why=fill-held: a KV grow that the fill refused waits for its retry") and the decode ran with
        lent_pending=4750 -- "FORMHP-TIER-HITS ... cpu=29774" of 200160 (14.9 %; 9-31 % in the windows behind seven images, 1.03 % of the boot),
        the return closed 17.9 s later with 2452 of 4750 back. Undisturbed the same return takes 2.7 s ("ROOM-HANDBACK ms=2692.6 ...
        lent_back=4760"). No CPU expert in the decode.

        What runs: the executor's own gate, the one a decode batch waits at (``HostKvElastic.handback_gate``: side result -> the room's second
        phase -> map-up commit -> fill copy -> land, on events), with the hand-back tick as its room step; nothing is asked of it that the decode
        launch does not ask. It runs once per hand-back record, so the decode's gate finds this one served. A side read that is live is waited
        for (bounded); a return that does not close inside the gate's own brake is NAMED and left to the ticks, as before -- this step never
        fails the way back. -> what happened, for the phase's line. ``FLLIPER_FORMHP_IMAGE_PHASE_SETTLE=0`` = the way back of before."""
        import time

        out: Dict[str, Any] = {"closed": True, "ms": 0.0, "why": "nothing open"}
        if not settle_on():
            out["why"] = f"switched off ({SETTLE_ENV}=0)"
            return out
        ex = _parts(self.sched)["ex"]
        if ex is None:
            return out
        from flliper.srt import formhp_scheduler_hooks as SH

        t0 = time.monotonic()
        while SH.side_read_live() and (time.monotonic() - t0) * 1e3 < SETTLE_SIDE_WAIT_MS:
            time.sleep(0.005)
        if SH.side_read_live():
            out.update(closed=getattr(ex, "_handback", None) is None, ms=(time.monotonic() - t0) * 1e3, why="a side read stayed live: not driven")
        else:
            if getattr(ex, "_handback", None) is None and int(getattr(ex, "transient", 0) or 0) > 0:
                SH.handback_tick(self.sched, ex)      # 'room back' was held: the give-back starts now
            res = None
            if getattr(ex, "_handback", None) is not None:
                res = ex.handback_gate(room_step=lambda: SH.handback_tick(self.sched, ex))
            closed = getattr(ex, "_handback", None) is None
            out.update(closed=closed, ms=(time.monotonic() - t0) * 1e3,
                       why=("nothing open" if res is None and closed else "the gate did not take it" if res is None else str(res.get("why"))),
                       stage="-" if res is None else str(res.get("stage")), rounds=0 if res is None else int(res.get("rounds", 0) or 0))
        log = logger.info if out["closed"] else logger.warning
        log("%s experts back: the room's hand-back is %s after %.0f ms (gate: %s, stage %s, %d round(s); room now %d MiB) -- the text server goes on "
            "%s", MARK, "CLOSED" if out["closed"] else "STILL OPEN", out["ms"], out["why"], out.get("stage", "-"), int(out.get("rounds", 0)),
            int(getattr(ex, "transient", 0) or 0) // MIB,
            "with every displaced expert on the card again" if out["closed"] else "while the return goes on by the ticks (the decode's gate is the net)")
        return out

    # -- the dense weights ------------------------------------------------------------------------------------------------------------
    def _spill_dirs(self) -> List[str]:
        """Where the spill file may be made, in order: the switch, the server's writable store on the NVMe (``FLLIPER_FORMHP_CPU_STORE_DIR``:
        a read-write bind of the XFS the form files lie on), the form cache's own directory. Device Z1E23 30.11.: the model directory
        with ``.formcache`` is bound READ-ONLY into the container ("[Errno 30] Read-only file system") -- the store is the writable place."""
        out: List[str] = []
        try:
            from flliper.srt import formhp_dense_spill as SP

            out.append(os.environ.get(SP.DIR_ENV, "") or "")
        except Exception:  # noqa: BLE001
            pass
        try:
            from flliper.srt.environ import envs

            out.append(str(envs.FLLIPER_FORMHP_CPU_STORE_DIR.get() or "").strip())
        except Exception:  # noqa: BLE001
            pass
        try:
            path = str(getattr(getattr(_parts(self.sched)["drv"], "form_marlin", None), "path", "") or "")
            out.append(os.path.dirname(path) if path else "")
        except Exception:  # noqa: BLE001
            pass
        seen: List[str] = []
        for d in out:
            if d and d.lower() != "off" and d not in seen:
                seen.append(d)
        return seen

    def _spill_file(self) -> Any:
        if self.spill is not None or self.spill_why:
            return self.spill
        from flliper.srt import formhp_dense_spill as SP

        tried: List[str] = []
        for d in self._spill_dirs():
            try:
                self.spill = SP.SpillFile(d)
                return self.spill
            except Exception as exc:  # noqa: BLE001 -- the next place
                tried.append(f"{d}: {type(exc).__name__}: {str(exc)[:80]}")
        # named once: without the file the rest layers stay on the card (never a second host mirror)
        self.spill_why = "; ".join(tried) or "no directory is configured"
        logger.warning("%s no spill file (%s): dense weights without a host mirror stay on the card", MARK, self.spill_why)
        return None

    def dense_release(self, mirrored: bool, rest_mib: float) -> float:
        df = _parts(self.sched)["df"]
        if df is None:
            return 0.0
        _all, mir, rest = self._dense_census()
        sel: Dict[str, Any] = dict(mir) if mirrored else {}
        spill = None
        if float(rest_mib) > 0.0 and rest:
            spill = self._spill_file()
            if spill is not None:
                want = float(rest_mib) + REST_SLACK_MIB
                got = 0.0
                for layer in sorted(rest, reverse=True):          # the highest layers first: one fixed order, so the file is written once
                    if got >= want:
                        break
                    sel.update(rest[layer])
                    got += self._real_mib(rest[layer])
        if not sel:
            return 0.0
        self.phase_no += 1
        self._sums = {}
        if verify_on():
            import time

            t0 = time.perf_counter()
            try:
                self._sums = {k: (t, checksum(t)) for k, t in sel.items()}
            except Exception as exc:  # noqa: BLE001 -- an instrument
                self._sums = {}
                logger.warning("%s VERIFY not taken before the release (%s: %s)", MARK, type(exc).__name__, str(exc)[:120])
            VERIFY_STATS["ms"] += (time.perf_counter() - t0) * 1e3
        rep = df.release(sel, episode=-self.phase_no, spill=spill)
        self.last_dense = rep
        nominal = self._mib(sel)
        # what the driver got is DenseFree's PHYS figure when it was read, else its count of what was unmapped
        got = float((getattr(df, "last_phys", None) or {}).get("driver_mib", rep.released_mib)) if float(rep.released_mib) > 0.0 else 0.0
        if nominal >= 256.0 and got > 0.0:
            self.real_ratio = max(0.5, min(self.real_ratio, got / nominal))
        self._book_dense_out(got)
        return float(rep.released_mib)

    def _book_dense_out(self, mib: float) -> None:
        """(392) the ledger is told what left the card (see LEDGER_DENSE_OUT) and when it is back (0). An instrument beside the release: named, never raised."""
        try:
            from flliper.srt import formhp_vram_ledger as VL

            VL.hold(LEDGER_DENSE_OUT, max(0.0, float(mib)), lent=True)
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s the dense weights' leave (%.0f MiB) could not be booked (%s: %s)", MARK, float(mib), type(exc).__name__, str(exc)[:120])

    def dense_reload(self) -> None:
        df = _parts(self.sched)["df"]
        if df is None:
            return
        rep = df.reload()
        if getattr(df, "resident", True):
            self._book_dense_out(0.0)          # (392) home again: the entries' use is whole
        sums = getattr(self, "_sums", None) or {}
        if sums and getattr(df, "resident", True):
            import time

            t0 = time.perf_counter()
            bad: List[str] = []
            try:
                for k, (t, want) in sums.items():
                    if checksum(t) != want:
                        bad.append(k)
            except Exception as exc:  # noqa: BLE001 -- an instrument
                logger.warning("%s VERIFY not taken after the reload (%s: %s)", MARK, type(exc).__name__, str(exc)[:120])
                bad = []
            ms = (time.perf_counter() - t0) * 1e3
            VERIFY_STATS["runs"] += 1
            VERIFY_STATS["tensors"] += len(sums)
            VERIFY_STATS["differ"] += len(bad)
            VERIFY_STATS["ms"] += ms
            (logger.error if bad else logger.info)(
                "%s VERIFY phase=%d tensors=%d differ=%d source=%s ms=%.0f%s (every dense tensor of the release summed before it left and after it "
                "came back; %s=0 = off)", MARK, self.phase_no, len(sums), len(bad), getattr(rep, "source", "-"), ms,
                f" FIRST {bad[0]}" if bad else "", VERIFY_ENV)
            self._sums = {}

    # -- the booking ------------------------------------------------------------------------------------------------------------------
    def book(self, mib: float) -> None:
        from flliper.srt import formhp_vram_ledger as VL

        if self.ledger_name != LEDGER_NAME:
            # (416) a phase for another user of the card: its own entry, gone at 0 (the image part's standing residue is not this phase's)
            VL.hold(self.ledger_name, max(0.0, float(mib)))
            return
        VL.hold(LEDGER_NAME, max(float(mib), self.residue_mib if self.loaded_once else 0.0))

    # -- the image part ---------------------------------------------------------------------------------------------------------------
    def _model(self) -> Any:
        if self.image_model is None:
            if not model_on():
                raise RuntimeError(f"{MARK}: the image part is switched off in this server ({MODEL_ENV}=0): dry phases only")
            import torch

            add_extra_site()
            with image_env():
                from flliper.multimodal_gen.inprocess import InProcessImageModel

                self.image_model = InProcessImageModel.from_env(device_index=int(torch.cuda.current_device()))
        return self.image_model

    def model_need_mib(self, width: int, height: int, reference_images: int = 0) -> float:
        # (401) an edit: the image part adds what its reference images cost (``reference_images`` only when there are any -- an image part
        # without the argument keeps answering text-to-image)
        refs = max(0, int(reference_images or 0))
        m = self._model()
        need = dict(m.need_mib(int(width), int(height), reference_images=refs) if refs else m.need_mib(int(width), int(height)))
        self.last_need = need
        self.residue_mib = float(need.get("driver_residue_after_unload_mib", 0.0) or 0.0)
        # the Hauptverteiler counts against the driver: the larger of the two driver peaks (INPROCESS.md); the torch view only when a model
        # without the driver fields answers
        drv = max(float(need.get("driver_load_peak_mib", 0.0) or 0.0), float(need.get("driver_run_peak_mib", 0.0) or 0.0))
        if drv <= 0.0:
            return float(need.get("total_mib", 0.0))
        if not self.first_image_done:
            own = need.get("driver_first_run_extra_mib")          # (394) the image part's own figure, once it has one
            drv += max(0.0, float(own)) if own is not None else first_extra_mib()
        return drv

    def model_load(self) -> Any:
        m = self._model()
        if getattr(m, "loaded", False):
            return None
        with image_env():
            out = m.load()
        self.loaded_once = True
        logger.info("%s image model loaded: %s", MARK, {k: out.get(k) for k in ("seconds", "allocated_mib", "reserved_mib", "peak_allocated_mib",
                                                                               "driver_used_mib", "driver_free_mib")} if isinstance(out, dict) else out)
        return out

    def model_output_size(self, images: Any) -> Tuple[int, int]:
        """(401) The size an edit without a size produces: the image part's own rule (its ``output_size`` reads the image header only)."""
        with image_env():
            w, h = self._model().output_size(list(images))
        return int(w), int(h)

    def model_generate(self, prompt: str, width: int, height: int, **kw: Any) -> Any:
        # (401) ``size_from_reference``: the client named no size -- the image part is called WITHOUT one and follows its reference image
        # (the phase was planned with ``model_output_size``, the same rule)
        follow = bool(kw.pop("size_from_reference", False))
        with image_env():
            if follow:
                out = self._model().generate(prompt, **kw)
            else:
                out = self._model().generate(prompt, width=int(width), height=int(height), **kw)
        self.first_image_done = True           # (394) the kernels are in the process now: the warm figures from here on
        # (405) the image part's facts per pipeline stage, in the server's own log (its logger may not reach it): the line two processes
        # are compared by when the same request gives different images
        tr = out.get("trace") if isinstance(out, dict) else None
        if tr:
            logger.info("%s TRACE refs=%d seed=%s | %s", MARK, len(kw.get("images") or ()), out.get("seed"), " | ".join(str(x) for x in tr))
        return out

    def model_unload(self) -> Any:
        m = self.image_model
        if m is None or not getattr(m, "loaded", False):
            return None
        out = m.unload()
        # (392) the image model's peak is read by the ledger NOW -- with the free VRAM the card had while the model lay on it and with the booking
        # that paid it (the 'image part' hold drops in the next back step); see formhp_pf2b_densefree._ledger_window
        try:
            from flliper.srt import formhp_vram_ledger as VL

            VL.close_window("image model unloaded")
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return out

    def hands(self) -> IX.Hands:
        return IX.Hands(self.free_mib, self.sources, self.exchange_hold, self.exchange_idle, self.room_ask, self.room_back, self.dense_release,
                        self.dense_reload, self.book, self.model_need_mib, self.model_load, self.model_generate, self.model_unload, room_settle=self.room_settle,
                        model_output_size=self.model_output_size, set_consumer=self.set_consumer)


def build(sched: Any) -> IX.Hands:
    """The factory ``formhp_image_sched`` calls once per scheduler (the answering rank)."""
    ok, why = available(sched)
    if not ok:
        raise RuntimeError(f"{MARK}: {why}")
    rh = RealHands(sched)
    sched.__dict__["_image_phase_hands"] = rh
    return rh.hands()
