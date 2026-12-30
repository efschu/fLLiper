# SPDX-License-Identifier: Apache-2.0
"""formhp_pf2b_v100probe -- formhp-pf2b-v100probe-1124 (143): ONE WHOLE LAYER computed on a V100 alone, measured at the member's boot.

Why (the V100 as stage cards of the layer-bound PF2b):
a stage card computes its layers alone, every expert of a stage layer on the
card. What a V100 needs for ONE such layer -- and how long it takes -- was not measured anywhere: the planner's profile has the GDN part of a layer
(formhp_pf2b_stages.SEED, bench of 08.11.: 8.2 ms at 2048 rows) and the card's expert work as an OWNER over all layers, not a layer's whole MoE.

Nothing new is built for it; the probe only orders what is there:
  * a 1Cat expert call covers ONE arena view = at most 128 experts (formhp_v100_experts.MAX_EXPERTS_PER_LAYER; this boot: 96..101 rows a layer), so
    a whole layer (512) = its own view + the views of ~5 other layers -- the 3080's POOL layers (formhp_pf2b_lbpool.pool_parts: "own block + the
    same tier call per pool block");
  * a pool view is filled with the arena's own calls: ``V100Ingest.release_many`` (the view's residents go), ``FormStore.get_many`` (the stage
    layer's records: the ring in host RAM, behind it the 1Cat form file) and ``V100Ingest.ingest_form`` + ``publish`` -- the record of
    (stage layer, expert e) lands under the SAME expert number e in the pool layer's view, so the library's ``_prefill(pool layer, h, ids, w)``
    computes with the stage layer's weights and the sum over the views is the layer;
  * the residents come back the same way, into the same slots.

The probe runs before the member serves (formhp_peer_graph.attach_peer_graph, behind the graph capture): no table of the host moves, the member's
arena is the same afterwards -- PROVEN each time (owner lists, the expert map's rows, and the SAME expert call of every touched view before and
after, bit for bit). A restore that cannot be proven is fatal by name (:class:`ProbeRestoreError`): a member whose arena differs from the host's
tables computes wrong sums silently. Everything else that fails is named and the member boots on.

One line: ``FORMHP-PF2B-V100PROBE ...`` -- the time of a whole layer's expert pass at ``rows`` rows (and of the layer's own view alone = what the
card does for this layer in today's prefill), the landing (experts, GiB, ms, the store's ring hits / file reads), release / restore, the checks.

``FLLIPER_FORMHP_PF2B_V100_LAYERPROBE`` -- default ON ("auto": the card's last layer); a layer number = that layer; 0 = off.
``FLLIPER_FORMHP_PF2B_V100_LAYERPROBE_ROWS`` (2048), ``..._ITERS`` (5).

STANDALONE: os / time / torch; the library, the ingest and the store are handed in (CPU tests use stand-ins)."""
from __future__ import annotations

import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

MARK = "FORMHP-PF2B-V100PROBE"
ENV = "FLLIPER_FORMHP_PF2B_V100_LAYERPROBE"
ROWS_ENV = "FLLIPER_FORMHP_PF2B_V100_LAYERPROBE_ROWS"
ITERS_ENV = "FLLIPER_FORMHP_PF2B_V100_LAYERPROBE_ITERS"
from flliper.srt.formhp_pf2b_v100pool import BATCH  # noqa: E402,F401 -- the store's batch (the tests read it here)
from flliper.srt.formhp_pf2b_v100pool import split_text as _split_text  # noqa: E402


class ProbeError(RuntimeError):
    """The probe could not run (named); the member's arena is as it was."""


class ProbeRestoreError(RuntimeError):
    """The arena could not be PROVEN restored: the member must not serve."""


def setting() -> Optional[str]:
    """None = off, "auto" = the card's last layer, else the layer's number as text."""
    raw = str(os.environ.get(ENV, "auto") or "auto").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return None
    return "auto" if raw in ("1", "true", "yes", "on", "auto") else raw


def _int_env(name: str, default: int, lo: int, hi: int) -> int:
    try:
        return max(lo, min(hi, int(float(os.environ.get(name, default) or default))))
    except ValueError:
        return default


def _sync(dev: Any) -> None:
    if getattr(torch.device(dev), "type", "cpu") == "cuda":
        torch.cuda.synchronize(dev)


def _timed(fn: Callable[[], Any], dev: Any, iters: int) -> Tuple[float, float]:
    """(median ms, least ms) of ``fn`` over ``iters`` synchronized runs, behind two warm runs."""
    for _ in range(2):
        fn()
    _sync(dev)
    ms = []
    for _ in range(max(1, int(iters))):
        t = time.perf_counter()
        fn()
        _sync(dev)
        ms.append((time.perf_counter() - t) * 1e3)
    ms.sort()
    return ms[len(ms) // 2], ms[0]


def run(lib: Any, ing: Any, form: Any, *, layer: Optional[int] = None, rows: int = 2048, iters: int = 5, stream: Any = None,
        top_k: Optional[int] = None, hidden: Optional[int] = None, seed: int = 1124) -> Dict[str, Any]:
    """The probe (module docstring): the pool of ONE stage layer planned, placed, computed, taken back and proven with the stage's own code
    (formhp_pf2b_v100pool: plan / place / whole / back / proof). -> its figures. Raises :class:`ProbeError` with the arena untouched or restored,
    :class:`ProbeRestoreError` when the restore could not be proven."""
    from flliper.srt import formhp_pf2b_v100pool as VO

    dev = lib.dev
    layers = sorted(int(x) for x in ing.cap)
    if len(layers) < 2:
        raise ProbeError(f"the card holds {len(layers)} layer(s): no other layer's view to pool in")
    L = layers[-1] if layer is None else int(layer)
    E = int(getattr(ing, "E", 0) or lib.g2l.shape[1])
    if top_k is None or hidden is None:
        from flliper.srt.layers.moe import formhp_v100_experts as _X

        top_k, hidden = int(top_k or _X.K), int(hidden or _X.H)
    try:
        pl = VO.plan(ing.owner, ing.state, [L], n_experts=E, has=form.has, spare=1)      # one row more: the double of the placement check
    except VO.PoolRefused as exc:
        raise ProbeError(str(exc)) from exc
    pool = list(pl.pool_layers)
    li = [int(lib.li[x]) for x in pool]
    g2l_snap = lib.g2l[li].clone()

    g = torch.Generator(device="cpu").manual_seed(int(seed))
    T, K, H = int(rows), int(top_k), int(hidden)
    h = (torch.randn(T, H, generator=g) * 0.5).to(torch.float16).to(dev)
    ids = torch.rand(T, E, generator=g).topk(K, dim=1).indices.to(torch.int32).to(dev)
    w = torch.softmax(torch.randn(T, K, generator=g), dim=1).to(torch.float32).to(dev)

    def call(v: int, ids_=None) -> torch.Tensor:
        return lib._prefill(int(v), h, ids if ids_ is None else ids_, w)

    used = list(pl.views[L])
    out: Dict[str, Any] = {"layer": L, "pool": used[1:], "own": sum(1 for e in ing.owner[L] if int(e) >= 0), "landed": len(pl.land), "rows": T,
                           "views": len(used)}
    t_all = time.perf_counter()
    _sync(dev)
    # every touched view's own answer BEFORE: the restore is proven against it. Kept in host memory (a V100 has a few hundred MiB free at boot)
    before = {v: call(v).cpu() for v in [L] + pool}
    exact = bool(torch.equal(call(L).cpu(), before[L]))         # is the library's call bit-stable on this card? (else the proof is "close")
    out["exact"] = exact

    def same(x: torch.Tensor, y: torch.Tensor) -> bool:
        x, y = x.cpu(), y.cpu()
        return bool(torch.equal(x, y)) if exact else bool(torch.allclose(x.float(), y.float(), rtol=2e-3, atol=2e-3))

    out["own_ms"], out["own_ms_min"] = _timed(lambda: call(L), dev, iters)
    touched: List[int] = []
    err: Optional[BaseException] = None
    try:
        st0 = dict(getattr(form, "stats", {}) or {})
        got = VO.place(pl, ing, form, dev, stream, touched=touched)
        st1 = dict(getattr(form, "stats", {}) or {})
        out.update(release_ms=got["release_ms"], released=got["released"], land_ms=got["land_ms"], land_bytes=got["bytes"], land_split=got.get("split"),
                   ring_hits=int(st1.get("hits", 0)) - int(st0.get("hits", 0)), file_reads=int(st1.get("misses", 0)) - int(st0.get("misses", 0)))
        # every routed lane has its expert in exactly ONE view
        flat = ids.reshape(-1).long()
        hits = torch.zeros(flat.shape[0], dtype=torch.int32, device=dev)
        for v in used:
            hits += (lib.g2l[int(lib.li[v])].index_select(0, flat) >= 0).to(torch.int32)
        out["cover"] = bool((hits == 1).all().item())
        full = VO.whole(lib, pl, L, h, ids, w)
        out["finite"] = bool(torch.isfinite(full).all().item())
        del full
        out["resident_equal"] = same(call(L), before[L])
        out["full_ms"], out["full_ms_min"] = _timed(lambda: VO.whole(lib, pl, L, h, ids, w), dev, iters)
        out["view_ms"] = [round(_timed(lambda v=v: call(v), dev, max(1, iters // 2))[0], 2) for v in used]
        # the placement is not part of the arithmetic: ONE landed expert a second time, in another view -- the same partial, bit for bit
        first = pl.land[0]
        dbl = next(((v, sl) for v, sl in reversed(pl.spare) if v != first.view), None)
        if dbl is None:
            out["double_equal"] = None
        else:
            only = torch.where(ids == int(first.expert), ids, torch.full_like(ids, -1))
            a = call(first.view, only).cpu()
            VO.land(ing, form, [VO.Place(L, int(first.expert), int(dbl[0]), int(dbl[1]))], dev, stream)
            b = call(dbl[0], only).cpu()
            out["double_equal"] = same(a, b) and bool((only >= 0).any().item())
    except BaseException as exc:  # noqa: BLE001 -- the restore below runs first; the cause is named behind it
        err = exc
    # ---------------------------------------------------------------------------------------------------------------- the restore, proven
    t = time.perf_counter()
    try:
        res = VO.back(pl, ing, form, dev, stream, touched=touched)
        out["restore_split"] = res.get("split")
        why = VO.proof(pl, ing)
        if why is not None:
            raise ProbeRestoreError(f"{why} (before the probe)")
        if not bool(torch.equal(lib.g2l[li], g2l_snap)):
            raise ProbeRestoreError(f"the expert map's rows of layers {pool} differ from before the probe")
        diff = [v for v in [L] + pool if not same(call(v), before[v])]
        if diff:
            raise ProbeRestoreError(f"the expert call of layer(s) {diff} answers differently than before the probe (the bytes in their rows changed)")
    except ProbeRestoreError:
        raise
    except BaseException as exc:  # noqa: BLE001
        raise ProbeRestoreError(f"the restore raised {type(exc).__name__}: {str(exc)[:200]}"
                                + (f" (the probe itself had raised {type(err).__name__}: {str(err)[:120]})" if err is not None else "")) from exc
    out["restore_ms"] = (time.perf_counter() - t) * 1e3
    out["restored"] = int(res["restored"])
    out["total_ms"] = (time.perf_counter() - t_all) * 1e3
    if err is not None:
        if isinstance(err, ProbeError):
            raise err
        raise ProbeError(f"{type(err).__name__}: {str(err)[:240]} (the arena is restored and proven)") from err
    return out


def line(r: Dict[str, Any], *, rank: Any = "?", card: Any = "?") -> str:
    blocks = 16384.0 / max(1, int(r["rows"]))
    gib = float(r.get("land_bytes", 0)) / float(1 << 30)
    rate = gib / max(1e-9, float(r.get("land_ms", 0.0)) / 1e3)
    ok = all(r.get(k) in (True, None) for k in ("cover", "finite", "resident_equal", "double_equal"))
    return (f"{MARK} rank={rank} card={card} layer={r['layer']} views={r['views']} (its own with {r['own']} expert(s) + the views of layers {r['pool']} "
            f"with the other {r['landed']}) rows={r['rows']}: WHOLE LAYER full_ms p50={r['full_ms']:.2f} min={r['full_ms_min']:.2f} "
            f"(per view {r['view_ms']}) = {r['full_ms'] * blocks:.0f} ms a 16384-row piece | its own view alone (today's prefill piece of this layer) "
            f"own_ms p50={r['own_ms']:.2f} min={r['own_ms_min']:.2f} | landed {r['landed']} expert(s) = {gib:.2f} GiB in {r['land_ms']:.0f} ms "
            f"({rate:.2f} GiB/s; ring hits {r.get('ring_hits', 0)}, file reads {r.get('file_reads', 0)}; {_split_text(r.get('land_split'))}) after the release of {r.get('released', 0)} "
            f"resident(s) in {r.get('release_ms', 0.0):.0f} ms; restore of {r.get('restored', 0)} in {r['restore_ms']:.0f} ms ({_split_text(r.get('restore_split'))}), PROVEN (slot lists, "
            f"expert map, every touched view's call bit for bit) | checks cover={int(bool(r.get('cover')))} finite={int(bool(r.get('finite')))} "
            f"resident_equal={int(bool(r.get('resident_equal')))} double_equal={r.get('double_equal')} exact={int(bool(r.get('exact')))} -> "
            f"{'ok' if ok else 'CHECK FAILED'} | "
            f"total {r['total_ms']:.0f} ms of the boot (the expert pass only: the layer's GDN part is the profile's; {ENV}=0 = no probe; "
            f"formhp-pf2b-v100probe-1124)")


def at_member_boot(peer: Any, *, rank: Any = "?", log: Optional[Callable[[str], None]] = None) -> Optional[Dict[str, Any]]:
    """The hook of formhp_peer_graph.attach_peer_graph (behind the graph capture, before the member serves): a 1Cat member with a form store runs
    the probe once. Never raises but for :class:`ProbeRestoreError`. -> the figures (None: not this card / off / named failure)."""
    import logging

    say = log or logging.getLogger(__name__).info
    try:
        s = setting()
        ex = getattr(peer, "experts", None)
        lib = getattr(ex, "lib", None)
        if s is None or lib is None or not hasattr(lib, "_prefill") or not hasattr(lib, "g2l"):
            return None                     # off, or not a 1Cat member (a 3080: Marlin arenas, its stage is built)
        data = getattr(getattr(peer, "control", None), "data", None)
        # the member's swap data plane (formhp_onecat_tier.build_onecat_swap_data: PeerSwapData over this card's arena io). Z1C56 (e53b5541c6):
        # the probe asked for ``data.arena_io`` and found nothing -- no line at all; the attribute's name is the class's, looked up here
        io = next((x for x in (getattr(data, n, None) for n in ("io", "arena_io", "_io")) if x is not None and hasattr(x, "ing")), None)
        ing, form = getattr(io, "ing", None), getattr(io, "form", None)
        if ing is None or not hasattr(ing, "ingest_form"):
            say(f"{MARK} rank={rank}: not run -- the 1Cat member's swap data plane was not found (control.data={type(data).__name__}, "
                f"attributes {sorted(a for a in vars(data) if not a.startswith('__'))[:12] if data is not None and hasattr(data, '__dict__') else '-'})")
            return None
        if form is None:
            say(f"{MARK} rank={rank}: not run -- this member has no form store (FLLIPER_FORMHP_FORMSTORE=0 or no form file)")
            return None
        layer = None if s == "auto" else int(s)
        # (158) the arena's own landing stream for the placement and the way back (as the stage's ARM does, formhp_pf2b_compute_1cat
        # lb_pool_routed) -- the boot thread's current stream is the legacy default stream, and the figures of a landing on it (0.6-0.8 GiB/s,
        # Z1C61-Z1C65) were that stream's, not the card's. place / back wait for THIS stream before the layer's calls read the rows.
        r = run(lib, ing, form, layer=layer, rows=_int_env(ROWS_ENV, 2048, 16, int(getattr(lib, "slab", 2048) or 2048)),
                iters=_int_env(ITERS_ENV, 5, 1, 50), stream=getattr(io, "stream", None))
        say(line(r, rank=rank, card=str(getattr(lib, "dev", "?"))))
        return r
    except ProbeRestoreError:
        raise
    except Exception as exc:  # noqa: BLE001 -- named; the member boots on (its arena is untouched or restored and proven)
        say(f"{MARK} rank={rank}: NOT MEASURED -- {type(exc).__name__}: {str(exc)[:300]}")
        return None
    finally:
        try:   # the probe's own tensors are gone: its share of the allocator's cache goes back to the driver (the card's ledger books none of it)
            dev = getattr(getattr(getattr(peer, "experts", None), "lib", None), "dev", None)
            if dev is not None and torch.device(dev).type == "cuda":
                torch.cuda.synchronize(dev)
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 -- a trim
            pass
