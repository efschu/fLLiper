"""cauto
(decision; second decision, the order).

THE CHOICE POINT IS THE LAUNCH. ``ServerArgs.__post_init__`` -> ``_handle_chunked_prefill_auto`` -> :func:`resolve_launch_width`, placed before
``_handle_uneven_tp``: the first reader of the width (the launch VRAM ledger, ``mem_ledger/engine.py`` ``DemandInputs.from_server_args``, reached
from there and from ``_handle_gpu_memory_settings``, which also prices the inherited reserve and the prefill graph list by it). Every candidate is
planned there with the solver the ranks run (``formhp_construct.solve_boot_plan``, CPU only, on the cards' NVML totals); the chosen width goes
into ``server_args.chunked_prefill_size`` and is the ONE number every later reader takes: the launch ledger, the inherited reserve, the ranks'
plan -- whose fixed pass post (``formhp_vram_ledger.pass_post_mib``, the booking that holds the activation's VRAM on the 5090) is then booked
for exactly that width --, the scheduler (``init_chunked_prefill``) and ChunkFit's cap per request (``fit.cap = chunked_prefill_size``,
widths <= W per request as before). The ranks do not choose again.

The rule (second form;
third, after the decode measurements proved unusable for a window fit):
every candidate is planned;
a candidate the plan refuses ends the list (the activation no longer fits from there). Per width W the time per generated token
    T(W) = r * t_p(W) + t_d(W)
with t_p(W) = 1 / the measured prefill rate on long prompts and t_d(W) = 1 / the measured CLEAN bs8 decode rate (8 seats, nothing else
running: karte/v100/leer_warten.py + DEC_WDH) -- both from the MEASURED store ``formhp-width-rates.json`` in the evidence directory, keyed
like the tier-cost store (model fingerprint / card totals / CPU), linear between measured widths, a width outside the measured range not
weighed (named) -- and r the measured load mix, prefill tokens per generated token (``formhp_load_mix``). W = the smallest T; a tie keeps
the narrower (less VRAM booked). No measured rates for this rig and model: the narrowest candidate, named. The plan's predicted decode
window (``layer_plan.metrics['after_max_branch_us']``) and 5090 heat share are printed beside each width as the cross-check.
Why not the window: on 21.12. the clean bs1 bench of the same tree at 4096 gave 142.1 / 162.2 / 166.8 tok/s for plan windows of 4044 / 5105 /
3244 us (karte/v100/decode_alter.py) -- the 32-row window model under the heat prior does not predict a fixed text's decode, and the
cascade re-places experts at run time. The width boots' earlier "bs1" figures (114.3 / 114.6 / 106.0) ran beside two ~200k turns (bs3).
Known bound: the prefill rates are measured on long prompts (58k cold); a prompt shorter than the narrower width runs the same at every
width, so t_p's gain of a wider pass is an UPPER bound for a load of short prompts.

``--chunked-prefill-size auto``: the choice (a Form B launch). A launch WITHOUT the flag on Form B with a heat prior: the choice too (new
functions default on); without a heat prior there is nothing to weigh: the inherited default. A number: the pin (-1 = chunking off), no
choice. ``auto`` outside Form B: the inherited default by card class.

Measured 21.12.2026 (Betriebsbaum 105d88e0f8 tp3, one boot per width, karte/v100/cp_*): the 5090 kept 174 / 157 / 122 places a layer at
4096 / 8192 / 16384 (heat share of the prior 82.0 / 79.3 / 72.7 %; the fixed pass post 3058 MiB at 8192, 6116 MiB at 16384); prefill-only
58k 7720 / 7910 / 8117 tok/s.

The launch's plan against the ranks' (probe 21.12., karte/v100/cauto_probe3: the Betrieb's arguments, CPU container): 172 / 155 /
138 / 121 places at 4096 / 8192 / 12288 / 16384, the rank plans 174 / 157 / - / 122 (the GDN post 0.05 GiB smaller at the launch: its
anchor spacing reads the mamba track interval before __post_init__ aligns it -- under one place). Cost at the launch, cold: 14.0 s with
the CPU tier's kernel planned without its self-test (``launch_view`` -> ``formhp_cpu_nvfp4_avx2.plan_only``; 36.6 s with it, probe),
~3.3 s a candidate. The heat share follows the heat prior of the moment (the live file gave 77.0 / 73.8 % at 4096 / 8192, the
one 82.4 / 81.8 / 79.4 %): a fixed point distance on it chose 4096 at one moment and 8192 at the other -- hence the time criterion.

Switch: FLLIPER_FORMHP_CHUNK_AUTO_WIDTHS (the candidates, default 4096,8192,12288,16384). Line: FORMHP-CHUNK-AUTO (launch log): per
width t_p, t_d, T (or "unmeasured"), the plan's window and 5090 heat share; the mix's and the rates' sources; the planned CPU kernel.
Store writer: :func:`write_rate` (the measurement tool karte/v100/width_rates_write.py).

Fremdprojekte: SGLang's dynamic chunking (``--enable-dynamic-chunking``, in the tree: a latency predictor for pipeline parallelism) sizes chunks
by predicted latency, not by the VRAM it takes from expert places; vLLM ``max_num_batched_tokens`` / TensorRT-LLM chunked context / Basalt
(up to 16384 rows) use fixed widths. None weighs the width against offloaded-expert places -- the gap is Form B's own."""
from __future__ import annotations

import contextlib
import dataclasses
import json
import logging
import os
import time
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple, Union

logger = logging.getLogger(__name__)

MARK = "FORMHP-CHUNK-AUTO"
AUTO = "auto"
ENV_WIDTHS = "FLLIPER_FORMHP_CHUNK_AUTO_WIDTHS"
DEFAULT_WIDTHS = (4096, 8192, 12288, 16384)
#: the measured rates per width: a store beside the tier-cost store (same key), written by the measurement tool, read by the launch
RATES_FILE = "formhp-width-rates.json"
RATES_SCHEMA = "formhp.width_rates/1"
#: the plan's loggers, quiet (errors only) while the launch plans the candidates: the ranks plan the chosen width with all their lines; a
#: candidate's refusal is named in the FORMHP-CHUNK-AUTO line
QUIET_LOGGERS = ("flliper.srt.formhp_construct", "flliper.srt.formhp_plan", "flliper.srt.formhp_layer_slots",
                 "flliper.srt.formhp_slots_budget")
#: the host-NUMA VMM granule the launch prices the GDN hot range with (the ranks probe it: ``formhp_statecache.supported``, a CUDA probe the
#: launch process does not run -- it would hold a context on the card); 2 MiB = the probe's answer on this rig (FORMHP-STATECACHE ON ... granule
#: 2048 KiB, boot 21.12.). Only rounds the hot range: a few MiB, not a place.
LAUNCH_STATECACHE_GRANULE = 2 << 20


def cli_width(raw: Any) -> Union[int, str]:
    """``--chunked-prefill-size`` value: :data:`AUTO` for ``auto`` (any case), else the integer (the pin; -1 = chunking off)."""
    s = str(raw).strip()
    if s.lower() == AUTO:
        return AUTO
    return int(s)


def is_auto(value: Any) -> bool:
    return isinstance(value, str) and value.strip().lower() == AUTO


def widths() -> List[int]:
    """The candidate widths, ascending (> 0). No cap by a launch number: a number is the pin and never reaches the choice."""
    raw = str(os.environ.get(ENV_WIDTHS, "") or "")
    try:
        got = [int(x) for x in raw.replace(";", ",").split(",") if x.strip()] if raw.strip() else list(DEFAULT_WIDTHS)
    except ValueError:
        got = list(DEFAULT_WIDTHS)
    return sorted({w for w in got if w > 0}) or list(DEFAULT_WIDTHS)


@contextlib.contextmanager
def quiet(names: Sequence[str] = QUIET_LOGGERS) -> Iterator[None]:
    saved = [(logging.getLogger(n), logging.getLogger(n).level) for n in names]
    try:
        for lg, _lv in saved:
            lg.setLevel(logging.ERROR)
        yield
    finally:
        for lg, lv in saved:
            lg.setLevel(lv)


def host_share(bp: Any, host_tier: int = 0) -> Optional[float]:
    """The 5090's share of the heat prior under plan ``bp`` (formhp_placement.tier_heat_shares of its tables and heat); None without heat."""
    from flliper.srt.formhp_placement import tier_heat_shares

    heat = getattr(bp, "heat", None)
    if heat is None:
        return None
    shares = tier_heat_shares(bp.tables, heat) or {}
    v = shares.get(int(host_tier))
    return None if v is None else float(v)


@dataclasses.dataclass(frozen=True)
class WidthRates:
    """The measured rates of one rig and model by width: ``prefill_tok_s`` (prefill-only, long prompts), ``decode_tok_s`` (clean bs8 decode,
    generated tokens a second over all 8 seats); ``how`` names the source."""
    prefill_tok_s: Mapping[int, float]
    decode_tok_s: Mapping[int, float]
    how: str


def rates_key(model_dir: str, cards_mib: Sequence[int]) -> str:
    """The store key: ``formhp_tier_cost.key_of`` (model fingerprint / card totals / CPU) -- the rates are this rig's and this model's."""
    from flliper.srt import formhp_tier_cost as _tc

    return _tc.key_of(_tc.model_fingerprint(model_dir) or "model-unknown", [int(c) for c in cards_mib], _tc.cpu_name())


def rates_path(directory: Optional[str] = None) -> str:
    if directory is None:
        from flliper.srt.formhp_tier_cost import evidence_dir_info

        directory = evidence_dir_info()[0]
    return os.path.join(directory, RATES_FILE)


def _load_store(path: str) -> Dict[str, Any]:
    try:
        with open(path) as fh:
            d = json.load(fh)
        if isinstance(d, dict) and d.get("schema") == RATES_SCHEMA and isinstance(d.get("entries"), dict):
            return d
    except (OSError, ValueError):
        pass
    return {"schema": RATES_SCHEMA, "entries": {}}


def _table(raw: Any) -> Dict[int, float]:
    out: Dict[int, float] = {}
    for w, v in (raw or {}).items() if isinstance(raw, dict) else ():
        try:
            if float(v) > 0 and int(w) > 0:
                out[int(w)] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def load_rates(key: str, directory: Optional[str] = None) -> WidthRates:
    """The stored rates of ``key`` (empty tables when the store or the key is missing, named in ``how``)."""
    path = rates_path(directory)
    e = _load_store(path)["entries"].get(key)
    if not isinstance(e, dict):
        return WidthRates({}, {}, f"no measured rates for {key} in {path}")
    return WidthRates(_table(e.get("prefill_tok_s")), _table(e.get("decode_bs8_tok_s")), f"{path} [{key}]")


def write_rate(key: str, width: int, *, directory: Optional[str] = None, prefill_tok_s: Optional[float] = None,
               decode_bs8_tok_s: Optional[float] = None, decode_bs1_tok_s: Optional[float] = None, note: str = "") -> str:
    """Set the measured rates of ``width`` under ``key`` (the others kept), atomically. Returns the path. For the measurement tool."""
    path = rates_path(directory)
    d = _load_store(path)
    e = d["entries"].setdefault(str(key), {})
    for name, v in (("prefill_tok_s", prefill_tok_s), ("decode_bs8_tok_s", decode_bs8_tok_s), ("decode_bs1_tok_s", decode_bs1_tok_s)):
        if v is not None:
            e.setdefault(name, {})[str(int(width))] = round(float(v), 2)
    if note:
        e.setdefault("notes", {})[str(int(width))] = str(note)[:400]
    e["t"] = time.time()
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as fh:
        json.dump(d, fh, indent=1, sort_keys=True)
    os.replace(tmp, path)
    return path


def interp(table: Mapping[int, float], width: int) -> Optional[float]:
    """The value at ``width``: measured, or linear between the two measured widths around it; None outside the measured range (or no table)."""
    pts = sorted((int(w), float(v)) for w, v in table.items())
    w = int(width)
    if not pts or w < pts[0][0] or w > pts[-1][0]:
        return None
    for (w0, v0), (w1, v1) in zip(pts, pts[1:]):
        if w0 <= w <= w1:
            return v0 + (v1 - v0) * (w - w0) / float(w1 - w0)
    return pts[0][1]                                   # one measured width: exactly it


def plan_window_us(bp: Any) -> Optional[float]:
    """The plan's expected decode window (us): ``layer_plan.metrics['after_max_branch_us']``; None without a layer plan / tier costs."""
    m = getattr(getattr(bp, "layer_plan", None), "metrics", None) or {}
    v = m.get("after_max_branch_us") if isinstance(m, dict) else None
    return None if v is None else float(v)


@dataclasses.dataclass(frozen=True)
class Row:
    width: int
    window_us: Optional[float]
    t_d_ms: Optional[float]
    t_p_ms: Optional[float]
    t_ms: Optional[float]
    share: Optional[float]

    def text(self) -> str:
        sh = "-" if self.share is None else f"{100.0 * self.share:.1f}%"
        win = "-" if self.window_us is None else f"{self.window_us:.0f} us"
        if self.t_ms is None:
            return f"{self.width}: unmeasured (t_p {'-' if self.t_p_ms is None else f'{self.t_p_ms:.4f}'} ms, t_d {'-' if self.t_d_ms is None else f'{self.t_d_ms:.3f}'} ms), plan window {win}, 5090 heat {sh}"
        return (f"{self.width}: t_p {self.t_p_ms:.4f} ms, t_d {self.t_d_ms:.3f} ms, T {self.t_ms:.3f} ms, plan window {win}, 5090 heat {sh}")


def pick(evaluate: Callable[[int], Tuple[Optional[float], Optional[float]]], cands: Sequence[int], ratio: float,
         rates: WidthRates) -> Tuple[int, str, List[Row]]:
    """(width, why, rows) over ``cands``: ``evaluate(width)`` plans the width (raises = refused; returns the plan's decode window in us and
    its 5090 heat share, the cross-check); ``ratio`` = prefill tokens per generated token (the measured mix); ``rates`` the measured tables.
    T(W) = ratio x 1000 / prefill(W) + 1000 / decode(W) (ms per generated token); the smallest T, a tie the narrower. A refusal ends the
    list; a width without both measured rates is not weighed (named). Nothing weighed: the narrowest candidate, named."""
    cands = sorted(int(w) for w in cands)
    rows: List[Row] = []
    ended = ""
    for w in cands:
        try:
            win, share = evaluate(w)
        except Exception as exc:  # noqa: BLE001 -- the plan's refusal of this width is the answer for it and every wider one
            ended = f"; from {w} on the plan refuses ({type(exc).__name__}: {str(exc)[:200]})"
            break
        p, d = interp(rates.prefill_tok_s, w), interp(rates.decode_tok_s, w)
        t_p = None if p is None else 1000.0 / p
        t_d = None if d is None else 1000.0 / d
        t = None if (t_p is None or t_d is None) else float(ratio) * t_p + t_d
        rows.append(Row(w, None if win is None else float(win), t_d, t_p, t, None if share is None else float(share)))
    weighed = [r for r in rows if r.t_ms is not None]
    unmeasured = [r.width for r in rows if r.t_ms is None]
    note = (f"; not weighed (no measured prefill AND decode rate): {unmeasured}" if unmeasured else "") + ended
    if not weighed:
        return cands[0], f"no candidate has measured rates ({rates.how}){note} -- the narrowest candidate {cands[0]}", rows
    best = min(weighed, key=lambda r: (round(r.t_ms, 9), r.width))
    return best.width, (f"width {best.width}: T {best.t_ms:.3f} ms per generated token (mix {float(ratio):.2f} prefill tokens per generated "
                        f"token){note}"), rows


def _rank_reserve(raw: Any, i: int) -> int:
    """Rank ``i``'s ``--rank-user-reserve-mib`` -- the ranks' own reader (``ModelRunner._formhp_user_reserve_mib``) at the launch."""
    try:
        from flliper.srt.mem_ledger.terms import USER_RESERVE_UNSET

        if raw is None or str(raw) == str(USER_RESERVE_UNSET):
            return 0
        if isinstance(raw, (list, tuple)):
            return max(0, int(raw[i])) if i < len(raw) else max(0, max(int(x) for x in raw))
        parts = [int(p) for p in str(raw).split(",") if p.strip()]
        if len(parts) == 1:
            return max(0, parts[0])
        return max(0, parts[i] if 0 <= i < len(parts) else max(parts))
    except Exception:  # noqa: BLE001 -- an unreadable reserve is 0, as on the ranks
        return 0


def launch_boot_inputs(sa: Any, host_totals_mib: Sequence[int]) -> Any:
    """The ranks' ``BootInputs`` (``formhp_construct.formhp_prepare_process``) built at the launch: the host ranks' NVML totals
    (``host_totals_mib``, rank order), the world members' and external partners' budgets from FLLIPER_FORMHP_PEER_CARDS, the user reserves,
    the checkpoint geometry, the same env switches and launch fields. What only a rank can measure is the launch's assumption, named: the
    statecache probe (armed = supported, granule :data:`LAUNCH_STATECACHE_GRANULE`), the sm70 cell count (none), the drafter's exact K/V
    geometry (the spec post)."""
    from flliper.srt import formhp_construct as fc
    from flliper.srt import formhp_expert_format as _ef
    from flliper.srt import formhp_model_geometry as _fmg
    from flliper.srt import formhp_rows as _rows
    from flliper.srt import formhp_statecache as _fsc
    from flliper.srt import formhp_topology as _topo
    from flliper.srt.environ import envs
    from flliper.srt.expfmt.loaders.gguf import checkpoint_dir as _ckpt_dir

    model_dir = _ckpt_dir(str(getattr(sa, "model_path", "") or ""))
    _ef.activate_from_checkpoint(model_dir or None)   # process-wide, as on the ranks: the expert format sizes every expert row
    n_host = len(host_totals_mib)
    raw_res = getattr(sa, "rank_user_reserve_mib", None)
    totals = [int(t) for t in host_totals_mib]
    reserves = [_rank_reserve(raw_res, i) for i in range(n_host)]
    members = _topo.world_member_cards(n_host, need_vram=True) if _topo.world_member_count() else ()
    totals += [int(c.vram_mib) for c in members]
    reserves += [_rank_reserve(raw_res, n_host + i) for i in range(len(members))]
    real_ext = _topo.external_cards(len(totals) - 1)
    totals += [int(c.vram_mib) for c in real_ext]
    all_reserves = tuple(reserves) + tuple(fc.external_user_reserves(raw_res, len(totals) - len(real_ext), real_ext))
    ext = tuple(members) + tuple(real_ext)
    mg = _fmg.from_checkpoint(model_dir) if model_dir else None
    geo = {}
    if mg is not None and int(mg.hidden) > 0 and int(mg.top_k) > 0:
        geo = {"hidden_size": int(mg.expert_hidden or mg.hidden), "top_k": int(mg.top_k)}
    sc_on = bool(_fsc.armed())
    sp = fc.planned(sa, model_dir)
    plan_r, plan_r_how = _rows.plan_rows(sp)
    return fc.BootInputs(
        budgets_mib=tuple(totals),
        card_names=tuple(f"rank{r}" for r in range(len(totals) - len(ext))) + tuple(c.name or f"ext{i}" for i, c in enumerate(ext)),
        external_cards=len(ext),
        prefill_mirror=fc._mirror_cards(len(totals) - len(ext), ext),
        user_reserve_mib=tuple(int(x) for x in all_reserves), context_tokens=fc._plan_context_tokens(sp),
        prefill_chunk_tokens=None,
        drafter=str(envs.FLLIPER_FORMHP_DRAFTER.get()), dense_precision=str(envs.FLLIPER_FORMHP_DENSE_QUANT.get()),
        head_precision=str(envs.FLLIPER_FORMHP_HEAD_QUANT.get()), heat_prior=str(envs.FLLIPER_FORMHP_HEAT_PRIOR.get()),
        shared_hc_precision=fc._shared_hc_switch(),
        model_dir=model_dir, with_loader_plan=False, draft_kv_gib=None,
        vision_built=fc.vision_built_from_server_args(sa) and not fc.resident_tower_never(model_dir),
        vision_lease=fc._vision_lease_from_env(),
        gdn=fc._plan_gdn_post(sp, model_dir, statecache=sc_on, granule=LAUNCH_STATECACHE_GRANULE if sc_on else 0),
        seats=int(getattr(sp, "max_running_requests", 0) or 0) or None,
        ring_seats=(getattr(sp, "max_running_requests", None), getattr(sp, "speculative_num_draft_tokens", None)),
        peer_ladder_rungs=fc.peer_ladder_rungs_for(sp),
        sm70_refused=(),
        plan_rows=plan_r, plan_rows_how=plan_r_how, talks=getattr(sp, "talks", None),
        **geo,
    )


def _form_b() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(envs.FLLIPER_FORMHP.get())
    except Exception:  # noqa: BLE001 -- no env registry: not a Form B launch
        return False


def _heat_prior_named() -> bool:
    try:
        from flliper.srt.environ import envs

        return bool(str(envs.FLLIPER_FORMHP_HEAT_PRIOR.get() or "").strip())
    except Exception:  # noqa: BLE001
        return bool(str(os.environ.get("FLLIPER_FORMHP_HEAT_PRIOR", "") or "").strip())


def _nvml_totals(rank_gpu_ids: Sequence[int]) -> List[int]:
    """NVML totals (MiB) of the ranks' cards in rank order, through the launch's own identity map (``server_args._resolve_rank_gpu_cards``:
    CUDA ordinal -> UUID -> NVML, the reader the launch ledger uses -- the ranks read the same NVML total by UUID)."""
    from flliper.srt.server_args import _resolve_rank_gpu_cards

    cards = _resolve_rank_gpu_cards(list(rank_gpu_ids))
    return [int(cards[int(g)].total_mib) for g in rank_gpu_ids]


@contextlib.contextmanager
def launch_view(sa: Any) -> Iterator[None]:
    """The launch plans like a rank, without being one:
    * the plan's readers of the process' server args (``runtime_context.get_server_args`` / ``get_global_server_args``: e.g. the MTP ring's
      model check ``formhp_mtp_ring._sparse_mqa_model``) see ``sa`` -- the launch publishes its args only after ``__post_init__``, the ranks
      plan with theirs published. A context-variable overlay (``lane_scope``): the process slot is not touched, nothing stays behind.
      Without it the launch's plan booked the MTP draft K/V per token (2.5 GiB at 2M rows) where the ranks book the ring (0.28 GiB): 26
      places a layer fewer on the 5090 (probe 21.12., cauto_probe2);
    * the CPU tier's kernel is the one its decision would choose, without the W4A16 self-test (``formhp_cpu_nvfp4_avx2.plan_only``;
      ~26 s of the launch's first solve). The line names that kernel."""
    with contextlib.ExitStack() as stack:
        try:
            from flliper.srt.runtime_context import get_context

            stack.enter_context(get_context().lane_scope(None, server_args=sa))
        except Exception:  # noqa: BLE001 -- no runtime context (a bare unit context): the plan reads what it reads without it
            pass
        try:
            from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

            stack.enter_context(_k.plan_only())
        except ImportError:  # no CPU tier module in this tree: the plan asks nothing of it
            pass
        yield


def planned_kernel_note() -> str:
    """``cpu_kernel=<name> (plan_only, untested ...)``: the CPU tier kernel the launch planned with (a rank whose self-test
    then takes another kernel shows the difference in the log, not silently in the width)."""
    try:
        from flliper.srt.layers.moe import formhp_cpu_nvfp4_avx2 as _k

        with _k.plan_only():
            kid = int(_k.tier_kernel())
        names = {_k.KERNEL_Q8_BASALT: "q8-basalt", _k.KERNEL_Q8_FAST: "q8-fast", _k.KERNEL_W4A16: "w4a16", _k.KERNEL_W4A16_I4: "w4a16-i4",
                 _k.KERNEL_EXT: "ext"}
        name = names.get(kid, str(kid))
        if kid == _k.KERNEL_EXT:
            try:
                name += "/" + str(_k._cpu_word())
            except Exception:  # noqa: BLE001 -- the word is a detail of the name
                pass
        return f"cpu_kernel={name} (plan_only, untested: the ranks self-test it)"
    except Exception as exc:  # noqa: BLE001 -- the note never stops the choice
        return f"cpu_kernel=? (plan_only: {type(exc).__name__}: {str(exc)[:160]})"


def resolve_launch_width(sa: Any, *, host_totals: Optional[Callable[[Sequence[int]], Sequence[int]]] = None,
                         evaluate: Optional[Callable[[int], Tuple[Optional[float], Optional[float]]]] = None,
                         mix: Optional[Any] = None, rates: Optional[WidthRates] = None, form_b: Optional[bool] = None) -> Any:
    """THE choice point (``ServerArgs._handle_chunked_prefill_auto``, before the first reader of the width). Writes the resolved value into
    ``sa.chunked_prefill_size`` and returns it: the chosen width (Form B, ``auto`` or no flag with a heat prior), None (``auto`` outside Form B
    or without a heat prior: the inherited default by card class follows), or the number as given (the pin). ``host_totals`` (rank gpu ids
    -> NVML MiB, rank order), ``evaluate`` (width -> (decode window us, 5090 heat share)), ``mix`` (a formhp_load_mix.Mix) and ``rates``
    (:class:`WidthRates`) are the injection points of tests."""
    v = getattr(sa, "chunked_prefill_size", None)
    if v is not None and not is_auto(v):
        return v                                      # the pin (an int; -1 = chunking off)
    fb = _form_b() if form_b is None else bool(form_b)
    if not fb or not _heat_prior_named():
        if is_auto(v):
            logger.info("%s: --chunked-prefill-size auto %s -- the inherited default by card class", MARK,
                        "outside Form B" if not fb else "without a heat prior (FLLIPER_FORMHP_HEAT_PRIOR): nothing to weigh")
        sa.chunked_prefill_size = None
        return None
    cands = widths()
    t0 = time.monotonic()
    if mix is None:
        from flliper.srt import formhp_load_mix as _flm

        mix = _flm.read()
    view = contextlib.nullcontext() if evaluate is not None else launch_view(sa)
    with view:
        if evaluate is None:
            try:
                from flliper.srt import formhp_topology as _topo

                ids = list(getattr(sa, "rank_gpu_id", None) or range(int(getattr(sa, "tp_size", 1) or 1)))
                n_host = max(1, len(ids) - int(_topo.world_member_count()))
                base = launch_boot_inputs(sa, list((host_totals or _nvml_totals)(ids[:n_host])))
            except Exception as exc:  # noqa: BLE001 -- the launch cannot build the plan's inputs: the narrowest candidate, named
                w = cands[0]
                logger.warning("%s chosen %d (the narrowest candidate): the launch cannot build the plan's inputs (%s: %s)", MARK, w,
                               type(exc).__name__, exc)
                sa.chunked_prefill_size = int(w)
                return int(w)
            from flliper.srt import formhp_construct as fc

            if rates is None:
                rates = load_rates(rates_key(str(base.model_dir or ""), base.budgets_mib))

            def evaluate(width: int) -> Tuple[Optional[float], Optional[float]]:
                with quiet():
                    bp = fc.solve_boot_plan(dataclasses.replace(base, prefill_chunk_tokens=int(width)))
                return plan_window_us(bp), host_share(bp, int(fc.TIER_HOST))

        if rates is None:
            rates = WidthRates({}, {}, "no rates given")
        w, why, rows = pick(evaluate, cands, float(mix.ratio), rates)
        kernel = planned_kernel_note()
    logger.info("%s chosen %d at the launch (%s; candidates %s; mix %d prefill / %d generated tokens = %.2f from %s; rates from %s; %s; "
                "planned in %.1f s) -- %s | %s. Every reader after this takes %d: the launch ledger, the ranks' plan (its fixed pass post), the "
                "scheduler, ChunkFit's cap", MARK, w, "--chunked-prefill-size auto" if is_auto(v) else "Form B without --chunked-prefill-size",
                cands, int(mix.prefill_tokens), int(mix.gen_tokens), float(mix.ratio), mix.how, rates.how, kernel, time.monotonic() - t0, why,
                " | ".join(r.text() for r in rows) or "-", w)
    sa.chunked_prefill_size = int(w)
    return int(w)
