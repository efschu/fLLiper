# SPDX-License-Identifier: Apache-2.0
"""FORMHP-PROJECTION: a rank-1 projection of the attention output, with a strength per REQUEST (order of 25.12.).

``FLLIPER_PROJECTION_MANIFEST`` names the directions (:mod:`.artifact`); without it nothing here does anything. A request's strength:

* the field ``projection`` of the chat / completion / responses call or ``projection_scale`` of ``/generate``: ``false`` / ``0`` = the model as
  it is, ``true`` / ``1`` = the reference strength of every layer (an edited checkpoint, reproduced), any number between and up to ``max_scale``;
* or the model's name: ``<model>:abl`` = 1.0, ``<model>:abl25`` = 0.25 (``abl`` is the manifest's name). The field wins over the name.

THE CACHE. Cached states computed under one strength are wrong under another. A strength other than 0 puts its own mark behind the request's
``extra_key`` (:func:`cache_key`), the namespace every cache level already keeps apart (tree, host, disk). Strength 0 changes no key.

THE STRENGTH IS DATA. ``apply`` runs behind ``o_proj``:

* a decode round (one or several seats, recorded or not) reads ``seats``: one float per seat, a device buffer whose address never changes, so
  every recorded graph and every program of the C++ round engine reads the current value. It is written ONLY by :meth:`Runtime.before_batch`,
  at the head of the scheduler's launch, on the forward stream, before the worker records anything, and by the RUN's offer (no RUN runs then).
  A RUN changes its rows by itself only when the buffer already holds the successor's strengths (:meth:`Runtime.holds`), else it ends;
* a prompt pass computes ONE strength (the scheduler never puts two into one pass): the recorded prefill graph reads ``pass_scale`` (one float),
  a pass without a graph takes the number itself and skips the whole step at 0.
* a short prompt may go through the recorded rounds instead of a pass (``speculative/formhp_short_read``): only while ``seats`` holds its strength (:func:`rounds_read`). Nobody writes ``seats`` for a prompt.

Whoever computes from the buffers is held against the requests it computes for (:func:`at_launch`): ``WRONG STRENGTH`` in the log is a way nobody thought of.

Fremdprojekte: Legion PR #583 (Apache-2.0: per-request factor, sub-layer output, factor in the cache key), vLLM-2080Ti PR #337 (Apache-2.0:
per-token strength in persistent buffers for the recorded graphs), gufo #1923 (MIT). The rules are the same, no code was taken: none of them
knows a C++ round engine that replays recorded programs. In-house pattern: ``speculative/formhp_yarn_run`` (a per-row offset as device data).
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

MARK = "FORMHP-PROJECTION"
MANIFEST_ENV = "FLLIPER_PROJECTION_MANIFEST"
SEATS = 256                 # more seats than any decode batch has
ALL_ROWS = 1 << 30          # rows_per_seat of a pass with one strength
ROW_NORM_TOL = 0.02         # |d^T W| of the loaded weights against the manifest's


class ProjectionError(ValueError):
    """A request or a batch the projection cannot serve; the text says why."""


# ---------------------------------------------------------------------------------------------------------------------------------
# the request's side (every process: no torch, no device)
# ---------------------------------------------------------------------------------------------------------------------------------
_MANIFEST: List[Any] = [False]      # False = not read yet, None = no projection


def manifest() -> Optional[Any]:
    """The manifest this server was started with (read once), or None. A broken one is a startup error, never a silent model without it."""
    if _MANIFEST[0] is False:
        path = os.environ.get(MANIFEST_ENV, "").strip()
        if not path:
            _MANIFEST[0] = None
        else:
            from flliper.srt.projection.artifact import read_manifest

            _MANIFEST[0] = read_manifest(path)
    return _MANIFEST[0]


def reset_for_tests(m: Any = False) -> None:
    _MANIFEST[0] = m
    _RT[0] = None


def quantize(scale: Any) -> float:
    """Two decimals: 0.333333 and 0.33 are one profile (and one cache)."""
    return round(float(scale), 2) + 0.0


def check_scale(value: Any) -> float:
    """``true`` / ``false`` / a number -> the strength; everything else is refused by name."""
    m = manifest()
    if value is None:
        return 0.0
    if isinstance(value, bool):
        value = 1.0 if value else 0.0
    if not isinstance(value, (int, float)) or value != value:
        raise ProjectionError(f"projection must be true, false or a number, not {value!r}")
    s = quantize(value)
    if s == 0.0:
        return 0.0
    if m is None:
        raise ProjectionError("this server was started without a projection")
    if not 0.0 <= s <= m.max_scale:
        raise ProjectionError(f"projection {s} is not between 0 and {m.max_scale}")
    return s


def split_model(model: Any) -> Tuple[Any, Optional[float]]:
    """``name:abl25`` -> (``name``, 0.25); a name without this manifest's mark comes back unchanged with None."""
    m = manifest()
    if m is None or not isinstance(model, str) or ":" not in model:
        return model, None
    base, _, tail = model.rpartition(":")
    got = re.fullmatch(re.escape(m.name) + r"(\d{0,3})", tail.strip().lower())
    if not got or not base:
        return model, None
    return base, check_scale(1.0 if got.group(1) == "" else int(got.group(1)) / 100.0)


def model_names(base: str) -> List[str]:
    """The names beside the served one: ``base:abl`` and the manifest's steps."""
    m = manifest()
    if m is None:
        return []
    return [f"{base}:{m.name}"] + [f"{base}:{m.name}{int(round(s * 100))}" for s in sorted(m.steps, reverse=True) if s != 1.0]


def cache_key(extra_key: Optional[str], scale: float) -> Optional[str]:
    """The request's cache namespace: unchanged at strength 0, else with the directions' hash and the strength behind it."""
    if not scale:
        return extra_key
    m = manifest()
    if m is None:
        raise ProjectionError("this server was started without a projection")
    return f"{extra_key or ''}|proj:{m.content_hash[:16]}:{quantize(scale):.2f}"


#: does a request with a strength wait for its prompt (scheduler thread, once per admission pass)? PF2b's stage cards know no strength: no episode begins then
PENDING: List[bool] = [False]


def note_waiting(chunked: Any, queue: Sequence[Any]) -> None:
    if manifest() is not None:
        PENDING[0] = scale_of(chunked) != 0.0 or any(scale_of(r) != 0.0 for r in queue)


def scale_of(req: Any) -> float:
    return float(getattr(req, "projection_scale", 0.0) or 0.0)


def prompt_pass(mode: Any) -> bool:
    """A pass over prompt tokens. ``ForwardMode.is_extend`` alone says yes to a speculative verify round too, and that one is a round of seats."""
    return bool(mode.is_extend()) and not mode.is_target_verify()


def other_strength(first: Any, req: Any) -> bool:
    """Must ``req`` wait for another prompt pass than the one that already holds ``first``? One pass, one strength."""
    return first is not None and scale_of(first) != scale_of(req)


# ---------------------------------------------------------------------------------------------------------------------------------
# the card's side (the rank that computes the attention)
# ---------------------------------------------------------------------------------------------------------------------------------
_RT: List[Optional["Runtime"]] = [None]


def runtime() -> Optional["Runtime"]:
    return _RT[0]


class Runtime:
    def __init__(self, m: Any, directions: Dict[int, Any], device: Any):
        import torch

        self.m = m
        on_card = {id(t): t.to(device=device, dtype=torch.float32) for t in directions.values()}      # one tensor for all the entries that share it
        self.layers: Dict[Tuple[int, str], Tuple[Any, float]] = {
            (x.layer, x.site): (on_card[id(directions[(x.layer, x.site)])], float(x.strength)) for x in m.layers if (x.layer, x.site) in directions}
        self.seats = torch.zeros(SEATS, dtype=torch.float32, device=device)
        self.pass_scale = torch.zeros(1, dtype=torch.float32, device=device)
        self.one = torch.ones(1, dtype=torch.float32, device=device)
        self.seat_values: List[float] = [0.0] * SEATS       # what the last write in stream order left in ``seats``
        self.pass_value = 0.0
        self.counts: Dict[str, int] = {"rounds": 0, "passes": 0, "seat_writes": 0, "pass_writes": 0, "switch_refused": 0, "wrong": 0}

    def selftest(self, dtype: Any) -> None:
        """The kernel against the plain formula, on this card, for a round of seats and a wide pass: a kernel that computes something else ends the start."""
        import torch

        from flliper.srt.projection.kernel import project_rows_, project_rows_reference

        d, gain = next(iter(self.layers.values()))
        seats = torch.tensor([0.0, 1.0, 0.25, 0.0], dtype=torch.float32, device=d.device)
        for rows in (36, 2048):
            y = torch.randn((rows, self.m.hidden_size), dtype=torch.float32, device=d.device).to(dtype)
            got = project_rows_(y.clone(), d, seats, gain, rows // 4).float()
            want = project_rows_reference(y.clone(), d, seats, gain, rows // 4).float()
            off = float((got - want).norm() / want.norm())
            if not off < 2e-3 or not torch.equal(got[: rows // 4], y[: rows // 4].float()):
                raise RuntimeError(f"{MARK} SELFTEST FAIL rows={rows}: the kernel is {off:.2e} off the formula, or strength 0 changed a row")

    # ---- the writes: the head of a launch, on the forward stream -------------------------------------------------------------------
    def before_batch(self, batch: Any) -> None:
        """Called by the scheduler before the worker's forward and by the RUN's offer, never inside a recorded span and never beside a RUN that decodes."""
        mode = getattr(batch, "forward_mode", None)
        reqs = getattr(batch, "reqs", None) or ()
        if mode is None or not reqs or mode.is_idle():
            return
        scales = [scale_of(r) for r in reqs]
        if prompt_pass(mode) or getattr(batch, "is_extend_in_batch", False):
            if any(s != scales[0] for s in scales):
                raise ProjectionError(f"a prompt pass with several strengths {sorted(set(scales))}: the scheduler must not build one")
            if scales[0]:
                self.counts["passes"] += 1
            if scales[0] != self.pass_value:
                self.pass_scale.fill_(scales[0])
                self.pass_value = scales[0]
                self.counts["pass_writes"] += 1
            return
        if any(scales):
            self.counts["rounds"] += 1
        self.write_seats(scales)

    def holds(self, scales: Sequence[float]) -> bool:
        """The buffer already holds these seats' strengths (the engine may go on without a write)."""
        return len(scales) <= SEATS and all(a == b for a, b in zip(self.seat_values, scales))

    def write_seats(self, scales: Sequence[float]) -> None:
        if self.holds(scales):
            return
        if len(scales) > SEATS:
            raise ProjectionError(f"{len(scales)} seats, the buffer has {SEATS}")
        self.counts["seat_writes"] += 1
        if all(s == scales[0] for s in scales):             # the usual case: every seat of the buffer, so a seat more or less writes nothing
            self.seats.fill_(scales[0])
            self.seat_values = [scales[0]] * SEATS
            return
        i = 0
        while i < len(scales):                              # one fill per run of equal seats: no copy from the host, nothing to keep alive
            j = i
            while j < len(scales) and scales[j] == scales[i]:
                j += 1
            self.seats[i:j].fill_(scales[i])
            self.seat_values[i:j] = [scales[i]] * (j - i)
            i = j

    def at_launch(self, fb: Any, recorded_pass: bool = False) -> bool:
        """Do the buffers hold what the requests of this launch ask for? A difference is an error line with both, the first times and every 256th: the rows get the buffer's strength, and the cache keeps them under
        the request's. (A prompt pass without a recording takes the number from its requests, :meth:`apply`: nothing to compare.)"""
        mode, reqs = getattr(fb, "forward_mode", None), getattr(fb, "reqs", None) or ()
        if mode is None or not len(reqs) or mode.is_idle() or prompt_pass(mode) != bool(recorded_pass):
            return True
        want = [scale_of(r) for r in reqs]
        have = [self.pass_value] * len(want) if recorded_pass else self.seat_values[: len(want)]
        if want == have:
            return True
        self.counts["wrong"] += 1
        if self.counts["wrong"] <= 8 or self.counts["wrong"] % 256 == 0:
            logger.error("%s WRONG STRENGTH no. %d: a recorded %s computes with %s what was asked for with %s (%s)", MARK, self.counts["wrong"], "prompt pass" if recorded_pass else "round", have, want,
                         ", ".join(str(getattr(r, "rid", "?"))[:24] for r in reqs[:4]))
        return False

    # ---- the read: where the model calls it, before the value enters the residual streams --------------------------------------------
    def apply(self, y: Any, layer: int, fb: Any, site: str = "attn") -> Any:
        """In place on ``y`` (rows of the pass, the model's own fresh output). ``fb`` None: a pass outside the runtime, the model as it is."""
        from flliper.srt.projection.kernel import project_rows_

        t = self.terms(int(y.shape[0]), layer, fb, site)
        return y if t is None else project_rows_(y, *t)

    def terms(self, rows: int, layer: int, fb: Any, site: str = "attn") -> Optional[Tuple[Any, Any, float, int]]:
        """(direction, strengths, gain, rows a strength) of :func:`project_rows_` for ``rows`` rows of the pass, for whoever has a launch of its own that can take them along; None = they stay as they are."""
        ent = self.layers.get((int(layer), site))
        if ent is None or fb is None or fb.forward_mode.is_idle():
            return None
        from flliper.srt import formhp_pfgraph as _pfgraph
        from flliper.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode

        d, gain = ent
        capture = bool(get_is_capture_mode()) or bool(_pfgraph.active())
        if prompt_pass(fb.forward_mode):
            if capture:
                return d, self.pass_scale, gain, ALL_ROWS
            reqs = getattr(fb, "reqs", None) or ()
            s = scale_of(reqs[0]) if len(reqs) else 0.0     # a dummy pass without requests: the model as it is
            return None if s == 0.0 else (d, self.one, gain * s, ALL_ROWS)
        bs = int(fb.batch_size)
        if not capture and not any(self.seat_values[:bs]):
            return None
        if bs > 0 and bs <= SEATS and rows % bs == 0:
            return d, self.seats, gain, rows // bs
        if capture or any(v != self.seat_values[0] for v in self.seat_values[:bs]):
            raise ProjectionError(f"{rows} rows for {bs} seats: no seat can be named for a row")
        return d, self.seats, gain, ALL_ROWS


def attach(layers: Sequence[Any]) -> Optional[Runtime]:
    """After the weights are loaded: the directions of the layers whose ``o_proj`` lives on THIS rank, checked against the loaded weights."""
    m = manifest()
    if m is None:
        return None
    import torch

    from flliper.srt.projection.artifact import ArtifactError, read_directions

    if len(layers) != m.layer_count:
        raise ArtifactError(f"the model has {len(layers)} layers, the directions are for {m.layer_count}")
    dirs, mine, worst, device = read_directions(m), {}, 0.0, None
    for x in m.layers:
        w = getattr(getattr(layers[x.layer], "o_proj", None), "weight", None)
        if not isinstance(w, torch.Tensor) or w.is_meta or w.numel() == 0:
            continue                                        # a partner rank: no attention here
        if int(w.shape[0]) != m.hidden_size or not w.is_floating_point():
            raise ArtifactError(f"layer {x.layer}: o_proj {tuple(w.shape)} {w.dtype}, the directions have {m.hidden_size} and need float weights")
        d = dirs[(x.layer, x.site)].to(w.device)
        got = float((d @ w.to(torch.float32)).norm())
        off = abs(got - x.base_row_norm) / x.base_row_norm
        if off > ROW_NORM_TOL:
            raise ArtifactError(f"layer {x.layer}: |d.W| = {got:.5g}, the directions were made for a model with {x.base_row_norm:.5g} "
                                "(another model, or one whose o_proj is edited already)")
        if device is not None and w.device != device:
            raise ArtifactError(f"layer {x.layer}: its o_proj lies on {w.device}, the ones before on {device}")
        worst, device = max(worst, off), w.device
        mine[(x.layer, x.site)] = dirs[(x.layer, x.site)]
    if not mine:
        return None
    if len(mine) != len(m.layers):
        raise ArtifactError(f"only {len(mine)} of {len(m.layers)} layers have their o_proj on this rank")
    rt = Runtime(m, mine, device)
    return _go(rt, (next(layers[n].o_proj.weight.dtype for n, _ in mine),), f"weights_off<={worst * 100.0:.4f}%")


def _go(rt: Runtime, dtypes: Sequence[Any], checked: str) -> Runtime:
    m = rt.m
    if rt.seats.is_cuda:
        for t in dtypes:
            rt.selftest(t)                                  # compiles the variants as well: now, not in somebody's first request
    _RT[0] = rt
    logger.info("%s ON name=%s hash=%s tap=%s places=%s gain=%.2f..%.2f (strength 1.0 of a request) %s model names: %s", MARK, m.name,
                m.content_hash[:16], m.tap, [f"{x.layer}{'' if x.site == 'attn' else x.site[0]}" for x in m.layers], min(x.strength for x in m.layers),
                max(x.strength for x in m.layers), checked, model_names("<model>"))
    return rt


#: |d^T W| of a packed weight is measured with random rows (the weight's own kernel): sqrt(2 / rows) = 3 % spread, plus what a 3-bit form moved
PROBE_ROWS, PROBE_TOL, PROBE_MEDIAN_TOL = 2048, 0.25, 0.10


def attach_sublayers(weights: Dict[Tuple[int, str], Dict[str, Tuple[int, Any]]], hidden: int, blocks: int, device: Any, dtype: Any) -> Optional[Runtime]:
    """``weights``: per (block, site) the weights that write the streams, name -> (columns, rows [n, columns] -> rows [n, hidden]) -- a call, so a
    weight in any form answers with the kernel it is served by. ``E |d^T W x|^2 = |d^T W|^2`` for normal ``x``: held against the manifest's figures,
    of the UNEDITED weights (an edited one has ``|1 - g|`` of them)."""
    m = manifest()
    if m is None:
        return None
    import statistics

    import torch

    from flliper.srt.projection.artifact import ArtifactError, read_directions

    if (hidden, blocks) != (m.hidden_size, m.layer_count):
        raise ArtifactError(f"the model has {blocks} blocks of {hidden}, the directions are for {m.layer_count} of {m.hidden_size}")
    if not weights:
        return None                                         # a partner rank
    dirs = read_directions(m)
    gen, ratios, open_ = torch.Generator(device=device).manual_seed(1225), {}, []
    for x in m.layers:
        have = weights.get((x.layer, x.site))
        if have is None:
            raise ArtifactError(f"block {x.layer} has no {x.site} here")
        d = dirs[(x.layer, x.site)].to(device)
        for name, norm in x.row_norms:
            if name not in have:
                raise ArtifactError(f"block {x.layer} {x.site}: no weight {name!r} here ({sorted(have)})")
            cols, call = have[name]
            try:
                y = call(torch.randn((PROBE_ROWS, int(cols)), generator=gen, device=device, dtype=torch.float32).to(dtype))
                ratios[f"{x.layer}.{name}"] = float((y.float() @ d).pow(2).mean().sqrt()) / norm
            except Exception as exc:  # noqa: BLE001 -- a form that cannot be asked before the first pass: said in the line, no reason to refuse
                open_.append(f"{x.layer}.{name}: {type(exc).__name__}")
    bad = {k: round(v, 3) for k, v in ratios.items() if abs(v - 1.0) > PROBE_TOL}
    mid = statistics.median(ratios.values()) if ratios else 1.0
    if bad or abs(mid - 1.0) > PROBE_MEDIAN_TOL:
        raise ArtifactError(f"|d.W| against the manifest: median {mid:.3f}, off {dict(list(bad.items())[:4])} ({len(bad)} of {len(ratios)}): another model, "
                            "or one whose weights are edited already")
    rt = Runtime(m, dirs, device)
    return _go(rt, (torch.float32, dtype), f"weights {len(ratios)} asked, |d.W| median {mid:.3f} of the manifest's, not asked {open_[:2] or 0}")


def attach_model(model: Any) -> Optional[Runtime]:
    """The model runner, once the target's weights are loaded. A model whose layers do not apply the tap is a startup error: never a silent no-op."""
    m = manifest()
    if m is None:
        return None
    from flliper.srt.projection.artifact import TAP, ArtifactError

    if getattr(model, "PROJECTION_TAP", None) != m.tap:
        raise ArtifactError(f"{type(model).__name__} does not apply {m.tap}: start without {MANIFEST_ENV}")
    return attach(model.model.layers) if m.tap == TAP else attach_sublayers(*model.projection_weights())


def before_batch(batch: Any) -> None:
    rt = _RT[0]
    if rt is not None:
        rt.before_batch(batch)


def before_run(batch: Any) -> None:
    """The RUN's offer: the seats' strengths (the batch's forward mode is not set yet at that point)."""
    rt = _RT[0]
    if rt is not None:
        rt.write_seats([scale_of(r) for r in batch.reqs])


def offered(batch: Any) -> bool:
    """Would :func:`before_run` write nothing? Nothing is written here."""
    rt = _RT[0]
    return rt is None or rt.holds([scale_of(r) for r in batch.reqs])


def at_launch(fb: Any, recorded_pass: bool = False) -> None:
    """The model runner is about to compute ``fb``: a decode round, or (``recorded_pass``) a prompt pass from its recording. These take the strength from the buffers, whatever the requests say."""
    rt = _RT[0]
    if rt is not None:
        rt.at_launch(fb, recorded_pass)


def rounds_read(batch: Any) -> bool:
    """May this prompt's rows go through the recorded decode rounds (``speculative/formhp_short_read``)? Those read the seats' buffer, and a prompt pass leaves that as the last round left it (rounds of others may
    run beside it): only while it holds this prompt's strength. Else the pass, which takes the strength of its own requests."""
    rt = _RT[0]
    return rt is None or rt.holds([scale_of(r) for r in batch.reqs])


def switch_refusal(batch: Any) -> str:
    """The RUN's successor batch: '' = the buffer holds its strengths, else why the RUN must end (the next offer writes them)."""
    rt = _RT[0]
    if rt is None or rt.holds([scale_of(r) for r in batch.reqs]):
        return ""
    rt.counts["switch_refused"] += 1
    return "the successor's rows have other strengths than the seats' buffer"
