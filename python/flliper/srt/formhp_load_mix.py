"""cauto:
the MEASURED load mix of a Form B host -- prefill tokens computed (new, uncached) against
tokens generated -- persisted beside the heat dump so the next launch's prefill width choice (formhp_chunk_auto) weighs the widths by it.

Source: the scheduler's own monotone counters, nothing new is counted -- ``MetricsReporter.prefill_tokens_total`` (``log_input_tokens``: the
extend length, the prefix hit excluded), ``gen_tokens_total`` (generated tokens incl. accepted drafts), ``RankPrefillLog.cum['gpu_ms']``,
``DecodeRoundLog.cum_gpu_ms`` / ``cum_rounds``. :func:`arm` (MetricsReporter init, the Form B host only) keeps a weak reference; the heat
dump (formhp_swap_cascade HeatRecorder.dump, once a minute) calls :func:`dump_beside`, which writes ``formhp-load-mix.json`` next to the heat
file: one entry per boot (its latest cumulative counters and the prefill width it ran at), the newest :data:`MAX_BOOTS` kept. The launch
reads the sum (:func:`read`); without a file it takes :data:`MEASURED_MIX` (the Betrieb logs of 21.12.), named.

Fremdprojekte: SGLang/vLLM Prometheus counters (``prompt_tokens_total`` / ``generation_tokens_total``) count the same tokens but live only in a
running process (and are off here: --enable-metrics false); nothing persists a mix for the next launch -- the store is Form B's own."""
from __future__ import annotations

import json
import logging
import os
import time
import weakref
from dataclasses import dataclass
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-LOAD-MIX"
SCHEMA = "formhp.load_mix/1"
FILE = "formhp-load-mix.json"
MAX_BOOTS = 16
#: the Betrieb logs of 21.12.2026 (boots 105d88e0f8 betrieb_*): prefill = sum of the TP0 ``Prefill batch #new-token``;
#: generated ~ sum over the TP0 ``Decode batch`` lines of 40 rounds x #running-req x accept len (decode_log_interval 40) -- an estimate
MEASURED_MIX = (13_377_290, 1_440_229)
MEASURED_MIX_HOW = "the Betrieb logs of 21.12. 08:59-13:14Z (no formhp-load-mix.json yet)"

_ARM: Dict[str, Any] = {"ref": None, "width": 0, "since": 0.0, "key": ""}


@dataclass(frozen=True)
class Mix:
    prefill_tokens: int
    gen_tokens: int
    boots: int
    how: str

    @property
    def ratio(self) -> float:
        """Prefill tokens per generated token."""
        return float(self.prefill_tokens) / float(max(1, self.gen_tokens))


def _form_b_host(reporter: Any) -> bool:
    try:
        from flliper.srt.environ import envs

        if not bool(envs.FLLIPER_FORMHP.get()):
            return False
    except Exception:  # noqa: BLE001 -- no env registry: not Form B
        return False
    return int(getattr(reporter, "tp_rank", 0) or 0) == 0


def arm(reporter: Any, width: Optional[int] = None) -> bool:
    """MetricsReporter init: remember the Form B host's reporter (weakly) and the prefill width this process runs. True when armed."""
    if not _form_b_host(reporter):
        return False
    if width is None:
        sa = getattr(getattr(reporter, "scheduler", None), "server_args", None)
        width = int(getattr(sa, "chunked_prefill_size", 0) or 0)
    try:
        ref = weakref.ref(reporter)
    except TypeError:  # an object without weak references (a stand-in): held as it is
        ref = (lambda r=reporter: r)
    _ARM.update(ref=ref, width=int(width or 0), since=time.time(), key=f"{os.getpid()}-{int(time.time())}")
    return True


def _plan_window_us() -> Optional[float]:
    """The decode window this process' boot plan predicted (``layer_plan.metrics['after_max_branch_us']``) -- stored with the counters, so the
    window model's correction (formhp_chunk_auto.DECODE_FIT) can be refitted from the boots' own pairs. None without a Form B boot plan."""
    try:
        from flliper.srt import formhp_construct as _fc

        pb = _fc.get_process_boot()
        m = getattr(getattr(pb[0], "layer_plan", None), "metrics", None) if pb else None
        v = m.get("after_max_branch_us") if isinstance(m, dict) else None
        return None if v is None else round(float(v), 1)
    except Exception:  # noqa: BLE001 -- an instrument
        return None


def snapshot() -> Optional[Dict[str, Any]]:
    """The armed reporter's cumulative counters now (copies), or None (not armed / gone)."""
    ref = _ARM.get("ref")
    mr = ref() if ref is not None else None
    if mr is None:
        return None
    rpl = getattr(mr, "rank_prefill_log", None)
    cum = getattr(rpl, "cum", None) or {}
    drl = getattr(mr, "decode_round_log", None)
    return {"prefill_tokens": int(getattr(mr, "prefill_tokens_total", 0) or 0), "gen_tokens": int(getattr(mr, "gen_tokens_total", 0) or 0),
            "prefill_ms": round(float(cum.get("gpu_ms", 0.0) or 0.0), 1) if isinstance(cum, dict) else 0.0,
            "decode_ms": round(float(getattr(drl, "cum_gpu_ms", 0.0) or 0.0), 1),
            "decode_rounds": int(getattr(drl, "cum_rounds", 0) or 0),
            "width": int(_ARM.get("width") or 0), "window_us": _plan_window_us(),
            "since": float(_ARM.get("since") or 0.0), "unix_s": time.time()}


def _load(path: str) -> Dict[str, Any]:
    try:
        with open(path) as fh:
            d = json.load(fh)
        if isinstance(d, dict) and d.get("schema") == SCHEMA and isinstance(d.get("boots"), dict):
            return d
    except (OSError, ValueError):
        pass
    return {"schema": SCHEMA, "boots": {}}


def dump_beside(heat_path: str) -> str:
    """Write this boot's counters into ``formhp-load-mix.json`` in the heat file's directory (atomic); '' when not armed. Never raises."""
    try:
        snap = snapshot()
        if snap is None or not heat_path:
            return ""
        path = os.path.join(os.path.dirname(os.path.abspath(heat_path)), FILE)
        d = _load(path)
        d["boots"][str(_ARM["key"])] = snap
        keep = sorted(d["boots"].items(), key=lambda kv: float(kv[1].get("unix_s", 0.0) or 0.0))[-MAX_BOOTS:]
        d["boots"] = dict(keep)
        tmp = f"{path}.tmp.{os.getpid()}"
        with open(tmp, "w") as fh:
            json.dump(d, fh, separators=(",", ":"))
        os.replace(tmp, path)
        return path
    except Exception as exc:  # noqa: BLE001 -- an instrument beside the heat dump
        logger.warning("%s: not written (%s: %s)", MARK, type(exc).__name__, exc)
        return ""


def read(directory: Optional[str] = None) -> Mix:
    """The measured mix for the launch: the sum over the stored boots, else :data:`MEASURED_MIX` (named)."""
    if directory is None:
        from flliper.srt.formhp_tier_cost import evidence_dir_info

        directory = evidence_dir_info()[0]
    path = os.path.join(directory, FILE)
    boots = _load(path)["boots"]
    p = sum(int(b.get("prefill_tokens", 0) or 0) for b in boots.values())
    g = sum(int(b.get("gen_tokens", 0) or 0) for b in boots.values())
    if boots and g > 0:
        return Mix(p, g, len(boots), f"{path} ({len(boots)} boot(s))")
    return Mix(int(MEASURED_MIX[0]), int(MEASURED_MIX[1]), 0, MEASURED_MIX_HOW)
