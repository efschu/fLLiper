# SPDX-License-Identifier: Apache-2.0
"""formhp_pdv100_proc -- pd-v100 B1d (21.12.2026): the P process of ONE V100 -- its stage of the prefill group, fed by rank 0's mailbox
(one process per V100, never part of the decode round, restarted independently of the server).

THE MAILBOX (``<group>`` = FLLIPER_PDV100_GROUP of rank 0, formhp_pdv100_adopt):
  jobs/<rid>.json       rank 0's job: the prompt's tokens, the rows of positions [0, N-1) in the shared K/V host copy, its list, W
  running/<rid>.json    stage 1 claimed it (atomic rename); stage 2 takes the jobs from here in the order stage 1 started them
  pkg-<rid>-s1/s2.blk   each stage's package (formhp_pdv100_handoff): its index rows, GDP states; stage 2 also the last W hidden states
  alive.s1 / alive.s2   the heartbeats (touched every 2 s by a thread)
The stages hand the chunks' streams over formhp_pdv100_link (``<group>/link.blk``, created by stage 1).

:class:`Proc` is the loop of one stage around a ready PStage; :func:`serve` runs it until ``stop`` is set. The P group computes positions
[0, N-1): rank 0 keeps the last token (its END-OF-PREFILL anchor; the first token, the draft extend and the decode are rank 0's).
"""
from __future__ import annotations

import dataclasses
import json
import os
import threading
import time
import zlib
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch

from flliper.srt import formhp_pdv100_load as LO

MARK = "PDV100-PROC"


def _now() -> float:
    return time.time()


class Proc:
    """One stage's loop. ``stage`` = a ready PStage; ``role`` = "s1" (embeds the tokens, hands its chunks on) or "s2" (takes them, ends with the
    final hidden states); ``embed`` = stage 1's token -> streams (the model's embed); ``final_hidden`` = stage 2's streams -> final-normed hidden;
    ``rows_pool`` = (layers, n_rows, kv_bufs, kv_dev, page) -> RowsPool; ``conv_dtype`` = rank 0's conv state dtype."""

    def __init__(self, root: str, role: str, stage, rows_pool: Callable[..., Any], chunk: int, link=None,
                 embed: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
                 final_hidden: Optional[Callable[[torch.Tensor], torch.Tensor]] = None, conv_dtype: torch.dtype = torch.bfloat16,
                 kv_attach: Optional[Callable[[str], Any]] = None, log: Callable[[str], None] = print,
                 chunk_for: Optional[Callable[[int], Any]] = None, split: Optional[int] = None, card=None,
                 depth_bytes: Optional[Callable[[int], int]] = None):
        """``chunk`` = the longest chunk this stage takes; ``chunk_for(n)`` (stage 1) = the planner's (k, chunk) -- or a chunk -- for a job of
        n positions (:class:`ChunkPlanner`), None = (``split``, ``chunk``). Stage 1 writes the job's k and chunk into the running job before
        stage 2 sees it; stage 2 runs [k, n) and takes the chunks as stage 1 sends them. ``split`` = the k without a plan (None: every
        block of the stage). ``card`` = this stage's CardRates (formhp_pdv100_plan): the job's activations booked, the rest of the card
        holds streamed blocks resident (PStage.set_capacity); None = two slots. ``depth_bytes(ctx)`` = what a sparse-MQA layer holds beyond
        its chunk rows at depth ctx (formhp_pdv100_block.sdsa_depth_bytes), booked with the activations."""
        if role not in ("s1", "s2"):
            raise ValueError(f"{MARK}: role {role!r}")
        self.root, self.role, self.stage, self.rows_pool, self.chunk = root, role, stage, rows_pool, int(chunk)
        self.chunk_for = chunk_for
        self.split = None if split is None else int(split)
        self.card = card
        self.depth_bytes = depth_bytes
        self.link, self.embed, self.final_hidden, self.conv_dtype = link, embed, final_hidden, conv_dtype
        self.kv_attach, self.log = kv_attach, log
        self._kv: Dict[str, Any] = {}
        self._kv_lock = threading.Lock()                  # the early attach (attach_ahead's thread) against a job's _open
        #: (F2's time comparison on rank 0): stage 1's price of a job -- its planner, scaled by the measured actual /
        #: planned of finished jobs (routed-only jobs and whole-stream jobs apart; the first measurement replaces the start value 1.0)
        self._corr: Dict[str, float] = {"routed": 1.0, "full": 1.0}
        self._corr_n: Dict[str, int] = {}
        self._plan_s: Dict[str, float] = {}
        self.kv_expect = 0                                # the host copy's buffer count (2 per attention layer; boot sets it)
        for d in ("jobs", "running"):
            os.makedirs(os.path.join(root, d), exist_ok=True)
        #: 22.12. (both V100s off the bus in the first 0.4 s they computed together): who computes now, the pauses of stage 2, the mode of a pass
        self.load = LO.LoadMark(os.path.join(root, "load.mark"), role)
        self._load_said = ""

    def load_mode(self) -> str:
        """How the two cards share their supply in the pass that begins (formhp_pdv100_load.mode_of); a change is named once."""
        mode = LO.mode_of(self.root)
        if mode != self._load_said:
            self.log(f"{LO.MARK} {self.role}: mode {mode}" + (f" (before: {self._load_said})" if self._load_said else ""))
            self._load_said = mode
        return mode

    # -- the mailbox ----------------------------------------------------------------------------------------------------------------------
    def _progress(self, rid: str, done: int, s: float) -> None:
        """Positions [0, done) of ``rid`` finished on this stage after ``s`` seconds (rank 0's F1 reads it)."""
        from flliper.srt import formhp_pdv100_adopt as AD

        p = AD.progress_path(self.root, rid, self.role)
        with open(p + ".tmp", "w") as f:
            json.dump({"done": int(done), "s": round(float(s), 3), "t": _now()}, f)
        os.replace(p + ".tmp", p)

    def heartbeat(self) -> None:
        """alive.<stage>: fresh every ~2 s (rank 0's alive check reads its age) and it names the stage for the displays (anzeige 21.12.)
        -- written whole (tmp + rename)."""
        p = os.path.join(self.root, f"alive.{self.role}")
        st = self.stage
        body = {"role": self.role, "pid": os.getpid(), "card": self._bdf(), "blocks": [st.order[0], st.order[-1]] if getattr(st, "order", None) else [],
                "fixed": sorted(int(b) for b in getattr(st, "fixed", ())), "t_ms": int(_now() * 1000)}
        if getattr(self, "_have_idle", None) is not None:      # the planner of stage 1 reads the peer card's measured room here
            body["have_mib"] = int(self._have_idle)
            body["slot_mib"] = int(getattr(st, "slot_bytes", 0) // 2**20)
        try:
            with open(p + ".tmp", "w") as f:
                json.dump(body, f)
            os.replace(p + ".tmp", p)
        except OSError:
            with open(p, "a"):
                os.utime(p, None)

    def measure_have(self) -> Optional[int]:
        """What this card holds for slots + a job now, MiB --
        the driver's free + the allocator's reserved-but-unused + the slots themselves (they are the job's to resize). Kept as the idle
        value (READY, after each job) for the heartbeat; None off the card."""
        st = self.stage
        dev = getattr(st, "dev", None)
        if dev is None or dev.type != "cuda":
            return None
        free, _total = torch.cuda.mem_get_info(dev)
        spare = torch.cuda.memory_reserved(dev) - torch.cuda.memory_allocated(dev)
        have = int((free + spare + len(getattr(st, "slots", []) or []) * int(getattr(st, "slot_bytes", 0) or 0)) // 2**20)
        self._have_idle = have
        return have

    def _bdf(self) -> str:
        """The stage's card as its PCI address (00000000:14:00.0), or "" off the card."""
        if getattr(self, "_bdf_s", None) is None:
            self._bdf_s = ""
            try:
                dev = self.stage.dev
                if dev.type == "cuda":
                    pr = torch.cuda.get_device_properties(dev)
                    self._bdf_s = f"{int(getattr(pr, 'pci_domain_id', 0)):08X}:{int(pr.pci_bus_id):02X}:{int(pr.pci_device_id):02X}.0"
            except Exception:  # noqa: BLE001 -- a name for the displays, never a failure
                self._bdf_s = ""
        return self._bdf_s

    def _status(self, **kw) -> None:
        """status.<stage>.json for the displays: the job running (rid, k, chunk, done, total, prefix, ms since its start) and the last one done
        (positions, ms, tokens/s, card peak in MiB) -- ints and strings only, written whole."""
        cur = dict(getattr(self, "_status_d", {}) or {})
        cur.update(kw)
        cur["t_ms"] = int(_now() * 1000)
        self._status_d = cur
        p = os.path.join(self.root, f"status.{self.role}.json")
        try:
            with open(p + ".tmp", "w") as f:
                json.dump(cur, f)
            os.replace(p + ".tmp", p)
        except OSError:
            pass

    def _claim(self) -> Optional[Dict[str, Any]]:
        """Stage 1: the oldest job, renamed into running/ (atomic: one stage 1). Stage 2: the oldest running job it has not served."""
        from flliper.srt import formhp_pdv100_adopt as AD

        if self.role == "s1":
            jobs = sorted((os.path.getmtime(os.path.join(self.root, "jobs", f)), f) for f in os.listdir(os.path.join(self.root, "jobs"))
                          if f.endswith(".json"))
            for _, f in jobs:
                src, dst = os.path.join(self.root, "jobs", f), os.path.join(self.root, "running", f + ".claim")
                try:
                    os.rename(src, dst)
                except OSError:
                    continue
                with open(dst) as fh:
                    job = json.load(fh)
                if os.path.exists(AD.dead_path(self.root, str(job.get("rid")))):
                    self.log(f"{MARK} s1 rid={job.get('rid')}: rank 0 gave it back before it started -- dropped")
                    self._end(str(job.get("rid")))
                    try:
                        os.unlink(dst)
                    except OSError:
                        pass
                    continue
                job["_claim"] = dst                     # published as running/<f> with its k and chunk (run_job), then stage 2 sees it
                return job
            return None
        run = sorted((os.path.getmtime(os.path.join(self.root, "running", f)), f) for f in os.listdir(os.path.join(self.root, "running"))
                     if f.endswith(".json"))
        for _, f in run:
            done = os.path.join(self.root, "running", f + ".s2")
            if os.path.exists(done):
                continue
            with open(os.path.join(self.root, "running", f)) as fh:
                job = json.load(fh)
            open(done, "w").close()
            job["_file"] = f
            if os.path.exists(AD.dead_path(self.root, str(job.get("rid")))):
                # rank 0 gave it back: stage 1 runs or ran it into the link -- its chunks are read off (up to its LAST), then forgotten
                self.log(f"{MARK} s2 rid={job.get('rid')}: rank 0 gave it back before stage 2 started -- its chunks read off")
                self._end(str(job.get("rid")))
                self._after_failure(job)
                self._forget_running(job)
                continue
            return job
        return None

    def _kv_bufs(self, index_path: str, layers: List[int]):
        if not index_path or self.kv_attach is None:
            return None
        with self._kv_lock:
            if index_path not in self._kv:
                self._kv[index_path] = self.kv_attach(index_path)
            return self._kv[index_path]

    PRICE_GRID = (64, 256, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)

    def publish_price(self) -> Optional[str]:
        """Stage 1's price for rank 0's F2 comparison: its planner (``chunk_for.plan``, depth 0) over a grid of job sizes, times the measured
        ratio of its finished jobs (routed-only sizes and whole-stream sizes apart) -> <group>/p_price.json {t, grid [[u, s]], corr, n}."""
        plan = getattr(self.chunk_for, "plan", None)
        if self.role != "s1" or plan is None:
            return None
        rr = int(getattr(self.stage, "routed_rows", 0) or 0)
        grid = []
        for u in self.PRICE_GRID:
            try:
                sec = float(plan(int(u), 0)[3])
            except Exception:  # noqa: BLE001 -- a size the card cannot plan: the grid ends there
                break
            grid.append([int(u), round(sec * self._corr["routed" if 0 < u <= rr else "full"], 3)])
        body = {"t": round(_now(), 3), "grid": grid, "corr": dict(self._corr), "n": dict(self._corr_n), "routed_rows": rr}
        path = os.path.join(self.root, "p_price.json")
        try:
            with open(path + ".tmp", "w") as f:
                json.dump(body, f)
            os.replace(path + ".tmp", path)
        except OSError as exc:
            self.log(f"{MARK} {self.role} the price not published ({exc}) -- rank 0 prices P by its start value")
            return None
        return path

    def note_job_time(self, rid: str, positions: int, dt: float) -> None:
        """A finished job's stage-1 seconds against STAGE 1's part of its plan (pd86, 22.12.: held against the whole pipeline's plan the ratio learnt
        0.92 where 1.06 was right -- the price said 17.75 s for a 59k job that came after 20.5): the ratio of its kind (routed-only up to routed_rows, else
        whole stream) moves (EMA 0.3; the first one replaces the start value), the price -- the whole pipeline's plan times it -- republished."""
        ps = self._plan_s.pop(str(rid), None)
        if not ps or ps <= 0 or dt <= 0:
            return
        kind = "routed" if 0 < int(positions) <= int(getattr(self.stage, "routed_rows", 0) or 0) else "full"
        r = max(0.2, min(5.0, float(dt) / float(ps)))
        n = int(self._corr_n.get(kind, 0))
        a = 0.3 if n else 1.0
        self._corr[kind] = round((1.0 - a) * self._corr.get(kind, 1.0) + a * r, 4)
        self._corr_n[kind] = n + 1
        self.publish_price()

    def attach_ahead(self, stop: threading.Event, expect: Optional[int] = None, poll_s: float = 0.5) -> Optional[str]:
        """(plan 2): the K/V host copy attached -- mapped, every buffer registered under this process's driver -- as soon
        as rank 0 names it in <group>/kvshm.json with all ``expect`` buffers (2 per attention layer), not in the first job's _open (the
        first pass after the boot ran 3.5x slow on s1). A job that comes first attaches as before (the lock: one attach). -> the
        index attached, None on stop or without a host copy."""
        from flliper.srt import formhp_pdv100_kvshm as KVS

        if self.kv_attach is None:
            return None
        want = int(expect if expect is not None else self.kv_expect)
        mk = os.path.join(self.root, KVS.GROUP_MARKER)
        while not stop.is_set():
            idx, regs = "", []
            try:
                with open(mk) as f:
                    idx = str(json.load(f).get("index") or "")
                with open(idx) as f:
                    regs = list(json.load(f).get("regions") or [])
            except (OSError, ValueError):
                pass
            if idx and regs and len(regs) >= max(1, want):
                t0 = _now()
                had = idx in self._kv
                self._kv_bufs(idx, [])
                if not had:
                    self.log(f"{MARK} {self.role} K/V host copy attached ahead of the first job: {len(regs)} buffer(s), "
                             f"{sum(int(r.get('nbytes', 0)) for r in regs) / 2**30:.2f} GiB registered in {_now() - t0:.1f} s ({os.path.basename(idx)})")
                return idx
            stop.wait(poll_s)
        return None

    # -- one job --------------------------------------------------------------------------------------------------------------------------
    def run_job(self, job: Dict[str, Any]) -> str:
        from flliper.srt import formhp_pdv100_adopt as AD
        from flliper.srt import formhp_pdv100_handoff as HO
        from flliper.srt import formhp_pdv100_worker as W
        from flliper.srt.models import mistral_large_5 as M

        rid, tokens, n = str(job["rid"]), job["tokens"], int(job["n"])
        n_kv = int(job.get("n_kv") or (n - 1))                 # rank 0's claim geometry (N-2 on a bigram tree: formhp_pdv100_adopt.claim_positions)
        pre = int(job.get("prefix", 0) or 0)                  # a PREFIX job: positions [0, pre) are rank 0's (K / V in the host copy)
        t_job, k_job = self.chunk, self.split
        if self.role == "s1":
            if self.chunk_for is not None:
                try:
                    got = self.chunk_for(n_kv - pre, pre) if pre else self.chunk_for(n_kv)
                    if isinstance(got, tuple):
                        k_job, t_job = int(got[0]), int(got[1])
                    else:
                        t_job = int(got)
                    t_job = max(1, min(self.chunk, t_job))
                except Exception as exc:  # noqa: BLE001 -- the planner's refusal is named, the job runs at the boot's k and chunk
                    self.log(f"{MARK} s1 rid={rid}: no plan ({type(exc).__name__}: {str(exc)[:160]}) -- k {self.split}, chunk {self.chunk}")
            claim = job.pop("_claim", None)
            if claim:                                         # the job with its plan for stage 2, then the claim goes
                pub = dict(job, k=k_job, chunk=t_job, plan_s=getattr(self.chunk_for, "last_s", None), t_claim=_now())
                dst = claim[:-len(".claim")]
                with open(dst + ".tmp", "w") as fh:
                    json.dump(pub, fh)
                os.replace(dst + ".tmp", dst)
                try:
                    os.unlink(claim)
                except OSError:
                    pass
        else:
            k_job = int(job["k"]) if job.get("k") is not None else self.split
            t_job = int(job.get("chunk") or self.chunk)
        st = self.stage
        mine = [b for b in st.order if k_job is None or ((b < k_job) if self.role == "s1" else (b >= k_job))]
        bounds = [pre + x for x in chunk_bounds(n_kv - pre, t_job)]
        cap = self._capacity(mine, t_job, n_kv)
        if st.dev.type == "cuda":
            torch.cuda.reset_peak_memory_stats(st.dev)
        sd = [b for b in mine if st.blocks[b].spec.mixer != M.MIXER_GDP]
        page = torch.tensor(job["rows"][:n_kv], dtype=torch.int64)
        kv = self._kv_bufs(job.get("kvshm_index", ""), sd)
        rows = self.rows_pool(sd, n_kv, kv, page)
        jb = W.new_job(st, job_key(rid), bounds, rows, ids=mine)
        self._cur = (jb.rid, bounds)
        meter = getattr(st, "take_meter", None)
        if meter is not None:
            meter()                                           # what the warm-up / an earlier job left
        link_ms: List[float] = []
        dead = AD.dead_path(self.root, rid)
        if pre:                                               # the prefix's index rows and GDP anchor, as rank 0 packed them
            from flliper.srt import formhp_pdv100_block as Bk

            pblk, _phdr, pv = HO.open_package(job["prefix_pkg"])
            try:
                for L in sd:
                    rows.ik[L][:pre] = pv[f"index.{L}"].to(rows.ik[L].device)
                for b in list(jb.gdp):
                    jb.gdp[b] = Bk.state_from_pool(pv[f"gdp.{b}.S"], pv[f"gdp.{b}.conv"], st.kernels.act, st.dev)
            finally:
                pblk.owner = False
                pblk.release()
        self.log(f"{MARK} {self.role} rid={rid}: k={k_job} blocks {mine[0] if mine else '-'}..{mine[-1] if mine else '-'}, chunk {t_job}, "
                 f"slots {cap} (block cache)")
        self._status(running={"rid": rid, "k": -1 if k_job is None else int(k_job), "chunk": int(t_job), "done": int(pre), "total": int(n_kv),
                              "prefix": int(pre), "ms": 0}, slots=int(cap))
        t0 = _now()
        hidden: List[torch.Tensor] = []
        w = int(job.get("hidden_w", 0) or 0)
        ids = torch.tensor(tokens[:n_kv], dtype=torch.int64)

        hidden_tail: List[torch.Tensor] = []
        stop_path = AD.stop_path(self.root, rid)

        def stop_at() -> Optional[int]:
            try:
                with open(stop_path) as f:
                    return int(json.load(f)["at"])
            except (OSError, ValueError, KeyError):
                return None

        def gone() -> Optional[str]:
            if os.path.exists(dead):
                return "rank 0 gave the job back"
            if self.role == "s1" and os.path.exists(AD.failure_path(self.root, rid, "s2")):
                return "stage 2 failed it"
            return None

        def take(i: int) -> Optional[torch.Tensor]:
            why = gone()
            if why is not None:                                       # stage 2 stops waiting: an END at -1 (the job aborted)
                self.link.put_end(-1, jb.rid)
                self._sent_last = jb.rid
                raise JobGone(f"{why} before chunk {i}")
            at = stop_at()
            if at is not None and bounds[i] >= at and i > 0:          # user F1: rank 0 takes [bounds[i], N) -- the chunks before are done
                self.link.put_end(bounds[i], jb.rid)
                self._sent_last = jb.rid
                return None
            return self.embed(ids[bounds[i]:bounds[i + 1]])

        def take_link(i: int):
            t_w = _now()
            while True:
                x, first, key, last = self.link.get(st.dev, timeout=3600)
                if int(key) == int(jb.rid):
                    break
                # a chunk of ANOTHER job: what a failed job left in the link (stage 2 died mid-job, stage 1 had sent on) -- dropped, named
                self.log(f"{MARK} s2 rid={rid}: dropped a stale chunk of job key {key} at {first} ({int(x.shape[0])} rows, last {last})")
            link_ms.append(1000.0 * (_now() - t_w))
            if last:
                self._got_last = jb.rid
            if int(x.shape[0]) == 0:
                if int(first) < 0:                                    # stage 1 aborted the job (it failed, or rank 0 gave it back)
                    raise JobGone(f"stage 1 aborted it at chunk {i}")
                return None                                           # stage 1 stopped here (user F1)
            return x, first, last

        def give(i: int, out: torch.Tensor, last: bool) -> None:
            self._progress(rid, jb.bounds[i + 1], _now() - t0)
            run = dict(getattr(self, "_status_d", {}).get("running") or {})
            if run.get("rid") == rid:
                run.update(done=int(jb.bounds[i + 1]), ms=int(1000 * (_now() - t0)))
                self._status(running=run)
            if self.role == "s1":
                t_p = _now()
                self.link.put(out, jb.bounds[i], jb.rid, last)
                link_ms.append(1000.0 * (_now() - t_p))
                if last:
                    self._sent_last = jb.rid
            elif w and self.final_hidden is not None:
                hidden_tail.append(self.final_hidden(out[-w:]).detach())   # the last W rows so far (an early stop keeps its own last W)
                while sum(int(h.shape[0]) for h in hidden_tail[1:]) >= w:
                    hidden_tail.pop(0)

        if self.role == "s1":
            done = W.run_stage(st, jb, take, give)
        else:                                                         # stage 2 follows stage 1's chunks
            done = W.run_stage_follow(st, jb, take_link, give)
        bounds = jb.bounds
        n_kv = bounds[done]
        t_pk = _now()
        m = meter() if meter is not None else {}             # (synchronises the card: every K / V write of the job is done)
        self._end(rid)
        why = gone()
        if why is not None:
            raise JobGone(f"{why} after its chunks (no package)")
        hidden = [torch.cat(hidden_tail)[-w:]] if hidden_tail else []
        tens = HO.stage_tensors(jb, st, sd, pre, n_kv - pre, self.conv_dtype, kv_in_host=kv is not None)
        if hidden:
            tens["mtp.hidden"] = hidden[0]
        blk = HO.write_package(AD.package_path(self.root, rid, self.role), tens, {"rid": rid, "stage": self.role, "n_kv": n_kv, "prefix": pre,
                                                                                   "s": round(_now() - t0, 3)})
        blk.owner = False                    # rank 0 removes the file after its import; this process only unmaps
        blk.release()
        pkg_ms = 1000.0 * (_now() - t_pk)
        dt = _now() - t0
        self._meter_line(rid, m, link_ms, pkg_ms, dt, t0)
        tot = dict(getattr(self, "_status_d", {}).get("totals") or {"jobs": 0, "positions": 0})
        tot = {"jobs": int(tot["jobs"]) + 1, "positions": int(tot["positions"]) + int(n_kv - pre)}
        self._status(running=None, totals=tot, last={"rid": rid, "positions": int(n_kv - pre), "ms": int(1000 * dt),
                                                     "tok_s": int((n_kv - pre) / max(dt, 1e-6)),
                                                     "peak_mib": int(torch.cuda.max_memory_allocated(st.dev) // 2**20) if st.dev.type == "cuda" else 0})
        peak = (f", card peak {torch.cuda.max_memory_allocated(st.dev) / 2**30:.2f} GiB allocated / "
                f"{torch.cuda.max_memory_reserved(st.dev) / 2**30:.2f} reserved") if st.dev.type == "cuda" else ""
        self.log(f"{MARK} {self.role} rid={rid}: {n_kv} positions in {done} chunk(s) of <= {max(bounds[i + 1] - bounds[i] for i in range(len(bounds) - 1)) if len(bounds) > 1 else 0}"
                 f"{' (stopped: rank 0 takes the rest, user F1)' if done < len(bounds) - 1 else ''}, {_now() - t0:.1f} s{peak}, package written")
        mem = getattr(self, "_mem", None)
        if mem and st.dev.type == "cuda":
            self.log(f"{MARK} {self.role} rid={rid} memory: card {int(torch.cuda.mem_get_info(st.dev)[1] // 2**20)} MiB, at the start "
                     f"{mem['have_mib']} MiB for slots + the job = {mem['slots']} slot(s) x {mem['slot_mib']} + booked act {mem['act_mib']} "
                     f"+ depth {mem['depth_mib']} + index {mem['index_mib']} + corridor {mem['corridor_mib']}; peak "
                     f"{int(torch.cuda.max_memory_allocated(st.dev) // 2**20)} MiB allocated / {int(torch.cuda.max_memory_reserved(st.dev) // 2**20)} reserved")
        if self.role == "s2":
            self._forget_running(job)
        try:
            self.measure_have()
        except Exception:  # noqa: BLE001 -- an instrument
            pass
        return rid

    def _meter_line(self, rid: str, m: Dict[str, Any], link_ms: List[float], pkg_ms: float, dt: float, t0: float) -> None:
        """(instruments): the job's time in its parts -- compute, the compute stream's waits for streamed bytes, the
        H2D (bytes, the copies' own ms, GB/s), the link (stage 1: the puts; stage 2: the waits for chunks, the first = the pipeline's
        fill), the package; the experts routed per MoE block and the bytes of the unrouted experts in the fetched blocks."""
        if not m:
            return
        h2d_b = int(m.get("h2d_bytes", 0))
        h2d_ms = float(m.get("h2d_ms", 0.0))
        routed = m.get("routed") or {}
        shares = [r / e for r, e in routed.values() if e]
        first = link_ms[0] if link_ms else 0.0
        rest = sum(link_ms[1:]) if len(link_ms) > 1 else 0.0
        self.log(f"{MARK} {self.role} rid={rid} time: wall {1000 * dt:.0f} ms = compute {m.get('compute_ms', 0.0):.0f} + waits for bytes "
                 f"{m.get('wait_ms', 0.0):.0f} + link {first + rest:.0f} ({'puts' if self.role == 's1' else f'first chunk {first:.0f}, then {rest:.0f}'})"
                 f" + package {pkg_ms:.0f} + rest; H2D {h2d_b / 2**30:.2f} GiB in {h2d_ms:.0f} ms "
                 f"({(h2d_b / 1e9) / max(h2d_ms / 1000.0, 1e-9):.1f} GB/s), {sum((m.get('fetches') or {}).values())} fetch(es); experts routed "
                 f"{(100.0 * sum(shares) / len(shares)) if shares else 0.0:.0f}% (mean of {len(shares)} MoE block(s), over the job), unrouted bytes "
                 f"in the fetched blocks {int(m.get('unrouted_bytes', 0)) / 2**30:.2f} GiB; t_end {_now():.3f}")
        bm = m.get("block_ms") or {}
        if bm:
            self.log(f"{MARK} {self.role} rid={rid} blocks ms: " + " ".join(f"{b}:{v:.0f}" for b, v in sorted(bm.items())))
        self._status(meter={"h2d_mib": int(h2d_b // 2**20), "h2d_ms": int(h2d_ms), "wait_ms": int(m.get("wait_ms", 0.0)),
                            "compute_ms": int(m.get("compute_ms", 0.0)), "link_ms": int(first + rest), "package_ms": int(pkg_ms),
                            "routed_pct": int(round(100.0 * sum(shares) / len(shares))) if shares else 0,
                            "unrouted_mib": int(int(m.get("unrouted_bytes", 0)) // 2**20)})

    def _end(self, rid: str) -> None:
        """This stage is through with the job's rows (rank 0 frees a given-back job's rows only then) -- once a job."""
        from flliper.srt import formhp_pdv100_adopt as AD

        if getattr(self, "_ended", None) == rid:
            return
        self._ended = rid
        try:
            if self.stage is not None and getattr(self.stage, "dev", None) is not None and self.stage.dev.type == "cuda":
                torch.cuda.synchronize(self.stage.dev)             # no K / V write of it still in flight
        except Exception:  # noqa: BLE001
            pass
        try:
            open(AD.end_path(self.root, rid, self.role), "w").close()
        except OSError:
            pass

    def _forget_running(self, job: Dict[str, Any]) -> None:
        """Stage 2 is through with a job: its running/ file and stage 2's mark of it go (they were never removed: running/ only grew)."""
        f = os.path.basename(str(job.get("_file") or "")) or (str(job.get("_name") or ""))
        if not f:
            return
        for x in (os.path.join(self.root, "running", f), os.path.join(self.root, "running", f + ".s2")):
            try:
                os.unlink(x)
            except OSError:
                pass

    def _capacity(self, mine: List[int], t_job: int, n_ctx: int) -> int:
        """The block cache for this job: the card's free memory now (the driver's free + the allocator's reserved but
        unused + the slots themselves) minus the job's BOOKED activations (the measured work + row cost x chunk), its index rows and the
        1 GiB corridor -> slots of the stage's slot size, at least 2, at most the job's streamed blocks. Without rates: unchanged."""
        st = self.stage
        S = [b for b in mine if b not in st.fixed]
        if self.card is None or not S or st.dev.type != "cuda" or not st.slot_bytes:
            return len(st.slots)
        from flliper.srt.models import mistral_large_5 as M

        free, _total = torch.cuda.mem_get_info(st.dev)
        spare = torch.cuda.memory_reserved(st.dev) - torch.cuda.memory_allocated(st.dev)
        have = free + spare + len(st.slots) * st.slot_bytes
        n_sd = sum(1 for b in mine if st.blocks[b].spec.mixer != M.MIXER_GDP)
        depth = int(self.depth_bytes(int(n_ctx))) if (n_sd and self.depth_bytes is not None) else 0
        act = float(self.card.act_mib(int(t_job))) * 2**20
        need = act + ChunkPlanner.CORRIDOR_MIB * 2**20 + n_sd * 132 * int(n_ctx) + depth
        n = int(max(0.0, have - need) // st.slot_bytes)
        got = st.set_capacity(max(2, min(len(S), n)))
        self._mem = {"have_mib": int(have // 2**20), "act_mib": int(act // 2**20), "depth_mib": int(depth // 2**20),
                     "index_mib": int(n_sd * 132 * int(n_ctx) // 2**20), "corridor_mib": int(ChunkPlanner.CORRIDOR_MIB),
                     "slots": int(got), "slot_mib": int(st.slot_bytes // 2**20)}
        return got

    # -- passes (lever 0 "Bündeln" +) -------------
    #: jobs one pass takes at most
    PASS_MAX_JOBS = 8

    def _pass_path(self, seq: int) -> str:
        return os.path.join(self.root, "running", f"pass-{int(seq):08d}.json")

    def _stop_at(self, rid: str) -> Optional[int]:
        from flliper.srt import formhp_pdv100_adopt as AD

        try:
            with open(AD.stop_path(self.root, rid)) as f:
                return int(json.load(f)["at"])
        except (OSError, ValueError, KeyError):
            return None

    def _gone(self, rid: str) -> Optional[str]:
        from flliper.srt import formhp_pdv100_adopt as AD

        if os.path.exists(AD.dead_path(self.root, rid)):
            return "rank 0 gave the job back"
        if self.role == "s1" and os.path.exists(AD.failure_path(self.root, rid, "s2")):
            return "stage 2 failed it"
        return None

    def _open(self, job: Dict[str, Any], k_force: Optional[int] = None, k_given: Optional[int] = None) -> "_Run":
        """A job's state on this stage for the passes: stage 1 plans it (its chunk; its split k unless a running job forces the pass's k)
        and publishes it (running/<f> with k / chunk); stage 2 opens it from that file with the pass's k. Its bounds grow pass by pass."""
        from flliper.srt import formhp_pdv100_handoff as HO
        from flliper.srt import formhp_pdv100_worker as W
        from flliper.srt.models import mistral_large_5 as M

        rid, tokens, n = str(job["rid"]), job["tokens"], int(job["n"])
        n_kv = int(job.get("n_kv") or (n - 1))
        pre = int(job.get("prefix", 0) or 0)
        t_job, k_job = self.chunk, self.split
        if self.role == "s1":
            if self.chunk_for is not None:
                try:
                    got = self.chunk_for(n_kv - pre, pre) if pre else self.chunk_for(n_kv)
                    if isinstance(got, tuple):
                        k_job, t_job = int(got[0]), int(got[1])
                    else:
                        t_job = int(got)
                    t_job = max(1, min(self.chunk, t_job))
                except Exception as exc:  # noqa: BLE001 -- named, the boot's k and chunk
                    self.log(f"{MARK} s1 rid={rid}: no plan ({type(exc).__name__}: {str(exc)[:160]}) -- k {self.split}, chunk {self.chunk}")
            if getattr(self.chunk_for, "last_s", None):
                self._plan_s[rid] = float(getattr(self.chunk_for, "last_s1", None) or self.chunk_for.last_s)
            if k_force is not None:
                k_job = int(k_force)                          # it rides in the running job's passes: one split a pass
            claim = job.pop("_claim", None)
            if claim:
                pub = dict(job, k=k_job, chunk=t_job, plan_s=getattr(self.chunk_for, "last_s", None), t_claim=_now())
                dst = claim[:-len(".claim")]
                with open(dst + ".tmp", "w") as fh:
                    json.dump(pub, fh)
                os.replace(dst + ".tmp", dst)
                try:
                    os.unlink(claim)
                except OSError:
                    pass
                job["_file"] = os.path.basename(dst)
        else:
            k_job = int(k_given) if k_given is not None else (int(job["k"]) if job.get("k") is not None else self.split)
            t_job = int(job.get("chunk") or self.chunk)
        st = self.stage
        mine = [b for b in st.order if k_job is None or ((b < k_job) if self.role == "s1" else (b >= k_job))]
        sd = [b for b in mine if st.blocks[b].spec.mixer != M.MIXER_GDP]
        page = torch.tensor(job["rows"][:n_kv], dtype=torch.int64)
        kv = self._kv_bufs(job.get("kvshm_index", ""), sd)
        rows = self.rows_pool(sd, n_kv, kv, page)
        jb = W.new_job(st, job_key(rid), [pre], rows, ids=mine)
        if pre:
            from flliper.srt import formhp_pdv100_block as Bk

            pblk, _phdr, pv = HO.open_package(job["prefix_pkg"])
            try:
                for L in sd:
                    rows.ik[L][:pre] = pv[f"index.{L}"].to(rows.ik[L].device)
                for b in list(jb.gdp):
                    jb.gdp[b] = Bk.state_from_pool(pv[f"gdp.{b}.S"], pv[f"gdp.{b}.conv"], st.kernels.act, st.dev)
            finally:
                pblk.owner = False
                pblk.release()
        run = _Run(rid=rid, key=int(jb.rid), job=job, n=n, n_kv=n_kv, pre=pre, k=k_job, chunk=int(t_job), mine=mine, sd=sd, kv=kv,
                   jb=jb, ids=torch.tensor(tokens[:n_kv], dtype=torch.int64) if self.role == "s1" else None,
                   w=int(job.get("hidden_w", 0) or 0), t0=_now(), pos=pre,
                   plan=[pre + x for x in chunk_bounds(n_kv - pre, int(t_job))])           # the planner's balanced chunks
        self.log(f"{MARK} {self.role} rid={rid}: k={k_job} blocks {mine[0] if mine else '-'}..{mine[-1] if mine else '-'}, chunk {t_job}"
                 + (" (rides in the running job's passes)" if k_force is not None else ""))
        return run

    def _finish(self, run: "_Run") -> None:
        """The job's package (after its end mark: the card synchronised, no K / V write of it in flight), its lines, its status."""
        from flliper.srt import formhp_pdv100_adopt as AD
        from flliper.srt import formhp_pdv100_handoff as HO

        st = self.stage
        n_kv = int(run.jb.bounds[-1])
        self._end(run.rid)
        why = self._gone(run.rid)
        if why is not None:
            raise JobGone(f"{why} after its chunks (no package)")
        hidden = [torch.cat(run.hidden_tail)[-run.w:]] if run.hidden_tail else []
        tens = HO.stage_tensors(run.jb, st, run.sd, run.pre, n_kv - run.pre, self.conv_dtype, kv_in_host=run.kv is not None)
        if hidden:
            tens["mtp.hidden"] = hidden[0]
        blk = HO.write_package(AD.package_path(self.root, run.rid, self.role), tens,
                               {"rid": run.rid, "stage": self.role, "n_kv": n_kv, "prefix": run.pre, "s": round(_now() - run.t0, 3),
                                "bounds": [int(x) for x in run.jb.bounds]})
        blk.owner = False
        blk.release()
        dt = _now() - run.t0
        chunks = len(run.jb.bounds) - 1
        tot = dict(getattr(self, "_status_d", {}).get("totals") or {"jobs": 0, "positions": 0})
        tot = {"jobs": int(tot["jobs"]) + 1, "positions": int(tot["positions"]) + int(n_kv - run.pre)}
        self._status(running=None, totals=tot, last={"rid": run.rid, "positions": int(n_kv - run.pre), "ms": int(1000 * dt),
                                                     "tok_s": int((n_kv - run.pre) / max(dt, 1e-6)), "passes": int(chunks)})
        self.log(f"{MARK} {self.role} rid={run.rid}: {n_kv} positions in {chunks} chunk(s) over {chunks} pass(es)"
                 + (" (stopped: rank 0 takes the rest, user F1)" if n_kv < run.n_kv else "") + f", {dt:.1f} s, package written")
        if self.role == "s1" and n_kv >= run.n_kv:
            self.note_job_time(run.rid, int(n_kv - run.pre), dt)
        if self.role == "s2":
            self._forget_running(run.job)

    def _drop_run(self, run: "_Run", why: str, failed: bool) -> None:
        """A job leaves the passes without a package: gone (rank 0 / stage 1 ended it) or FAILED (this stage's failure file)."""
        from flliper.srt import formhp_pdv100_adopt as AD

        self.log(f"{MARK} {self.role} rid={run.rid} {'FAILED' if failed else 'gone'}: {why[:300]}")
        self._end(run.rid)
        if failed:
            try:
                with open(AD.failure_path(self.root, run.rid, self.role), "w") as f:
                    f.write(why[:300])
            except OSError:
                pass
        if self.role == "s2":
            self._forget_running(run.job)

    def _count(self, key: str, n: int = 1) -> None:
        """The stage's pass counters (passes, passes_shared, riders) in status.<stage>.json for the displays and the acceptance."""
        c = dict(getattr(self, "_status_d", {}).get("counts") or {})
        c[key] = int(c.get(key, 0)) + int(n)
        self._status(counts=c)

    def _pass_budget(self, k, depth: int) -> int:
        """The rows one pass holds: the planner's chunk limit at split ``k`` and the deepest job's depth (the cards' measured room, the depth
        posts), else the boot's chunk. Each job takes at most its own planned chunk of it."""
        cf = self.chunk_for
        if cf is not None and hasattr(cf, "rows_at") and k is not None:
            try:
                return max(1, min(int(self.chunk), int(cf.rows_at(int(k), int(depth)))))
            except Exception:  # noqa: BLE001 -- the boot's chunk then
                pass
        return int(self.chunk)

    def _write_pass(self, seq: int, body: Dict[str, Any]) -> None:
        p = self._pass_path(seq)
        with open(p + ".tmp", "w") as f:
            json.dump(body, f)
        os.replace(p + ".tmp", p)

    def _pass_line(self, seq: int, runs: List[Any], rows: int, k, m: Dict[str, Any], dt: float, extra: str = "") -> None:
        h2d_b = int(m.get("h2d_bytes", 0)) if m else 0
        st = self.stage
        mem = getattr(self, "_mem", None)
        if mem and getattr(st, "dev", None) is not None and st.dev.type == "cuda":
            # The pass's card peak against what it booked
            cap = int(torch.cuda.mem_get_info(st.dev)[1] // 2**20)
            peak_a = int(torch.cuda.max_memory_allocated(st.dev) // 2**20)
            peak_r = int(torch.cuda.max_memory_reserved(st.dev) // 2**20)
            self.log(f"{MARK} {self.role} pass {seq} memory: card {cap} MiB, peak {peak_a} allocated / {peak_r} reserved, at the start "
                     f"{mem['have_mib']} MiB for slots + the pass = {mem['slots']} x {mem['slot_mib']} + booked act {mem['act_mib']} + depth "
                     f"{mem['depth_mib']} + index {mem['index_mib']} + corridor {mem['corridor_mib']}; headroom to the card "
                     f"{cap - peak_r - 541} MiB (541 = the context, READY)")
        lr = getattr(st, "last_routed", None)
        if lr and lr.get("blocks"):                      # (lever 1): the routed-only pass's experts and bytes
            self.log(f"{MARK} {self.role} pass {seq} routed-only: {lr['blocks']} streamed MoE block(s), {lr['experts']} of {lr['of']} experts "
                     f"({100.0 * lr['experts'] / max(1, lr['of']):.0f}%), moved {lr['bytes'] / 2**30:.2f} of {lr['full_bytes'] / 2**30:.2f} GiB "
                     f"(whole blocks {lr['whole']})")
        lp = getattr(st, "last_predict", None)
        if lp and lp.get("blocks"):                      # How well the previous block's input predicts a block's experts
            stride = int(getattr(getattr(getattr(st, "tm", None), "index", None), "stride", 0) or 0)
            miss, waste = lp["true"] - lp["hit"], lp["pred"] - lp["hit"]
            self.log(f"{MARK} {self.role} pass {seq} predict: {lp['blocks']} block(s), recall {100.0 * lp['hit'] / max(1, lp['true']):.0f}% "
                     f"precision {100.0 * lp['hit'] / max(1, lp['pred']):.0f}% (hit {lp['hit']}, missed {miss}, wasted {waste} experts; "
                     f"early {lp['hit'] * stride / 2**30:.2f} GiB, late {miss * stride / 2**30:.2f} GiB, extra {waste * stride / 2**30:.2f} GiB)")
        bm = (m.get("block_ms") or {}) if m else {}
        if bm:                                           # (plan 1): which blocks a slow pass spent its compute in
            self.log(f"{MARK} {self.role} pass {seq} blocks ms: " + " ".join(f"{b}:{v:.0f}" for b, v in sorted(bm.items())))
        self.log(f"{MARK} {self.role} pass {seq}: {len(runs)} job(s) {','.join(r.rid[:12] for r in runs)}, {rows} rows, k={k}, "
                 f"{1000 * dt:.0f} ms = compute {m.get('compute_ms', 0.0) if m else 0:.0f} + waits for bytes {m.get('wait_ms', 0.0) if m else 0:.0f} "
                 f"(the first block began after {m.get('start_ms', 0.0) if m else 0:.0f}); "
                 f"H2D {h2d_b / 2**30:.2f} GiB in {m.get('h2d_ms', 0.0) if m else 0:.0f} ms, {sum((m.get('fetches') or {}).values()) if m else 0} fetch(es); "
                 f"t_end {_now():.3f}{extra}")

    def serve_passes_s1(self, stop: threading.Event, idle_s: float = 0.05) -> int:
        """Stage 1 in passes: every waiting job joins (the shortest rests first -- a big job's next chunk takes the small ones along, its
        chunk shortened by their rows); one pass = one stream of the blocks for all of them; the manifest (running/pass-<seq>.json: the
        pass's k, its jobs' chunks in link order, the ends) before the link carries them."""
        from flliper.srt import formhp_pdv100_worker as W

        st = self.stage
        active: List[_Run] = []
        seq, served = 0, 0
        meter = getattr(st, "take_meter", None)
        while not stop.is_set():
            if not os.path.isdir(os.path.join(self.root, "jobs")):
                self.log(f"{MARK} s1: the group's mailbox {self.root} is gone -- stopping after {served} job(s)")
                break
            try:
                while len(active) < self.PASS_MAX_JOBS:
                    job = self._claim()
                    if job is None:
                        break
                    try:
                        rides = bool(active)
                        active.append(self._open(job, k_force=active[0].k if active else None))
                        if rides:
                            self._count("riders")                 # A job that joined a running job's passes
                    except Exception as exc:  # noqa: BLE001 -- that job only
                        self._drop_run(_Run.stub(job), f"{type(exc).__name__}: {exc}", failed=True)
            except FileNotFoundError:
                continue
            if not active:
                self.load.compute(False)
                time.sleep(idle_s)
                continue
            k, blocks = active[0].k, active[0].mine
            budget = self._pass_budget(k, max(r.n_kv for r in active))
            items, ends = [], []
            for run in sorted(active, key=lambda r: r.n_kv - r.pos):
                why = self._gone(run.rid)
                if why is not None:
                    ends.append((run, -1, why))
                    continue
                at = self._stop_at(run.rid)
                if at is not None and run.pos >= at and run.pos > run.pre:
                    ends.append((run, run.pos, "user F1: rank 0 takes the rest"))
                    continue
                nxt = next((b for b in run.plan if b > run.pos), run.n_kv)   # the job's next planned chunk end (balanced chunks)
                rows_j = min(nxt - run.pos, budget)
                if rows_j <= 0:
                    continue
                items.append((run, run.pos, run.pos + rows_j))
                budget -= rows_j
            self._write_pass(seq, {"seq": seq, "k": k, "t": round(_now(), 3),
                                   "ends": [{"rid": r.rid, "key": r.key, "at": int(at)} for r, at, _w in ends],
                                   "items": [{"rid": r.rid, "key": r.key, "first": int(a), "rows": int(b - a), "last": bool(b == r.n_kv),
                                              "job": r.job.get("_file", "")} for r, a, b in items]})
            for run, at, why in ends:
                self.link.put_end(at, run.key)
                active.remove(run)
                if at < 0:
                    self._drop_run(run, why, failed=False)
                    continue
                try:
                    self._finish(run)
                    served += 1
                except JobGone as exc:
                    self._drop_run(run, str(exc), failed=False)
            if items:
                if meter is not None:
                    meter()
                if st.dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(st.dev)
                self._capacity(blocks, sum(b - a for _r, a, b in items), max(b for _r, _a, b in items))
                mode = self.load_mode()
                t0 = _now()
                try:
                    w_ms = self.load.announce(mode, seq, self.log, stop=stop.is_set)  # my card starts: not beside stage 2 at full speed
                    t0 = _now()
                    xs = [self.embed(r.ids[a:b]) for r, a, b in items]
                    res = st.run_chunks([W.PassItem(x, r.jb.gdp, r.jb.rows, a) for x, (r, a, b) in zip(xs, items)], ids=blocks)
                except Exception as exc:  # noqa: BLE001 -- the pass's jobs fail; stage 2 gets an END at -1 for each in their slots
                    self.load.compute(False)
                    if isinstance(exc, LO.LoadTimeout):       # stage 2 hangs: no further job may wait for it
                        from flliper.srt import formhp_pdv100_adopt as AD

                        with open(AD.hold_path(self.root), "a"):
                            pass
                        self.log(f"{LO.MARK} s1: the group HOLDS itself (its hold file is set): {exc}")
                    for r, _a, _b in items:
                        self.link.put_end(-1, r.key)
                        active.remove(r)
                        self._drop_run(r, f"{type(exc).__name__}: {exc}", failed=True)
                    seq += 1
                    continue
                for (r, a, b), (out, _sn) in zip(items, res):
                    last = b == r.n_kv
                    self.link.put(out, a, r.key, last)
                    r.jb.bounds.append(int(b))
                    r.pos = int(b)
                    if r.pos not in r.plan and r.pos < r.n_kv:           # shortened in a shared pass: the rest re-planned in balanced chunks
                        r.plan = [r.pos + x for x in chunk_bounds(r.n_kv - r.pos, r.chunk)]
                    self._progress(r.rid, int(b), _now() - r.t0)
                if all(r.pos >= r.n_kv for r in active):
                    self.load.compute(False)                 # the link took the last chunk: my card is idle, stage 2 need not rest any more
                m = meter() if meter is not None else {}
                self._count("passes")
                if len(items) > 1:
                    self._count("passes_shared")              # Passes with more than one job
                self._pass_line(seq, [r for r, _a, _b in items], sum(b - a for _r, a, b in items), k, m, _now() - t0,
                                f"; waited {w_ms:.0f} ms for stage 2 (mode {mode})" if w_ms >= 1.0 else "")
                for r, a, b in items:
                    if b == r.n_kv:
                        active.remove(r)
                        try:
                            self._finish(r)
                            served += 1
                        except JobGone as exc:
                            self._drop_run(r, str(exc), failed=False)
                        except Exception as exc:  # noqa: BLE001
                            self._drop_run(r, f"{type(exc).__name__}: {exc}", failed=True)
                try:
                    self.measure_have()
                except Exception:  # noqa: BLE001
                    pass
            seq += 1
        return served

    def _take_key(self, key: int, timeout: float = 3600.0):
        """The link's next slot of job ``key``: a slot of ANOTHER job is what a failed pass left -- dropped, named."""
        st = self.stage
        while True:
            x, first, k, last = self.link.get(st.dev, timeout=timeout)
            if int(k) == int(key):
                return x, first, last
            self.log(f"{MARK} s2: dropped a stale slot of job key {k} at {first} ({int(x.shape[0])} rows, last {last}), {key} was next")

    def serve_passes_s2(self, stop: threading.Event, idle_s: float = 0.05) -> int:
        """Stage 2 in passes: stage 1's manifests in order; each pass's ends first, then its chunks from the link; ONE run of the blocks
        for all of them; a job's package when its last chunk came (or its F1 end)."""
        from flliper.srt import formhp_pdv100_worker as W

        st = self.stage
        active: Dict[str, _Run] = {}
        seq, served = 0, 0
        meter = getattr(st, "take_meter", None)
        while not stop.is_set():
            if not os.path.isdir(os.path.join(self.root, "running")):
                self.log(f"{MARK} s2: the group's mailbox {self.root} is gone -- stopping after {served} job(s)")
                break
            mp = self._pass_path(seq)
            try:
                with open(mp) as f:
                    man = json.load(f)
            except (OSError, ValueError):
                time.sleep(idle_s)
                continue
            for e in man.get("ends", []):
                x, first, _last = self._take_key(int(e["key"]))
                run = active.pop(str(e["rid"]), None)
                if run is None:
                    continue
                if int(first) < 0:
                    self._drop_run(run, "stage 1 aborted it", failed=False)
                    continue
                try:
                    self._finish(run)
                    served += 1
                except JobGone as exc:
                    self._drop_run(run, str(exc), failed=False)
            items = []
            for it in man.get("items", []):
                rid = str(it["rid"])
                run = active.get(rid)
                if run is None:
                    try:
                        with open(os.path.join(self.root, "running", str(it["job"]))) as f:
                            job = json.load(f)
                        job["_file"] = str(it["job"])
                        run = active[rid] = self._open(job, k_given=man.get("k"))
                    except Exception as exc:  # noqa: BLE001 -- its chunk still has to leave the link
                        self._take_key(int(it["key"]))
                        self._drop_run(_Run.stub({"rid": rid, "_file": str(it.get("job", ""))}), f"{type(exc).__name__}: {exc}", failed=True)
                        continue
                x, first, last = self._take_key(int(it["key"]))
                if int(x.shape[0]) == 0:                       # stage 1's pass failed: an END at -1 in this chunk's slot
                    active.pop(rid, None)
                    self._drop_run(run, "stage 1 aborted it (its pass failed)", failed=False)
                    continue
                if int(first) != int(run.jb.bounds[-1]):
                    raise RuntimeError(f"{MARK} s2 rid={rid}: a chunk at {first}, {run.jb.bounds[-1]} was next")
                items.append((run, int(first), x, bool(last)))
            if items:
                if meter is not None:
                    meter()
                if st.dev.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(st.dev)
                blocks = items[0][0].mine
                self._capacity(blocks, sum(int(x.shape[0]) for _r, _f, x, _l in items), max(f + int(x.shape[0]) for _r, f, x, _l in items))
                mode, pace = self.load_mode(), getattr(getattr(st, "kernels", None), "pace", None)
                self.load.compute(True)
                if pace is not None:
                    pace.begin(mode)
                t0 = _now()
                try:
                    res = st.run_chunks([W.PassItem(x.to(st.dev), r.jb.gdp, r.jb.rows, f) for r, f, x, _l in items], ids=blocks)
                except Exception as exc:  # noqa: BLE001 -- the pass's jobs fail (stage 1 sees the failure files at its next pass)
                    for r, _f, _x, _l in items:
                        active.pop(r.rid, None)
                        self._drop_run(r, f"{type(exc).__name__}: {exc}", failed=True)
                    os.unlink(mp)
                    seq += 1
                    self.load.compute(False)
                    self.load.done(seq)
                    continue
                for (r, f, x, last), (out, _sn) in zip(items, res):
                    r.jb.bounds.append(f + int(x.shape[0]))
                    if r.w and self.final_hidden is not None:
                        r.hidden_tail.append(self.final_hidden(out[-r.w:]).detach())
                        while sum(int(h.shape[0]) for h in r.hidden_tail[1:]) >= r.w:
                            r.hidden_tail.pop(0)
                    self._progress(r.rid, f + int(x.shape[0]), _now() - r.t0)
                m = meter() if meter is not None else {}             # reads the card's own clock: everything of the pass is computed
                self.load.compute(False)
                self.load.done(seq + 1)                              # mode alone: stage 1 may start its next pass
                self._pass_line(seq, [r for r, _f, _x, _l in items], sum(int(x.shape[0]) for _r, _f, x, _l in items), man.get("k"), m,
                                _now() - t0, f"; rested {pace.rest_ms:.0f} ms in {pace.pieces} pieces beside stage 1 (mode {mode})"
                                if pace is not None and pace.rest_ms >= 1.0 else "")
                for r, f, x, last in items:
                    if last:
                        active.pop(r.rid, None)
                        try:
                            self._finish(r)
                            served += 1
                        except JobGone as exc:
                            self._drop_run(r, str(exc), failed=False)
                        except Exception as exc:  # noqa: BLE001
                            self._drop_run(r, f"{type(exc).__name__}: {exc}", failed=True)
                try:
                    self.measure_have()
                except Exception:  # noqa: BLE001
                    pass
            try:
                os.unlink(mp)
            except OSError:
                pass
            seq += 1
            self.load.done(seq)                                      # a pass of ends and dropped chunks too
        return served

    def serve(self, stop: threading.Event, idle_s: float = 0.05) -> int:
        """The loop: heartbeats, then the passes (FLLIPER_PDV100_PASSES, default on: every waiting job in one stream of the blocks) or the
        jobs one after the other, until ``stop``. -> jobs served."""
        by_passes = os.environ.get("FLLIPER_PDV100_PASSES", "1") != "0"
        if not by_passes and self.link is not None and self.load_mode() != "free":      # the job-by-job loop knows nothing of the other card's load
            self.log(f"{LO.MARK} {self.role}: FLLIPER_PDV100_PASSES=0 is not taken: only the passes keep the two cards apart (mode free alone allows it)")
            by_passes = True
        if by_passes and self.link is not None:
            beat = threading.Thread(target=self._beat, args=(stop,), daemon=True)
            beat.start()
            return self.serve_passes_s1(stop, idle_s) if self.role == "s1" else self.serve_passes_s2(stop, idle_s)
        return self.serve_jobs(stop, idle_s)

    def serve_jobs(self, stop: threading.Event, idle_s: float = 0.05) -> int:
        """The jobs one after the other (one stream of the blocks a job). -> jobs served."""
        served = 0
        beat = threading.Thread(target=self._beat, args=(stop,), daemon=True)
        beat.start()
        from flliper.srt import formhp_pdv100_adopt as AD

        while not stop.is_set():
            if not os.path.isdir(os.path.join(self.root, "jobs")):
                # the mailbox is gone (the candidate's / operation's rollback removed the group): this stage ends cleanly (device 21.12.:
                # a stage still serving crashed at FileNotFoundError jobs/)
                self.log(f"{MARK} {self.role}: the group's mailbox {self.root} is gone -- stopping after {served} job(s)")
                break
            try:
                job = self._claim()
            except FileNotFoundError:
                continue
            if job is None:
                time.sleep(idle_s)
                continue
            try:
                self.run_job(job)
            except JobGone as exc:                        # rank 0 gave it back / stage 1 aborted it: no failure of this stage
                self.log(f"{MARK} {self.role} rid={job.get('rid')} gone: {str(exc)[:200]}")
                self._end(str(job.get("rid")))
                self._after_failure(job)
                if self.role == "s2":
                    self._forget_running(job)
            except Exception as exc:  # noqa: BLE001 -- the stage lives on; rank 0 gives the request back to its own prefill at once
                why = f"{type(exc).__name__}: {str(exc)[:300]}"
                self.log(f"{MARK} {self.role} rid={job.get('rid')} FAILED: {why}")
                self._end(str(job.get("rid")))           # first: rank 0 holds the rows until both stages are through
                try:
                    with open(AD.failure_path(self.root, str(job.get("rid")), self.role), "w") as f:
                        f.write(why)
                except OSError:
                    pass
                self._after_failure(job)
                if self.role == "s2":
                    self._forget_running(job)
            served += 1
        return served

    def _after_failure(self, job: Dict[str, Any], timeout: float = 600.0) -> None:
        """The link left clean after a failed job (candidate aaeae2c6f2 21.12.: stage 2 died mid-job, the chunks stage 1 had sent
        stayed in the link and the next two jobs read them): stage 1 ends the job's stream with an END slot (stage 2 stops waiting for it);
        stage 2 reads the job's remaining chunks up to its LAST (stops at the first chunk of another job -- never takes the next job's)."""
        if self.link is None:
            return
        key = job_key(str(job.get("rid")))
        try:
            if self.role == "s1":
                if getattr(self, "_sent_last", None) != key:  # the job's stream is not closed yet: an END at -1 (aborted) closes it
                    self.link.put_end(-1, key, timeout=timeout)
                    self._sent_last = key
                return
            if getattr(self, "_got_last", None) == key:       # its LAST (a last chunk / an END) is read already: nothing of it left
                return
            t_end = _now() + float(timeout)
            dropped = 0
            while _now() < t_end:
                h = self.link.peek(timeout=1.0)
                if h is None:
                    continue
                rows, first, k, last = h
                if int(k) != key:
                    break                                     # the next job's: stays for it
                self.link.get(None, timeout=1.0)
                dropped += 1
                if last:
                    self._got_last = key
                    break
            self.log(f"{MARK} s2: after the failed job {job.get('rid')} the link is clean ({dropped} chunk(s) of it read off)")
        except Exception as exc:  # noqa: BLE001 -- named; the next job's discard rule is the second line
            self.log(f"{MARK} {self.role}: cleaning the link after a failure: {type(exc).__name__}: {str(exc)[:160]}")

    def _beat(self, stop: threading.Event) -> None:
        while not stop.is_set():
            try:
                self.heartbeat()
            except OSError:
                pass
            stop.wait(2.0)


# ---------------------------------------------------------------------------------------------------------------------------------------
# the process (one V100, under nvv, the P venv /srv/flliper/v100env-pd)
# ---------------------------------------------------------------------------------------------------------------------------------------
def _ranges(text: str) -> List[int]:
    out: List[int] = []
    for p in [p for p in (text or "").split(",") if p]:
        a, _, b = p.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def boot(ckpt: str, role: str, root: str, split: int, fixed: List[int], chunk: int, moe_slab: Optional[int], device: str = "cuda:0",
         log: Callable[[str], None] = print, tm_open: Optional[Callable[..., Any]] = None, warm: bool = True,
         mix_rows: Optional[int] = None, plan_rates: Optional[List[str]] = None, peer_fixed: Optional[List[int]] = None,
         max_ctx: int = 1 << 20) -> Proc:
    """Everything a stage needs from the checkpoint and the TM form file -> a ready :class:`Proc` (its link created / attached)."""
    from flliper.srt import formhp_pdv100_block as B
    from flliper.srt import formhp_pdv100_kvshm as KVS
    from flliper.srt import formhp_pdv100_link as LK
    from flliper.srt import formhp_pdv100_moe as MO
    from flliper.srt import formhp_pdv100_store as ST
    from flliper.srt import formhp_pdv100_worker as W
    from flliper.srt.layers.moe import formhp_formstore as FS
    from flliper.srt.mem_cache.sparse_mqa_kv_pool import KV_ROW_ALIGN
    from flliper.srt.models import mistral_large_5 as M

    from flliper.srt.configs import mistral_large_5 as C

    dev = torch.device(device)
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    t0 = _now()
    with open(os.path.join(ckpt, "params.json")) as f:
        n_blocks = len(C.mistral_large_5_config_from_params(json.load(f)).blocks)
    # With the peer's fixed blocks known, a stage holds every block the job's split
    # may give it -- stage 1 [0, min(peer fixed)), stage 2 [max(peer fixed) + 1, n) -- and the split k is each job's
    dynamic = bool(peer_fixed)
    if dynamic:
        first, last = (0, min(peer_fixed) - 1) if role == "s1" else (max(peer_fixed) + 1, n_blocks - 1)
    else:
        first, last = (0, int(split) - 1) if role == "s1" else (int(split), n_blocks - 1)
    from flliper.srt import formhp_pdv100_densestore as DS

    dpath = DS.default_path(ckpt)
    records = layouts = None
    if os.path.exists(dpath):
        # the dense store (built once): META modules, the records read by O_DIRECT -- no checkpoint parse, no MXFP8 pack on the CPU
        store = DS.open_store(dpath, ckpt=ckpt)
        m, cfg = DS.meta_model(ckpt, first, last, with_embed=(role == "s1"), with_head=(role == "s2"))
        records = {b: store.record(b, pin=(device != "cpu")) for b in m.block_ids}
        layouts = {b: store.layout(b) for b in m.block_ids}
        if role == "s1":
            m.embed_tokens = torch.nn.Parameter(store.extra("embed_tokens"), requires_grad=False)
        if role == "s2":
            m.readout_logit = torch.nn.Parameter(store.extra("readout_logit"), requires_grad=False)
            m.norm = torch.nn.Parameter(store.extra("norm"), requires_grad=False)
        log(f"{MARK} {role}: blocks {first}..{last} from the dense store {dpath} ({sum(int(r.numel()) for r in records.values()) / 2**30:.2f} GiB)")
    else:
        log(f"{MARK} {role}: NO dense store at {dpath} -- the blocks are loaded from the checkpoint and packed on the CPU (slow, host load; "
            f"python -m flliper.srt.formhp_pdv100_densestore build {ckpt})")
        m, cfg, _ = W.load_p_model(ckpt, first, last, with_embed=(role == "s1"), with_head=(role == "s2"), log=log)
    moe_all = [i for i, b in enumerate(cfg.blocks) if b.ffn == M.FFN_MOE]
    ordinal = {b: moe_all.index(b) for b in m.block_ids if b in moe_all}
    moe0 = m.blocks[str(next(iter(ordinal)))].moe          # shapes only (meta or loaded alike)
    stage_tm = (tm_open or MO.open_tm)(int(moe0.down_proj.shape[0]), int(moe0.experts_w1_packed.shape[1]), dev, log=log)
    path = FS.default_path(ckpt, ST.FORM)
    hdr = FS.read_header(path)
    why = ST.check_for_stage(hdr, stage_tm)
    if why is not None:
        raise RuntimeError(f"{MARK}: the TM form file {path} is not this stage's: {why}")
    ords = sorted(ordinal.values())
    fixed_set = {int(b) for b in fixed}
    rot = sorted(o for b, o in ordinal.items() if b not in fixed_set)
    fix = sorted(o for b, o in ordinal.items() if b in fixed_set)
    # the streamed ordinals stay in host RAM for the stage's life; the fixed ones only until they are on the card
    shm = os.path.join(root, "tmstore.json") if (dynamic and rot) else None    # the shared store's INDEX (the bytes: a memfd of stage 1)
    if shm is not None and role == "s2":                 # stage 1 loads the middle's experts ONCE; stage 2 maps the same pinned pages
        os.makedirs(root, exist_ok=True)
        t_w = _now()
        while not os.path.exists(shm):
            if _now() - t_w > 900:
                raise RuntimeError(f"{MARK} s2: no shared TM store index {shm} after 900 s")
            time.sleep(1.0)
        idx = ST.StoreIndex.load(shm)
        if sorted(idx.ordinals) != sorted(rot):
            raise RuntimeError(f"{MARK} s2: the shared store holds ordinals {sorted(idx.ordinals)}, this stage streams {sorted(rot)}")
        pb = ST.attach(idx)
        log(f"{MARK} s2: the shared TM store {shm} attached ({idx.nbytes / 2**30:.2f} GiB, {len(idx.ordinals)} blocks, pinned here {pb.pinned})")
    elif shm is not None:
        os.makedirs(root, exist_ok=True)                 # pd62: stage 1 may get here before stage 2 / rank 0 made the mailbox
        try:
            os.unlink(shm)
        except OSError:
            pass
        pb, idx = ST.load_rotating(path, rot, ST.MEMFD, ckpt=ckpt, readers=2, log=log, index_path=shm)
    else:
        pb, idx = ST.load_rotating(path, rot, None, ckpt=ckpt, readers=2, log=log) if rot else (None, None)
    pbf, idxf = ST.load_rotating(path, fix, None, ckpt=ckpt, readers=2, log=log) if fix else (None, None)
    raw_of = ST.checkpoint_raw(ckpt, stage_tm.H, stage_tm.I)
    side_cache: Dict[int, Any] = {}
    any_idx = idx or idxf

    def where(o: int):
        return (pbf, idxf) if o in fix else (pb, idx)

    def side(o: int):
        if o not in side_cache:
            ids = where(o)[1].bad_of(o)
            wts = MO.side_weights(raw_of(o, ids), range(len(ids)), dev)
            side_cache[o] = {e: wts[j] for j, e in enumerate(ids)}
        return side_cache[o]

    class _Index:                                         # the slots' geometry (one layout for every ordinal) + bad records by ordinal
        block_bytes, fields, stride, n_experts = any_idx.block_bytes, any_idx.fields, any_idx.stride, any_idx.n_experts

        @staticmethod
        def bad_of(o: int):
            return where(o)[1].bad_of(o)

    src = W.TmSource(host=lambda o: ST.block_view(where(o)[0], where(o)[1], o), index=_Index(), side=side)
    kern = B.V100Kernels(tm_stage=stage_tm, moe_slab=moe_slab, log=log, mix_rows=int(mix_rows or B.MIX_ROWS))
    stage = W.PStage({i: m.blocks[str(i)] for i in m.block_ids}, fixed, dev, kern, tm=src, ordinal=ordinal, n_slots=2, log=log,
                     records=records, layouts=layouts)
    stage._store_block = pb                    # the streamed experts' host bytes live as long as the stage
    if warm and role == "s2" and dev.type == "cuda":
        _warm_after_s1(root, log)              # in the modes soft and alone neither the kernels' checks nor the warm-up beside stage 1's
    if dev.type == "cuda":                     # before the warm-up: compiles the kernels for this card and holds them to the chains
        B.glue_fp16_check(dev, d=int(cfg.hidden_size), streams=int(cfg.num_residual_streams), log=log)
        B.prompt_prep_check(kern, dev, log=log)
    if pbf is not None:
        pbf.release()                          # the fixed ones are on the card now
    log(f"{MARK} {role}: TM ordinals streamed {rot} (host {0 if pb is None else pb.nbytes / 2**30:.2f} GiB), fixed {fix} (on the card)")
    S, Dm = int(cfg.num_residual_streams), int(cfg.hidden_size)
    link_path = os.path.join(root, "link.blk")
    os.makedirs(root, exist_ok=True)
    if role == "s1":
        if os.path.exists(link_path):
            os.unlink(link_path)
        link = LK.Link.create(link_path, 2, int(chunk), S, Dm)
        # p2p-rest-1228: in the words of the report of all ways between the cards (formhp_way_guard), which these processes take no part in
        log("FORMHP-WAY ERROR handoff V100 (stage 1) -> V100 (stage 2) (a prompt's blocks from stage to stage) goes over the host's RAM: the group's link is a ring in shared memory (formhp_pdv100_link), "
            "the two cards could read each other over the NVIDIA driver")
    else:
        while not os.path.exists(link_path):
            time.sleep(0.5)
        time.sleep(0.5)
        link = LK.Link.attach(link_path, 2, int(chunk), S, Dm)
    if role == "s2":
        m.readout_logit.data = m.readout_logit.data.to(dev)
        m.norm.data = m.norm.data.to(dev)
    attn_ids = [int(x) for x in cfg.full_attention_layer_ids]

    def kv_attach(index_path: str):
        regs = KVS.attach_all(index_path)
        return KVS.layers_from(regs, attn_ids), KVS.dev_ptrs_from(regs, attn_ids)

    def rows_pool(layers, n_rows, kv, page):
        bufs = {L: kv[0][L] for L in layers} if kv is not None else None
        devp = {L: kv[1][L] for L in layers if L in kv[1]} if kv is not None else None
        page = page if kv is not None else None            # no shared host copy: K / V on the card by position
        return B.RowsPool(int(n_rows) + 8, layers, 1, cfg.head_dim, cfg.index_head_dim, KV_ROW_ALIGN, dev, kv_bufs=bufs, kv_page=page,
                          kv_dev=devp)

    def embed(t: torch.Tensor) -> torch.Tensor:
        # the embedding rows [T, D] cross to the card, the S streams are repeated THERE (a third of the bytes of [T, S, D]; the planner's
        # first-stage ingress is the embedding rows)
        return m.embed_rows(m.embed_tokens[t].to(dev))

    from flliper.srt import formhp_kvint8 as _ki

    _rb = int(_ki.geometry(1, cfg.head_dim, KV_ROW_ALIGN).row_bytes)

    def depth_bytes(ctx: int) -> int:
        return B.sdsa_depth_bytes(int(ctx), int(cfg.index_head_dim), _rb)

    proc = Proc(root, role, stage, rows_pool, int(chunk), link=link, embed=embed if role == "s1" else None, split=int(split) if dynamic else None,
                final_hidden=(lambda x: m.final_hidden(x)) if role == "s2" else None, conv_dtype=torch.bfloat16, kv_attach=kv_attach, log=log,
                depth_bytes=depth_bytes)
    proc.kv_expect = 2 * len(attn_ids)
    if role == "s1" and plan_rates:            # the chunk of each job from the planner
        try:
            rates = {}
            for c, pth in zip(("s1", "s2"), plan_rates):
                with open(pth) as f:
                    rates[c] = json.load(f)
            kinds = {i: f"{b.mixer}+{b.ffn}" for i, b in enumerate(cfg.blocks)}
            tm_b = int(any_idx.block_bytes)
            lay_all = {i: (store.layout(i) if records is not None else None) for i in range(len(cfg.blocks))}
            card_b = {i: (lay_all[i].packed_bytes + lay_all[i].fp16_bytes if lay_all[i] is not None else 0) + (tm_b if kinds[i].endswith("moe") else 0)
                      for i in kinds}
            wire_b = {i: (lay_all[i].packed_bytes if lay_all[i] is not None else 0) + (tm_b if kinds[i].endswith("moe") else 0) for i in kinds}
            fx = {"s1": sorted(fixed), "s2": sorted(peer_fixed or [])}
            slot = max((card_b[i] for i in kinds if kinds[i].endswith("moe")), default=0) / 2**20
            slot_mib = {c: 2.0 * slot for c in ("s1", "s2")}
            k_range = (max(fx["s1"]) + 1 if fx["s1"] else 1, min(fx["s2"]) if fx["s2"] else len(kinds) - 1) if dynamic else (split, split)
            proc.chunk_for = ChunkPlanner(cfg, kinds, card_b, wire_b, split, fx, rates, slot_mib, max_ctx, int(chunk), log=log,
                                          k_range=k_range, depth_bytes=depth_bytes)
            proc.card = proc.chunk_for.cards["s1"]

            def _own():
                h = proc._have_idle if getattr(proc, "_have_idle", None) is not None else proc.measure_have()
                return (h, stage.slot_bytes / 2**20) if h else None

            def _peer():
                try:
                    with open(os.path.join(root, "alive.s2")) as fh:
                        b = json.load(fh)
                    return (float(b["have_mib"]), float(b.get("slot_mib") or 0.0)) if b.get("have_mib") else None
                except (OSError, ValueError, KeyError):
                    return None

            proc.chunk_for.have_mib = {"s1": _own, "s2": _peer}
            proc.chunk_for.load_mode = lambda: LO.mode_of(root)
        except Exception as exc:  # noqa: BLE001 -- named; the jobs run at the boot's chunk
            log(f"{MARK} s1: NO chunk planner ({type(exc).__name__}: {str(exc)[:200]}) -- every job at chunk {chunk}")
    if role == "s2" and plan_rates and len(plan_rates) > 1:   # stage 2's own card: its block cache books the job's activations
        try:
            from flliper.srt import formhp_pdv100_plan as PL

            with open(plan_rates[1]) as f:
                r2 = json.load(f)
            kinds2 = {i: f"{b.mixer}+{b.ffn}" for i, b in enumerate(cfg.blocks)}
            proc.card = PL.card_from_rates("s2", r2, kinds2, 0.0, 0.0, ChunkPlanner.IDX_US, ChunkPlanner.ATTN_US)
        except Exception as exc:  # noqa: BLE001
            log(f"{MARK} s2: no card rates for the block cache ({type(exc).__name__}: {str(exc)[:160]}) -- two slots")
    if role == "s2":
        kern.pace = LO.Pacer(proc.load, *_card_marks(dev))
    if warm:                                   # the shapes a job meets: its pieces (the mixer's, the feed-forward's) and a short prompt
        warm_up(proc, sorted({min(int(chunk), max(int(kern.mix_rows or 0), int(kern.ffn_rows or 0), 300)), 300}), (S, Dm), log=log)
    log(f"{MARK} {role} ready in {_now() - t0:.1f} s: blocks {m.block_ids[0]}..{m.block_ids[-1]}, fixed {fixed}, chunk {chunk}, "
        f"pieces mixer {kern.mix_rows} / feed-forward {kern.ffn_rows}, MoE pass {moe_slab}, store {len(ords)} ordinal(s)")
    if dev.type == "cuda":
        try:
            have = proc.measure_have()
            log(card_bytes_line(role, stage, dev) + f"; room for slots + a job {have} MiB (the planner's, published in alive.{role})")
        except Exception as exc:  # noqa: BLE001 -- an instrument
            log(f"{MARK} {role}: no memory table ({type(exc).__name__}: {str(exc)[:120]})")
    return proc


def _card_marks(dev) -> Tuple[Callable[[], Any], Callable[[Any], bool]]:
    """(put a mark into the card's queue, has the card passed it) for stage 2's pauses; off the card everything is done when it is called."""
    if dev.type != "cuda":
        return (lambda: None), (lambda _ev: True)

    def record():
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream(dev))
        return ev
    return record, lambda ev: ev.query()


def _warm_after_s1(root: str, log: Callable[[str], None], limit_s: float = 600.0, step_s: float = 0.5) -> float:
    """Unless both may compute at once (mode free, the default), stage 2 checks its kernels and warms up when stage 1 has. Stage 1 writes alive.s1 after
    its warm-up; a stage 2 without it ends (a group of one stage serves nothing). -> the seconds waited."""
    if LO.mode_of(root) == "free":
        return 0.0
    t0 = time.monotonic()
    p = os.path.join(root, "alive.s1")
    while not os.path.exists(p):
        if time.monotonic() - t0 >= limit_s:
            raise LO.LoadTimeout(f"{LO.MARK} s2: stage 1 is not alive after {limit_s:.0f} s: no warm-up beside it")
        time.sleep(step_s)
    dt = time.monotonic() - t0
    if dt >= 1.0:
        log(f"{LO.MARK} s2: waited {dt:.1f} s for stage 1's warm-up")
    return dt


def card_bytes_line(role: str, stage, dev) -> str:
    """The
    card at READY -- its capacity, what the driver counts used, what the allocator holds (allocated / reserved), the rest of the driver's
    count (the CUDA context, the libraries' workspaces), the fixed blocks' bytes (packed + fp16 + TM), the slots."""
    free, total = torch.cuda.mem_get_info(dev)
    alloc, resv = torch.cuda.memory_allocated(dev), torch.cuda.memory_reserved(dev)
    fixed = 0
    for packed, fp16, tmb in getattr(stage, "_fixed_bufs", {}).values():
        fixed += int(packed.numel()) + int(fp16.numel()) + (int(tmb.numel()) if tmb is not None else 0)
    slots = len(getattr(stage, "slots", []) or []) * int(getattr(stage, "slot_bytes", 0) or 0)
    used = total - free
    mib = lambda x: int(x) // 2**20                                    # noqa: E731
    return (f"{MARK} {role} memory at READY: card {mib(total)} MiB, used {mib(used)} = allocator reserved {mib(resv)} (allocated "
            f"{mib(alloc)}: fixed blocks {mib(fixed)}, slots {mib(slots)} ({len(getattr(stage, 'slots', []) or [])} x "
            f"{mib(getattr(stage, 'slot_bytes', 0) or 0)}), other {mib(alloc - fixed - slots)}) + outside the allocator {mib(used - resv)} "
            f"(CUDA context, libraries); free {mib(free)}")


class ChunkPlanner:
    """Stage 1's chunk per job:
    formhp_pdv100_plan.job_chunk on the boot's layout (split, both stages'
    fixed blocks), the cards' MEASURED rates (stage runs: karte/pdv100/stage_run.py --rates, one file a card) and their memory model.

    Measured constants (named here, every one a device reading of 21.12.): a V100's capacity 16148 MiB, other processes 89 MiB and this
    process's non-torch memory 440 MiB (the OOM report of P group run), the planning corridor 1024 MiB,
    the indexer 9.3 / 74.9 us a query row at 128k / 1M keys and the attention 2.49 us a row (bank)."""

    CAPACITY_MIB, OTHERS_MIB, CONTEXT_MIB, CORRIDOR_MIB = 16148.0, 89.0, 440.0, 1024.0
    IDX_US = {131072: 9.3, 1048576: 74.9}
    ATTN_US = 2.49

    def __init__(self, cfg, kinds: Dict[int, str], card_bytes: Dict[int, int], wire_bytes: Dict[int, int], split: int,
                 fixed: Dict[str, List[int]], rates: Dict[str, Dict[str, Any]], slot_mib: Dict[str, float], max_ctx: int, chunk_max: int,
                 log: Callable[[str], None] = print, k_range: Optional[Tuple[int, int]] = None,
                 depth_bytes: Optional[Callable[[int], int]] = None):
        from flliper.srt import formhp_pdv100_plan as P

        self.P = P
        n = len(kinds)
        self.blocks = tuple(P.Block(i, kinds[i], int(card_bytes[i]), wire=int(wire_bytes[i])) for i in range(n))
        self.geo = P.Geometry(stream_bytes=int(cfg.num_residual_streams) * int(cfg.hidden_size) * 2, embed_bytes=int(cfg.hidden_size) * 2,
                              kv_bytes=2 * 272, index_bytes=132, topk=int(getattr(cfg, "index_topk", 2048) or 2048))
        order = ("s1", "s2")
        room = {c: self.CAPACITY_MIB - self.OTHERS_MIB - self.CONTEXT_MIB - self.CORRIDOR_MIB - float(slot_mib[c]) for c in order}
        self.cards = {c: P.card_from_rates(c, rates[c], kinds, room[c], float(slot_mib[c]), self.IDX_US, self.ATTN_US) for c in order}
        rot = tuple(i for i in range(n) if i not in set(fixed["s1"]) | set(fixed["s2"]))
        self.k_range = (int(split), int(split)) if k_range is None else (int(k_range[0]), int(k_range[1]))
        self.depth_bytes = depth_bytes
        self.chunk_max = int(chunk_max)
        self._fixed_mib = {c: sum(self.blocks[i].nbytes for i in fixed[c]) / 2**20 for c in order}
        self._attn = {}                                       # {k: {card: sparse-MQA layers on its side}}
        self.boots, self.rows_max = {}, {}
        for k in range(self.k_range[0], self.k_range[1] + 1):
            self._attn[k] = {c: sum(1 for i in range(n) if (i < k) == (c == "s1") and self.blocks[i].attn) for c in order}
            rm = self.rows_at(k, int(max_ctx))
            if rm >= 1:
                self.boots[k] = P.BootPlan(order, {c: tuple(sorted(fixed[c])) for c in order}, rot, 0, "", split=k)
                self.rows_max[k] = rm
        if not self.boots:
            raise P.PlanError(f"no split in {self.k_range} holds a chunk on both cards")
        self.log = log
        log(f"{MARK} chunk planner: k in {self.k_range}, fixed s1 {fixed['s1']} s2 {fixed['s2']}, chunk limits "
            + " ".join(f"k{k}={v}" for k, v in sorted(self.rows_max.items())[:: max(1, len(self.rows_max) // 6)])
            + f" (boot chunk {chunk_max}), a chunk row " + " ".join(f"{c}={self.cards[c].act_mib_per_row:.4f}" for c in order) + " MiB")

    def rows_at(self, k: int, ctx: int) -> int:
        """The longest chunk both cards hold at split ``k`` for a job reaching depth ``ctx``: each card's room minus its fixed blocks, the
        job's index rows (132 B a position a sparse-MQA layer) and ONE sparse-MQA layer's depth posts (``depth_bytes``: fp16 index keys,
        staged K / V rows, the pick maps -- candidate aaeae2c6f2 21.12.: the 200k job's depth was not booked), at most the boot's
        chunk. The room: the card's MEASURED one when known (``have_mib[c]()``: mem_get_info of the card at READY / after its last job,
        minus two slots and the corridor -- the fixed blocks are in it already), else the boot's constants."""
        lim = []
        for c in ("s1", "s2"):
            a = int(self._attn[k][c])
            extra = a * 132 * int(ctx) / 2**20
            if a and self.depth_bytes is not None:
                extra += float(self.depth_bytes(int(ctx))) / 2**20
            card = self.cards[c]
            got = None
            fn = (getattr(self, "have_mib", None) or {}).get(c)
            if fn is not None:
                try:
                    got = fn()
                except Exception:  # noqa: BLE001 -- the constants then
                    got = None
            if got:
                have, slot = float(got[0]), float(got[1])
                room = have - 2.0 * slot - self.CORRIDOR_MIB
                lim.append(max(0, int((room - extra - float(card.work_mib)) / float(card.act_mib_per_row))) if card.act_mib_per_row > 0 else 0)
            else:
                lim.append(card.max_rows(self._fixed_mib[c] + extra))
        return min(min(lim), self.chunk_max)

    def plan(self, n: int, prefix: int = 0, parts: Optional[Dict[str, float]] = None) -> Tuple[int, int, int, float]:
        """-> (k, rows a chunk, chunks, planned seconds) of the least planned total over the splits and chunk lengths -- each split's
        chunk limit at THIS job's depth (prefix + n). ``parts`` (filled): ``s1_s`` = stage 1's part of those seconds."""
        best = None
        mode = self.load_mode() if getattr(self, "load_mode", None) is not None else "free"
        for k, bp in self.boots.items():
            rm = self.rows_at(k, int(prefix) + int(n))
            if rm < 1:
                continue
            pt: Dict[str, float] = {}
            t, c, sec = self.P.job_chunk(int(n), int(prefix), bp, self.blocks, self.cards, self.geo, rm, mode=mode, parts=pt)
            if best is None or sec < best[3] - 1e-12:
                best = (k, t, c, sec)
                if parts is not None:
                    parts.update(pt)
        if best is None:
            raise self.P.PlanError(f"no split holds a chunk of a job reaching depth {int(prefix) + int(n)}")
        return best

    def __call__(self, n: int, prefix: int = 0) -> Tuple[int, int]:
        pt: Dict[str, float] = {}
        k, t, c, sec = self.plan(n, prefix, pt)
        self.last_s = float(sec)
        self.last_s1 = float(pt.get("s1_s") or sec)
        self.log(f"{MARK} chunk planner: {n} positions -> k={k}, {c} chunk(s) of {t}, planned {sec:.1f} s")
        return k, t


@dataclasses.dataclass
class _Run:
    """A job on a stage across its passes."""
    rid: str
    key: int
    job: Dict[str, Any]
    n: int = 0
    n_kv: int = 0
    pre: int = 0
    k: Optional[int] = None
    chunk: int = 0
    mine: List[int] = dataclasses.field(default_factory=list)
    sd: List[int] = dataclasses.field(default_factory=list)
    kv: Any = None
    jb: Any = None
    ids: Optional[torch.Tensor] = None
    w: int = 0
    t0: float = 0.0
    pos: int = 0
    hidden_tail: List[torch.Tensor] = dataclasses.field(default_factory=list)
    plan: List[int] = dataclasses.field(default_factory=list)

    @classmethod
    def stub(cls, job: Dict[str, Any]) -> "_Run":
        return cls(rid=str(job.get("rid")), key=job_key(str(job.get("rid"))), job=job)


class JobGone(RuntimeError):
    """Rank 0 gave the job back (its dead marker) or stage 1 aborted it (an END at -1): the stage stops it, writes no package."""


def job_key(rid: str) -> int:
    """A job's key in the link's chunk headers -- the SAME in both stages (candidate aaeae2c6f2 21.12.: abs(hash(rid)) differs
    between processes -- Python's string hash is seeded per process -- so stage 2 could never tell a stale chunk of a failed job)."""
    return int(zlib.crc32(str(rid).encode())) & 0x7FFFFFFF


def chunk_bounds(n: int, chunk: int) -> List[int]:
    """The chunk boundaries of ``n`` positions: ceil(n / chunk) chunks of EQUAL length (+-1), never longer than ``chunk`` -- no short tail
    chunk (a chunk below the stream's break-even pays the whole weight stream for few rows)."""
    n, chunk = int(n), max(1, int(chunk))
    if n <= 0:
        return [0]
    k = -(-n // chunk)
    return [n * i // k for i in range(k + 1)]


def warm_up(proc: "Proc", rows_list: Sequence[int], stream_shape: Tuple[int, int], log: Callable[[str], None] = print) -> float:
    """The first chunk's start-up (block 0 1.4 s, the first attention block 0.8 s at the first job, device)
    belongs to the P start: every row count of ``rows_list`` once through the stage on random streams [rows, S, D] with scratch states
    and rows (the cuBLAS / Triton / TurboMind shapes, the selection and the no-selection path of the indexer). -> seconds."""
    from flliper.srt import formhp_pdv100_worker as W
    from flliper.srt.models import mistral_large_5 as M

    st = proc.stage
    t0 = _now()
    sd = [b for b in st.order if st.blocks[b].spec.mixer != M.MIXER_GDP]
    g = torch.Generator(device="cpu").manual_seed(0)
    watch = W.H2DWatch(st)
    for n in rows_list:
        rows = proc.rows_pool(sd, int(n), None, None)
        if sd and st.dev.type == "cuda":
            # The K / V rows in pinned host memory through a page, as a job has them (variant S) -- without it the start never ran
            # the page, the staging and the gather of a real job, and the watch below saw nothing of them
            rb = int(rows.kv_int8_geometry.row_bytes)
            bufs = {L: tuple(torch.zeros(int(n), 1, rb, dtype=torch.uint8).pin_memory() for _ in range(2)) for L in sd}
            rows = proc.rows_pool(sd, int(n), (bufs, {L: (k.data_ptr(), v.data_ptr()) for L, (k, v) in bufs.items()}),
                                  torch.arange(int(n), dtype=torch.int64))
        job = W.new_job(st, 0, [0, int(n)], rows)
        x = (torch.randn(int(n), int(stream_shape[0]), int(stream_shape[1]), generator=g) * 0.3).to(torch.float16)
        with watch:
            W.run_stage(st, job, lambda i: x, lambda i, out, last: None)
        del rows, job, x
    if st.dev.type == "cuda":
        torch.cuda.synchronize(st.dev)
        torch.cuda.empty_cache()
    dt = _now() - t0
    log(f"{MARK} {proc.role} warm-up {list(rows_list)} rows in {dt:.1f} s")
    # Must be 0 -- such a copy queues behind the block fetches and the block stands until they are through
    log(f"{MARK} {proc.role} H2D copies on the compute stream beside open fetches in the warm-up: {watch.text()}")
    return dt


def main(argv=None) -> int:
    import argparse
    import signal

    ap = argparse.ArgumentParser(prog="formhp_pdv100_proc")
    ap.add_argument("--role", required=True, choices=("s1", "s2"))
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--group", required=True, help="rank 0's FLLIPER_PDV100_GROUP")
    ap.add_argument("--split", type=int, default=31)
    ap.add_argument("--fixed", default="")
    ap.add_argument("--chunk", type=int, default=16384)
    ap.add_argument("--moe-slab", type=int, default=8192)
    ap.add_argument("--mix-rows", type=int, default=0, help="rows a piece of the mixer half (0 = formhp_pdv100_block.MIX_ROWS)")
    ap.add_argument("--plan-rates", default="", help="stage 1: the measured rates of stage 1's and stage 2's card (two JSON files, comma)")
    ap.add_argument("--peer-fixed", default="", help="stage 1: stage 2's fixed blocks (the boot's layout)")
    ap.add_argument("--max-ctx", type=int, default=1 << 20)
    a = ap.parse_args(argv)
    # (pd61): the group's processes take D's switch interval too (FLLIPER_GIL_SWITCH_INTERVAL_MS, the start passes it
    # through env -i) -- set before the boot's threads, named in the log
    from flliper.srt.formhp_gilclock import env_switch_interval

    print(f"{MARK} {a.role} " + env_switch_interval(), flush=True)
    proc = boot(a.ckpt, a.role, a.group, a.split, _ranges(a.fixed), a.chunk, a.moe_slab, log=lambda s: print(s, flush=True),
                mix_rows=a.mix_rows or None, plan_rates=[x for x in a.plan_rates.split(",") if x] or None,
                peer_fixed=_ranges(a.peer_fixed) if a.peer_fixed else None, max_ctx=a.max_ctx)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    if os.environ.get("FLLIPER_PDV100_ATTACH_AHEAD", "1") != "0":
        threading.Thread(target=proc.attach_ahead, args=(stop,), daemon=True, name="pdv100-attach-ahead").start()
    if proc.publish_price():
        print(f"{MARK} {a.role} price published for rank 0's F2 comparison: {os.path.join(a.group, 'p_price.json')}", flush=True)
    n = proc.serve(stop)
    print(f"{MARK} {a.role} stopped after {n} job(s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
