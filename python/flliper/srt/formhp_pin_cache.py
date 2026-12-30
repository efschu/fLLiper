"""formhp-absturz-1027 FORMHP-PINCACHE: torch's pinned-host cache on the Form B host stays bounded.

formb66 (boot_..._1121607d80_1026_213135.D.log): the host rank's ``pin_torch_held_mib`` (torch's CachingHostAllocator,
``allocated_bytes.current`` = blocks in use + cached free blocks) grew 584 MiB -> 67519 MiB in 14 minutes, while the planned
pinned posts stayed 4329 MiB. Its RssShmem rose by exactly the same steps (21:34 +17.7 GB, 21:35 +19.7 GB, 21:39 +3.8 GB),
so these pages are host RAM the plan never booked. Together with the CPU tier and the L2 arenas the host went into swap: the
rank's RSS fell 97 GB -> 3 GB, 173567 major faults in 74 s, a 64-token prefill round took 14 s (py_layer_ms 72.6 against
~2.5), and the 3080s' 10 s arrival deadline fired (FormhpPeerDeadline). The same growth (16 -> 33 GB in two
minutes) preceded both container OOM kills (memcg 104 GiB, no swap).

The caching allocator rounds every block to a power of two and never returns a cached block; a prefill whose chunk sizes vary
fills one bucket after the other. Here: every ``every_s`` the scheduler tick reads the held bytes; above ``max_bytes`` the
cached (unused) blocks go back (``torch._C._host_emptyCache`` -- blocks in use are untouched) and the line names before /
after. What stays after a release is IN USE: a later line names that as a working set or a leak, never as cache.
"""

import logging
import time
from typing import Callable, Optional

logger = logging.getLogger(__name__)

MARK = "FORMHP-PINCACHE"
MIB = 1 << 20
GIB = 1 << 30


def held_bytes() -> int:
    """Bytes torch's pinned-host allocator owns (in use + cached); -1 when unknown."""
    try:
        import torch

        if not torch.cuda.is_available():
            return -1
        st = torch.cuda.memory.host_memory_stats()
        return int(st.get("allocated_bytes.current", -1))
    except Exception:  # noqa: BLE001 -- no stats: nothing is decided
        return -1


def release() -> None:
    import torch

    fn = getattr(torch._C, "_host_emptyCache", None)
    if fn is not None:
        fn()


def _env_float(name: str, default: float) -> float:
    try:
        from flliper.srt.environ import envs

        return float(getattr(envs, name).get())
    except Exception:  # noqa: BLE001 -- env layer not up: the default
        return default


class PinCache:
    def __init__(self, *, max_bytes: Optional[int] = None, every_s: Optional[float] = None,
                 held: Callable[[], int] = held_bytes, free: Callable[[], None] = release,
                 clock: Callable[[], float] = time.monotonic):
        self.max_bytes = int(_env_float("FLLIPER_FORMHP_PIN_CACHE_MAX_GIB", 6.0) * GIB) if max_bytes is None else int(max_bytes)
        self.every_s = _env_float("FLLIPER_FORMHP_PIN_CACHE_EVERY_S", 5.0) if every_s is None else float(every_s)
        self.held, self.free, self.clock = held, free, clock
        self._next = 0.0
        self.releases = 0
        self.released_bytes = 0
        self._warned_at = 0  # the in-use level last named (named again only when it doubled)

    def tick(self) -> Optional[int]:
        """-> bytes released this tick (None when nothing was checked or nothing was over the bound)."""
        if self.max_bytes <= 0:
            return None
        now = float(self.clock())
        if now < self._next:
            return None
        self._next = now + self.every_s
        before = self.held()
        if before < 0 or before <= self.max_bytes:
            return None
        self.free()
        after = self.held()
        if after < 0:
            after = before
        got = max(0, before - after)
        self.releases += 1
        self.released_bytes += got
        logger.info("%s released %d MiB of torch's pinned-host cache (held %d -> %d MiB, bound %d MiB; n=%d, total %d MiB) "
                    "-- cached blocks no one used, host RAM the plan never booked", MARK, got // MIB, before // MIB,
                    after // MIB, self.max_bytes // MIB, self.releases, self.released_bytes // MIB)
        if after > self.max_bytes and after >= 2 * max(self._warned_at, 1):
            self._warned_at = after
            logger.warning("%s %d MiB of pinned host memory stay IN USE after the release (bound %d MiB): a working set or a "
                           "leak, not cache -- name its owner before raising the bound", MARK, after // MIB,
                           self.max_bytes // MIB)
        return got


_INST: Optional[PinCache] = None


def scheduler_tick() -> Optional[int]:
    """The Form B host's scheduler loop (every iteration; the check itself runs every ``every_s``)."""
    global _INST
    try:
        if _INST is None:
            _INST = PinCache()
        return _INST.tick()
    except Exception as exc:  # noqa: BLE001 -- a bound never breaks the loop; named once per kind
        logger.warning("%s tick failed: %s: %s", MARK, type(exc).__name__, exc)
        return None
