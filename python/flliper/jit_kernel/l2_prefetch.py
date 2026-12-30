"""desk/formhp-d1overlap-1031 (D1b): JIT wrapper of ``csrc/l2_prefetch.cuh`` -- bulk L2 prefetch of a list of device ranges on the current stream."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from flliper.jit_kernel.utils import cache_once_per_arch, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once_per_arch
def _module() -> Module:
    return load_jit(
        "l2_prefetch",
        cuda_files=["l2_prefetch.cuh"],
        cuda_wrappers=[("prefetch", "l2_prefetch"), ("ahead", "l2_ahead"), ("touch", "l2_touch"), ("wait", "l2_wait")],
    )


def load() -> Module:
    """Compile / load the module (a CUDA device must exist). Call it eagerly, never inside a capture."""
    return _module()


def prefetch(ranges: torch.Tensor, n: int, ctas: int = 8) -> None:
    """Issue the prefetches of ``ranges`` [n_max, 2] int64 (address, bytes; multiples of 16) on the current stream. No output, no sync."""
    _module().prefetch(ranges, int(n), int(ctas))


#: ranges one read-ahead can take (csrc/l2_prefetch.cuh kAheadRanges)
AHEAD_RANGES = 12


def ahead(ranges: torch.Tensor, ctl: torch.Tensor, said: torch.Tensor, put: int = 0, over: int = 0, blocks: int = 16) -> None:
    """qwen-v100-1223: the requests of ``ranges`` (int64 [n, 2] on the HOST: address, bytes) a step at a time on the current stream, until ``ctl[0]`` bytes are asked for or the wait beside it has ended
    for ``ctl[1]`` ns (``put`` / ``over``: the addresses of the exchange's stamps, 0 = no wait). ``said`` += (bytes, 1)."""
    _module().ahead(ranges, ctl, int(put), int(over), said, int(blocks))


def touch(address: int, nbytes: int, out: torch.Tensor, blocks: int) -> None:
    """Read every sector of [address, address + nbytes) once."""
    _module().touch(int(address), int(nbytes), out, int(blocks))


def wait(words: torch.Tensor, ns: int) -> None:
    """A wait of ``ns`` on the current stream as the window's tail has it: ``words`` (int64 [2] on the card) = the card's clock when it began and when it ended."""
    _module().wait(words, int(ns))
