# SPDX-License-Identifier: Apache-2.0
"""topk_flashinfer.radix_need against flashinfer's own launch, for every width a prefill step can have.

The arithmetic is copied from flashinfer 0.7.0. Here the header of the INSTALLED flashinfer is compiled as it is, its launch (RadixTopKRaggedTransformMultiCTA) runs for every width up to the context length, and the four
calls it makes to the CUDA runtime are answered by the program: a card of 170 SMs that allows so many bytes a block, and a launch that writes down what it is asked for. The bytes the kernel has of its own are read out of
the kernels the compiler has built. Another flashinfer that computes its blocks another way, or has other words in them, is red here; on the card the boot's check says the same.

flashinfer takes these bytes off the limit from 0.7.3 on (its pull request 6311): with such a version radix_need and the way around it can go."""
import os
import re
import shutil
import subprocess
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

import numpy as np
import pytest

from flliper.kernels.ops.elementwise import topk_flashinfer as F
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="stage-a-test-cpu")

WIDTHS = 1 << 20
ROOMS = (101376, 232448)                                     # an RTX 5090 or 3080, a data centre card of the same time
KERNEL = "RadixTopKKernel_Unified"

CARD = r"""
#include <cuda_runtime_api.h>
#include <cstdio>
#include <cstdlib>

int g_room, g_set, g_launched, g_threads;
extern "C" cudaError_t CUDARTAPI cudaGetDevice(int* d) { *d = 0; return cudaSuccess; }
extern "C" cudaError_t CUDARTAPI cudaDeviceGetAttribute(int* v, cudaDeviceAttr a, int) {
  if (a == cudaDevAttrMultiProcessorCount) *v = 170;
  else if (a == cudaDevAttrMaxSharedMemoryPerBlockOptin) *v = g_room;
  else { std::fprintf(stderr, "another question to the card: %d\n", int(a)); std::exit(3); }
  return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaFuncSetAttribute(const void*, cudaFuncAttribute, int value) { g_set = value; return cudaSuccess; }
extern "C" cudaError_t CUDARTAPI cudaLaunchKernel(const void*, dim3, dim3 threads, void**, size_t smem, cudaStream_t) {
  g_launched = int(smem); g_threads = int(threads.x); return cudaSuccess;
}
"""

PROGRAM = r"""
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <vector>
#include "flashinfer/math.cuh"
#include "flashinfer/topk.cuh"

extern int g_room, g_set, g_launched, g_threads;

int main(int argc, char** argv) {
  using namespace flashinfer::sampling;
  g_room = std::atoi(argv[1]);
  const uint32_t most = std::atoi(argv[2]);
  std::vector<int> need(most + 1, -1);
  for (uint32_t n = 1; n <= most; ++n) {
    g_set = g_launched = -1;
    if (RadixTopKRaggedTransformMultiCTA<float, int32_t>(nullptr, nullptr, nullptr, nullptr, nullptr, 96, 2048, n, nullptr, false, 0) != cudaSuccess || g_set != g_launched || g_threads != 1024) {
      std::fprintf(stderr, "the launch over %u keys went another way\n", n);
      return 2;
    }
    need[n] = g_launched;
  }
  std::fwrite(need.data(), sizeof(int), need.size(), stdout);
  return 0;
}
"""


@pytest.fixture(scope="module")
def program(tmp_path_factory):
    """-> (the program, the bytes a block of one / of several has of its own, by the compiler)."""
    nvcc = os.environ.get("NVCC") or shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    data = os.environ.get("FLLIPER_TEST_FLASHINFER_DATA")
    if data is None:
        flashinfer = pytest.importorskip("flashinfer")
        data = Path(flashinfer.__file__).parent / "data"
    data, out = Path(data), tmp_path_factory.mktemp("launch")
    if not Path(nvcc).exists():
        pytest.skip("no nvcc here: the boot's check on the card is what is left")
    (out / "card.cpp").write_text(CARD)
    (out / "launch.cu").write_text(PROGRAM)
    inc = [data / "include", *(data / "cccl" / d for d in ("cub", "libcudacxx/include", "thrust")), data / "spdlog" / "include"]
    r = subprocess.run([nvcc, "-O1", "-std=c++17", "-w", "-cudart=shared", "-gencode=arch=compute_120,code=sm_120", "-DNDEBUG", *(f"-I{p}" for p in inc), "-Xlinker", "-rpath", "-Xlinker", str(Path(nvcc).resolve().parents[1] / "lib64"), str(out / "launch.cu"), str(out / "card.cpp"), "-o", str(out / "launch")],
                       capture_output=True, text=True, env=dict(os.environ, TMPDIR=str(out)))
    assert r.returncode == 0, "flashinfer's launch has another form: compare it with topk_flashinfer.radix_need\n" + (r.stdout + r.stderr)[-3000:]
    elf = subprocess.run([str(Path(nvcc).parent / "cuobjdump"), "-elf", str(out / "launch")], capture_output=True, text=True, check=True).stdout
    own = {}
    for size, name in re.findall(r"^\s*[0-9a-f]+\s+[0-9a-f]+\s+([0-9a-f]+)\s+\S+\s+\S+\s+NOBITS.*?\.nv\.shared\.(\S+)", elf, re.M):
        m = re.search(KERNEL + r"ILj1024ELj\d+ELb([01])ELb0ELNS0_13RadixTopKModeE2Ef", name)                   # (.. one block a row?, not deterministic, ragged, float)
        if m:
            own.setdefault(m.group(1) == "1", set()).add(int(size, 16))
    return out / "launch", own


def _asked(program, room):
    r = subprocess.run([str(program), str(room), str(WIDTHS)], capture_output=True)
    assert r.returncode == 0, r.stderr.decode()[-500:] + "flashinfer's launch computes another way than in 0.7.0: compare it with topk_flashinfer.radix_need (from 0.7.3 on nobody needs that)"
    return np.frombuffer(r.stdout, np.int32)


def test_the_kernels_own_bytes(program):
    """The same in every kernel of a kind; what a row of several blocks has more than one of a single block is what the launch does not count."""
    one, several = (program[1].get(k, set()) for k in (True, False))
    assert len(one) == len(several) == 1 and several.pop() - one.pop() == F.RADIX_OWN_BYTES, f"flashinfer's kernel has other words of its own: {program[1]}"


@pytest.mark.parametrize("room", ROOMS)
def test_every_width(program, room):
    asked = _asked(program[0], room)
    ours = np.array([0, *(F.radix_need(n, room) for n in range(1, WIDTHS + 1))])
    blocks = ours[1:] - asked[1:]
    assert set(blocks.tolist()) == {0, F.RADIX_OWN_BYTES}, f"another arithmetic, first at {int(np.nonzero(~np.isin(blocks, (0, F.RADIX_OWN_BYTES)))[0][0]) + 1} keys a row"
    full = (room - F.RADIX_FIXED_BYTES) // 4
    assert not blocks[: full // 4 * 4].any() and (blocks[full:] == F.RADIX_OWN_BYTES).all()                      # one block up to there, several behind it
    assert (asked[1:] <= room).all()                                                                            # .. so flashinfer sees nothing wrong with any of them


def test_the_width_that_ended_a_server(program):
    asked = _asked(program[0], ROOMS[0])
    assert asked[595698] == 101368 and asked[595698] + F.RADIX_OWN_BYTES > ROOMS[0] and F.radix_need(595698, ROOMS[0]) == 101384
