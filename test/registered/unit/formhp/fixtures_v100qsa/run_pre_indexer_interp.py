"""Test helper (v100qsa-1109): run the 1Cat wheel's ``qsa_pre_indexer`` (the real Triton kernel, vendored verbatim next to this file) on CPU tensors
under ``TRITON_INTERPRET=1``. Usage: ``python run_pre_indexer_interp.py <inputs.pt> <outputs.pt>`` -- a SUBPROCESS, so the interpreter switch is
set before triton decorates the kernel and no other test's triton state is touched. Stubs ``vllm.triton_utils`` exactly as the V100 stage's
attnbench_v100.install_stubs does (triton, tl, HAS_TRITON)."""

import importlib.util
import os
import sys
import types

os.environ["TRITON_INTERPRET"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")


def main(inp: str, out: str) -> int:
    import torch
    import triton
    import triton.language as tl

    pkg = types.ModuleType("vllm")
    pkg.__path__ = []
    tu = types.ModuleType("vllm.triton_utils")
    tu.triton, tu.tl, tu.HAS_TRITON = triton, tl, True
    sys.modules["vllm"], sys.modules["vllm.triton_utils"] = pkg, tu
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wheel_qsa_pre_indexer_1cat.py")
    spec = importlib.util.spec_from_file_location("wheel_qsa_pre_indexer_1cat", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    d = torch.load(inp)
    n = int(d["cu"].numel()) - 1
    mod.qsa_pre_indexer(d["q"], d["k"], d["pos"], d["cos_sin"], d["qw"], d["kw"], float(d["eps"]), d["q_out"], d["ks"], d["ks_slot"],
                        d["slot32"].view(n, 1), d["cu"], d["pos"], d["ik"], d["ck_end"], d["k_work"].view(-1, 2),
                        compress_ratio=int(d["ratio"]), mrope_section=None, rope_pos_offset=None)
    torch.save({"q_out": d["q_out"], "ik": d["ik"], "ks": d["ks"]}, out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
