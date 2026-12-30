"""formhp-gdndetect-1028: the GDN fused kernels (FORMHP-GDN-OUT stage B, FORMHP-GDN-IN stage A) recognise the REAL NF module form.

formb169 (1b67d81a2 TP0): ``FORMHP-GDN-OUT self-test FAILED -> gnorm + out_proj (module is not the fusable pair (lane / TP / bias /
norm form))``. Form B builds the GDN layers with tp_size 3 (get_parallel().attn_tp_size; formb169 "kv_heads=2 < tp_size=3") and the uneven
split [all, 0, 0], so rank 0 holds every head: out_proj is RowParallelLinear(input_is_parallel=True, reduce_results=False) and its forward IS
quant_method.apply -- the first detection refused on tp_size != 1. Stage A carried the same tp_size check. The earlier tests used a
synthetic pair with tp_size 1 and never met the real form.

Pinned (CPU; the modules are the real classes built the way ``Qwen3_5GatedDeltaNet`` builds them -- RowParallelLinear /
MergedColumnParallelLinear with tp_size 3, rank 0, the real FormhpDenseFp8LinearMethod through its weight loader and
process_weights_after_loading, the real RMSNormGated; only the lane choice inside ``apply`` is pinned to the W8A16 GEMV, which the card's
autotuner picks and a CPU cannot time): (1) both detections accept the real form; (2) both boot self-tests pass bitwise against the real
modules' own forward; (3) a rank without heads and an all-reducing out_proj are refused with a named reason; (4) qwen3_5 still constructs
out_proj / in_proj_qkvz with the arguments these tests use.
"""

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=200, suite="base-a-test-cpu")

import ast
import os
import re
import subprocess
import sys
import textwrap

_PY = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "python"))

_MK = textwrap.dedent(
    """
    import contextlib, types, torch
    from flliper.srt.layers.linear import RowParallelLinear, MergedColumnParallelLinear, ColumnParallelLinear
    from flliper.srt.layers.quantization.formhp_dense_fp8 import FormhpDenseFp8LinearMethod
    from flliper.srt.layers.quantization import formhp_fp8_gemv as g
    from flliper.srt.layers.attention.fla import layernorm_gated as lg
    from flliper.srt.layers import gdn_out_fused as gof, gdn_in_fused as gif
    DT = torch.bfloat16
    g.SplitKState.ok = True
    lg._use_cpu = False                                   # the Triton 1-pass kernel, as on the card (interpreted)
    lg.calc_rows_per_block = lambda M, dev: 4
    lg.device_context = lambda d: contextlib.nullcontext()
    import flliper.srt.layers.linear as lin
    lin.get_tp_group = lambda: None                       # the symmetric-memory context's group (initialised on the card)
    lin.use_symmetric_memory = lambda *a, **k: contextlib.nullcontext()
    CFG_OUT = (32, 128, 4, 4, 3)                          # formb164's tuned out_proj lane at bm 64
    CFG_IN = (64, 128, 2, 4, 3)
    LANE = {}
    def lane_apply(self, layer, x, bias=None):            # the W8A16 GEMV lane the card's autotuner picks (a CPU cannot time it)
        y = g.formhp_fp8_gemv(x, layer.weight.t(), layer.weight_scale, x.dtype, cfg=LANE[id(layer)], sk=True, max_rows=64, native=False)
        return y if bias is None else y + bias
    FormhpDenseFp8LinearMethod.apply = lane_apply
    class QC:
        def get_quant_method(self, layer, prefix=""):
            return FormhpDenseFp8LinearMethod()
    def fp8_layer(cls, w, cfg, **kw):
        l = cls(quant_config=QC(), prefix="x", params_dtype=DT, **kw)
        if isinstance(l, MergedColumnParallelLinear):
            n0 = 0
            for sid, n in enumerate(l.output_sizes):
                l.weight.weight_loader(l.weight, w[n0:n0 + n], sid); n0 += n
        else:
            l.weight.weight_loader(l.weight, w)
        l.quant_method.process_weights_after_loading(l)
        LANE[id(l)] = cfg
        return l
    TP = 3
    gen = torch.Generator().manual_seed(3)
    # stage B: out_proj = RowParallelLinear(value_dim, hidden, bias=False, input_is_parallel=True, reduce_results=False, tp 3)
    D, HV_LOCAL, HID = 128, 4, 256
    out_proj = fp8_layer(RowParallelLinear, (torch.randn(HID, TP * HV_LOCAL * D, generator=gen) * 0.02).to(DT), CFG_OUT,
                         input_size=TP * HV_LOCAL * D, output_size=HID, bias=False, input_is_parallel=True, reduce_results=False,
                         tp_rank=0, tp_size=TP)
    norm = lg.RMSNorm(D, eps=1e-6, group_size=None, norm_before_gate=True, device="cpu", dtype=DT)
    with torch.no_grad():
        norm.weight.copy_((1.0 + torch.randn(D, generator=gen) * 0.1).to(DT))
    modB = types.SimpleNamespace(out_proj=out_proj, norm=norm, local_num_v_heads=HV_LOCAL, head_v_dim=D)
    # stage A: in_proj_qkvz = MergedColumnParallelLinear(hidden, [key, key, value, value], bias=False, tp 3); in_proj_ba bf16
    HK, DK, HVA, DV = 1, 32, 2, 32
    KD, VD = TP * HK * DK, TP * HVA * DV
    qkvz = fp8_layer(MergedColumnParallelLinear, (torch.randn(2 * KD + 2 * VD, HID, generator=gen) * 0.02).to(DT), CFG_IN,
                     input_size=HID, output_sizes=[KD, KD, VD, VD], bias=False, tp_rank=0, tp_size=TP)
    ba = MergedColumnParallelLinear(input_size=HID, output_sizes=[TP * HVA, TP * HVA], bias=False, quant_config=None, prefix="ba",
                                    params_dtype=DT, tp_rank=0, tp_size=TP)
    wba = (torch.randn(2 * TP * HVA, HID, generator=gen) * 0.05).to(DT)
    ba.weight.weight_loader(ba.weight, wba[: TP * HVA], 0); ba.weight.weight_loader(ba.weight, wba[TP * HVA:], 1)
    modA = types.SimpleNamespace(in_proj_qkvz=qkvz, in_proj_ba=ba, local_num_k_heads=HK, local_num_v_heads=HVA, head_k_dim=DK,
                                 head_v_dim=DV)
    gof.lane_config = lambda method, layer, rows, x: CFG_OUT
    gif._tile = lambda method, layer, rows, x: CFG_IN
    """
)


def _run(code: str):
    env = dict(os.environ, TRITON_INTERPRET="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=_PY)
    p = subprocess.run([sys.executable, "-c", _MK + textwrap.dedent(code)], env=env, capture_output=True, text=True, timeout=1500)
    out = [l for l in p.stdout.splitlines() if l.startswith("RES ")]
    assert out, p.stdout[-2000:] + p.stderr[-3000:]
    return ast.literal_eval(out[0][4:])


def test_detection_accepts_the_real_module_form():
    r = _run("""
        argsB, whyB = gof._module_why(modB)
        argsA, whyA = gif._module_why(modA)
        print("RES", [out_proj.tp_size, argsB is not None, whyB, qkvz.tp_size, argsA is not None, whyA])
    """)
    assert r == [3, True, "", 3, True, ""], r


def test_selftests_pass_within_the_tolerance_against_the_real_modules():
    r = _run("""
        okB, whyB = gof.selftest(modB, rows=(17, 48))
        okA, whyA = gif.selftest(modA, rows=(6, 48))
        print("RES", [okB, whyB, okA, whyA])
    """)
    assert r[0] is True and "within the tolerance" in r[1], r
    assert r[2] is True and "within the tolerance" in r[3], r


def test_refusals_name_their_reason():
    r = _run("""
        out = []
        m = types.SimpleNamespace(**vars(modB)); m.local_num_v_heads = 0
        out.append(gof._module_why(m)[1])
        out_proj.reduce_results = True
        out.append(gof._module_why(modB)[1])
        out_proj.reduce_results = False
        a = types.SimpleNamespace(**vars(modA)); a.local_num_v_heads = 0
        out.append(gif._module_why(a)[1])
        print("RES", out)
    """)
    assert r[0] == "no v heads on this rank", r
    assert r[1].startswith("out_proj all-reduces (tp_size 3"), r
    assert r[2] == "no heads on this rank", r


def test_qwen3_5_builds_the_projections_with_these_arguments():
    src = open(os.path.join(_PY, "flliper", "srt", "models", "qwen3_5.py")).read()
    i = src.index("self.out_proj = RowParallelLinear(")
    block = src[i:src.index(")\n", src.index("tp_units=", i))]
    for arg in ("bias=False", "input_is_parallel=True", "reduce_results=False", "tp_size=self.attn_tp_size"):
        assert arg in block, arg
    j = src.index("def create_qkvz_proj(")
    blk = src[j:src.index("tp_units=", j)]
    assert "MergedColumnParallelLinear(" in blk and "bias=False" in blk and "gather_output" not in blk
    assert re.search(r"output_sizes=\[key_dim, key_dim, value_dim, value_dim\]", blk)
