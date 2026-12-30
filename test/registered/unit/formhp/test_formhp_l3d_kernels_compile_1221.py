# SPDX-License-Identifier: Apache-2.0
"""line l3 (a duty since the 7a-1 crash: the interpreter tests were green, on the card the kernel did not compile):
the one-launch index copy formhp_l3d_kernels.l3d_idx_rows compiled for the REAL target without a card -- triton.compile with
GPUTarget('cuda', 120, 32) (the 5090: the disk tier runs on rank 0) and 86 (the 3080s), with the operation's dtypes: the readers' staging
uint8, the pointer table int64, the row ids int64 (int32 compiles too), the fp8 index pool's 132-byte rows (the bf16 pool's 256); plain
and with the 16-byte alignment the runtime specialises the pointers on. Mutant: a wrong dtype (the table or the ids as fp32) must fail.
CPU only (ptxas, no device)."""
import pytest

from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

triton = pytest.importorskip("triton")


def _jit():
    """A COMPILING JITFunction of the kernel's source and decoration: the CPU test sessions decorate under TRITON_INTERPRET=1
    (formhp/conftest.py), so the module's own object is an InterpretedFunction here."""
    from triton.runtime.jit import JITFunction

    from flliper.srt import formhp_l3d_kernels as K

    return JITFunction(K.l3d_idx_rows.fn, **K.JIT_KW), K


def _compile(cc, sig=None, row=132, aligned=False):
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    jf, K = _jit()
    block = 1
    while block < row:
        block *= 2
    attrs = {(i,): [["tt.divisibility", 16]] for i in (0, 1, 2)} if aligned else None
    src = ASTSource(fn=jf, signature=dict(sig or K.SIGNATURE), constexprs={"ROW": row, "BLOCK": block}, attrs=attrs)
    return triton.compile(src, target=GPUTarget("cuda", cc, 32))


@pytest.mark.parametrize("aligned", [False, True])
@pytest.mark.parametrize("row", [132, 256])
@pytest.mark.parametrize("cc", [120, 86])
def test_the_one_launch_index_copy_compiles_for_the_card(cc, row, aligned):
    k = _compile(cc, row=row, aligned=aligned)
    assert k.asm.get("cubin"), sorted(k.asm)
    targets = [ln for ln in k.asm["ptx"].splitlines() if ln.startswith(".target")]
    assert targets and targets[0].startswith(".target sm_%d" % cc), targets


def test_int32_row_ids_compile_too():
    _jf, K = _jit()
    assert _compile(120, sig=dict(K.SIGNATURE, ids="*i32")).asm.get("cubin")


@pytest.mark.parametrize("bad", [{"tab": "*fp32"}, {"ids": "*fp32"}])
def test_mutant_a_wrong_dtype_does_not_compile(bad):
    """The probe is not blind: the table read as fp32 cannot become a pointer, fp32 row ids cannot offset one -- Triton refuses both
    at compile time (its CompilationError names the kernel's line)."""
    from triton.compiler.errors import CompilationError

    _jf, K = _jit()
    with pytest.raises(CompilationError) as ei:
        _compile(120, sig=dict(K.SIGNATURE, **bad))
    assert "l3d_idx_rows" in str(ei.value) or "formhp_l3d_kernels" in str(ei.value), str(ei.value)[:400]
