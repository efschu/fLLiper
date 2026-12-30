"""The Marlin repack during loading.

It is the ROOT of fnFL2w53 AND w54. Both died with
`Fatal Python error: Segmentation fault`, the stack showed
`gptq_marlin_repack.py:37 <- gptq_kernels.py:81`, and in w53 it
additionally hit a side thread -- which first steered the diagnosis toward an
instrument. One cause, two victims: `initialize_dummy_weights`
also fills `*_g_idx_sort_indices` with randomness, and the repack uses them
as INDICES.
"""
import pathlib

# The source texts are READ, not imported: `gptq_kernels` directly to
# importing triggers a pre-existing circular import (it is otherwise only
# reached via the quantization registry). A test that treats the module as
# the first to touch it checked the cycle instead of the fix.
_ROOT = pathlib.Path(__file__).resolve().parents[2] / "python" / "flliper"


def _source(rel: str) -> str:
    return (_ROOT / rel).read_text()


_KERNELS = _source("srt/hardware_backend/gpu/quantization/gptq_kernels.py")
_SCHEME = _source(
    "srt/layers/quantization/compressed_tensors/schemes/"
    "compressed_tensors_wNa16_moe.py"
)


def test_112_repack_skips_placeholders():
    src = _SCHEME
    i_gate = src.index("weights_are_placeholder")
    i_repack = src.index("gptq_marlin_moe_repack(")
    assert i_gate < i_repack, (
        "the repack comes before its guard -- then it indexes again with "
        "random values and takes the CUDA context along"
    )


def test_112_structure_is_still_built():
    # The presplit and the pool geometry depend on the marlin-shaped
    # buffers. If nothing at all is set under adoption, an OTHER one is created
    # geometry than via the disk path -- and the store no longer fits.
    src = _SCHEME
    branch = src[src.index("weights_are_placeholder"):src.index("else:", src.index("weights_are_placeholder"))]
    assert 'replace_tensor("w13_weight_packed"' in branch
    assert 'replace_tensor("w2_weight_packed"' in branch


def test_111_no_staging_buffer_no_per_expert_lookup():
    src = _KERNELS[_KERNELS.index("def gptq_marlin_moe_repack"):_KERNELS.index("class GPTQLinearKernel")]
    # WITHOUT COMMENT LINES. The first version of this test found the
    # Module lookup in the EXPLANATION TEXT above the loop and stayed green,
    # while the mutant put it back INTO the loop.
    code = "\n".join(z for z in src.split("\n") if not z.lstrip().startswith("#"))
    # The module is fetched ONCE, before the loop.
    i_mod = code.index("_jit_gptq_marlin_repack_module()")
    # BOOT TIME 3 (29.09.): the loop runs over `rows` or all
    # Experts (FLLIPER_MOE_REPACK_SKIP_VETOED) -- same loop.
    i_loop = code.index("for e in (range(num_experts) if rows is None else rows)")
    assert i_mod < i_loop, "the module lookup is still in the loop"
    assert code.count("_jit_gptq_marlin_repack_module()") == 1
    # The kernel writes DIRECTLY into output[e] -- no assignment from a
    # Return value, so no allocation and no copy per expert.
    assert "output[e] = gptq_marlin_repack(" not in code
    assert "output[e], size_k, size_n, num_bits" in code


def test_111_wrapper_stays_for_other_callers():
    # A second caller repacks a SINGLE tensor -- the wrapper
    # must not disappear, just because the MoE loop no longer calls it.
    assert "x.data = gptq_marlin_repack(" in _KERNELS


def test_111_module_getter_has_same_fallback():
    # Otherwise a failed import is a NameError IN the loop
    # instead of the platform message (error in the error path, #99).
    assert "_jit_gptq_marlin_repack_module = _unsupported_kernel" in _KERNELS


def test_112_empty_buffers_live_on_the_card():
    """fnFL2w57: below `dummy` lies w13_weight_packed on CPU, and the
    empty buffers inherited that -- `marlin_make_workspace` then got
    `Expected a cuda device, but got: cpu`."""
    branch = _SCHEME[_SCHEME.index("weights_are_placeholder"):_SCHEME.index("else:", _SCHEME.index("weights_are_placeholder"))]
    code = "\n".join(z for z in branch.split("\n") if not z.lstrip().startswith("#"))
    assert "device=_dev" in code
    assert 'torch.device("cuda"' in code
    assert "device=layer.w13_weight_packed.device" not in code


def test_112_3_scales_also_go_to_the_card():
    """create_weights builds EVERY expert-major tensor on the host when the
    residency fraction < 1.0 -- scales and zero-points just as much as the
    packed weights. The adoption branch runs past the loader's
    device_loading_context, so they must get across here themselves."""
    code = "\n".join(z for z in _SCHEME.split("\n") if not z.lstrip().startswith("#"))
    i_scales = code.index("marlin_w13_scales = marlin_moe_permute_scales")
    before_text = code[max(0, i_scales - 900):i_scales]
    assert "w13_weight_scale" in before_text and "_dev2" in before_text
    assert "w13_weight_zero_point" in before_text, "die Zero-Points fehlen"
    # and ONLY among placeholders -- otherwise an extra copy over 48 layers
    assert "if _placeholder:" in before_text
