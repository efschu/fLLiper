"""A long piece of a prompt comes to what the answer's rounds come to: both take the sum of an IQ1_S row's codes."""
import pytest

pytest.importorskip("gguf")
from flliper.jit_kernel import gguf_llama_mmq as gl


def test_the_two_are_let_pass_each_other():
    """What the module's check against the older kernels allows: they take the values' sum for IQ1_S, it the codes'."""
    assert gl.VERIFY_REL_BY_TYPE[19] == 2e-2 and gl.VERIFY_REL_BY_TYPE.get(16, gl.VERIFY_REL) == 2e-3
