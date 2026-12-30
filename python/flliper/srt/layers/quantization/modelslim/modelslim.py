"""ModelSlim checkpoints need the Ascend kernels, which are not part of this repository.

Only the class is left, because models still ask ``isinstance(quant_config, ModelSlimConfig)``. No configuration ever is one:
``modelslim`` is not among the quantization methods any more.
"""

from flliper.srt.layers.quantization.base_config import QuantizationConfig


class ModelSlimConfig(QuantizationConfig):
    pass
