# SPDX-License-Identifier: Apache-2.0
"""formhp-expfmt-1030: one load adapter per checkpoint convention (registration order = detection order)."""

from flliper.srt.expfmt.loaders import modelopt  # noqa: F401
from flliper.srt.expfmt.loaders import compressed_tensors  # noqa: F401
from flliper.srt.expfmt.loaders import gptq  # noqa: F401
from flliper.srt.expfmt.loaders import ct_nvfp4  # noqa: F401 -- formhp-ctnv-1031 (after the others: registration order = detection order)
