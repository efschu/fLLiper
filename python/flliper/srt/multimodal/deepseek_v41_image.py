# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1: a picture as its image encoder gets it (``models/deepseek_v41_vision``), and how many tokens it takes in a prompt.

A picture keeps its proportions. One of fewer than ``min_pixels`` (544 x 544) is enlarged to so many; its sides then go up to whole patches of 14 pixels, and if that would take more than ``max_image_tokens`` tokens, down to
the largest size that takes no more. What the rounding leaves of the canvas is grey (127). Transparency is dropped as PIL's own conversion to RGB does it, and a camera's note on how the picture is to be turned is not
followed: the reference does neither.

Fremdprojekte: the arithmetic is deepseek-ai/DeepSeek-V4.1-Flash-1214 ``inference/image_processor.py`` (MIT), in the form SGLang gives it (``multimodal/deepseek_v41_image_processing.py``, Apache-2.0: the canvas laid out
here instead of by ``ImageOps.pad``, so that a picture a thousand times as long as it is wide has at least one row of pixels, and the patches as bytes)."""

from __future__ import annotations

import math
from typing import Any, NamedTuple, Tuple

import numpy as np
import torch
from PIL import Image


class Plan(NamedTuple):
    """The canvas in pixels, the picture's size on it, where it stands, and the image's rows and columns of tokens."""

    height: int
    width: int
    picture_h: int
    picture_w: int
    top: int
    left: int
    rows: int
    columns: int


def _tokens(height: int, width: int, patch: int, ratio: int) -> Tuple[int, int]:
    return math.ceil((height // patch) / ratio), math.ceil((width // patch) / ratio)


def _largest(height: int, width: int, patch: int, ratio: int, most: int) -> Tuple[int, int]:
    """The largest canvas of these proportions that takes at most ``most`` tokens."""
    r, cell = height / width, patch * ratio
    w = math.sqrt((most - 2) / r + 0.25) - 0.5
    h = w * r
    if w < 1.0:                                              # (very tall: one column)
        return (most - 2) // 2 * cell, cell
    if h < 1.0:                                              # (very wide: one row)
        return cell, (most - 3) * cell
    scale = min(math.floor(w) * cell / width, math.floor(h) * cell / height)
    return math.floor(height * scale / patch) * patch, math.floor(width * scale / patch) * patch


def plan(width: int, height: int, vc: Any) -> Plan:
    """Where a picture of ``width`` x ``height`` pixels goes; ``vc`` = the checkpoint's ``vision_config``."""
    if width < 1 or height < 1:
        raise ValueError(f"a picture of {width} x {height} pixels")
    p, ratio, most, w, h = int(vc.patch_size), int(vc.downsample_ratio), int(vc.max_image_tokens), width, height
    squeezed = vc.max_wh_ratio is not None and width >= height * vc.max_wh_ratio
    if vc.max_wh_ratio is not None and w > h * vc.max_wh_ratio:
        w = h * vc.max_wh_ratio
    if 0 < w * h < vc.min_pixels:
        up = (vc.min_pixels / (w * h)) ** 0.5
        w, h = int(w * up), int(h * up)
    canvas_w, canvas_h = math.ceil(w / p) * p, math.ceil(h / p) * p
    rows, columns = _tokens(canvas_h, canvas_w, p, ratio)
    if rows * (columns + 1) + 2 > most:
        canvas_h, canvas_w = _largest(h, w, p, ratio, most)
        rows, columns = _tokens(canvas_h, canvas_w, p, ratio)
    if rows < 1 or columns < 1 or rows * (columns + 1) + 2 > most:
        raise ValueError(f"a picture of {width} x {height} pixels has no size of at most {most} tokens")
    picture_h, picture_w = canvas_h, canvas_w
    if not squeezed:
        if width / height > canvas_w / canvas_h:
            picture_h = max(1, round(height / width * canvas_w))
        elif width / height < canvas_w / canvas_h:
            picture_w = max(1, round(width / height * canvas_h))
    return Plan(canvas_h, canvas_w, picture_h, picture_w, round((canvas_h - picture_h) / 2), round((canvas_w - picture_w) / 2), rows, columns)


def patches(image: Image.Image, vc: Any) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
    """(uint8 [patches, 3 x 14 x 14] in reading order, (1, rows, columns) of patches)."""
    image = image.convert("RGB")
    at, p = plan(image.width, image.height, vc), int(vc.patch_size)
    picture = image.resize((at.picture_w, at.picture_h), resample=Image.Resampling.BICUBIC)
    if picture.size != (at.width, at.height):
        canvas = Image.new("RGB", (at.width, at.height), (127, 127, 127))
        canvas.paste(picture, (at.left, at.top))
        picture = canvas
    n_h, n_w = at.height // p, at.width // p
    x = torch.from_numpy(np.array(picture, dtype=np.uint8)).permute(2, 0, 1)
    return x.reshape(3, n_h, p, n_w, p).permute(1, 3, 0, 2, 4).reshape(n_h * n_w, 3 * p * p).contiguous(), (1, n_h, n_w)
