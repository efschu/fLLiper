# SPDX-License-Identifier: Apache-2.0
"""formhp-image-phase-1129 (384): the OpenAI images route's two pure halves -- body -> request, answer -> response (no FastAPI here: testable).
Called by ``entrypoints/openai/serving_images.OpenAIServingImages`` (the surface's existing ``/v1/images/generations`` adapter) when no separate
image lane is configured.

Open WebUI sends ``{"model": ..., "prompt": ..., "n": 1, "size": "1024x1024"}`` and reads ``data[i].b64_json`` (or ``url``). This server keeps no
file store: the image travels in the answer."""

from __future__ import annotations

import base64
import time
from typing import Any, Dict, List, Mapping, Sequence, Tuple

from flliper.srt.managers.io_struct import ImageGenReqInput, ImageGenReqOutput

#: the sides an image may have (pixels); the image part computes in multiples of 16
MIN_SIDE, MAX_SIDE, SIDE_STEP = 256, 2048, 16


def _size(raw: Any) -> Tuple[int, int]:
    if raw in (None, "", "auto"):
        return 1024, 1024
    try:
        w, h = (int(x) for x in str(raw).lower().replace(" ", "").split("x"))
    except Exception:  # noqa: BLE001
        raise ValueError(f"size must look like '1024x1024', got {raw!r}") from None
    for v in (w, h):
        if not MIN_SIDE <= v <= MAX_SIDE or v % SIDE_STEP:
            raise ValueError(f"size {w}x{h}: each side must be a multiple of {SIDE_STEP} between {MIN_SIDE} and {MAX_SIDE}")
    return w, h


def request_from_body(body: Any) -> ImageGenReqInput:
    """The scheduler's request of an OpenAI images body. Raises ValueError with the reason (-> HTTP 400)."""
    if not isinstance(body, Mapping):
        raise ValueError("the body must be a JSON object")
    dry = body.get("flliper_dry_run_mib")
    if dry is not None:
        # (386) the dry phase: the card is given and taken back without an image model; the answer carries the times
        if isinstance(dry, bool) or not isinstance(dry, (int, float)) or not 1 <= int(dry) <= 32768:
            raise ValueError(f"flliper_dry_run_mib={dry!r}: MiB between 1 and 32768")
        hold = body.get("flliper_dry_hold_ms", 0)
        if isinstance(hold, bool) or not isinstance(hold, (int, float)) or not 0 <= int(hold) <= 60000:
            raise ValueError(f"flliper_dry_hold_ms={hold!r}: ms between 0 and 60000")
        return ImageGenReqInput(prompt="", dry_run_mib=int(dry), dry_hold_ms=int(hold))
    prompt = body.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    n = body.get("n", 1)
    if n not in (None, 1):
        raise ValueError(f"n={n!r}: this server computes one image per request (send {n} requests)")
    fmt = body.get("response_format") or "b64_json"
    if fmt != "b64_json":
        raise ValueError(f"response_format={fmt!r}: only 'b64_json' (the server keeps no file store for a url)")
    w, h = _size(body.get("size"))
    seed = body.get("seed")
    steps = body.get("num_inference_steps", body.get("steps"))
    neg = body.get("negative_prompt")
    return ImageGenReqInput(prompt=prompt, width=w, height=h, seed=None if seed is None else int(seed),
                            num_inference_steps=None if steps is None else int(steps), negative_prompt=neg if isinstance(neg, str) and neg else None)


#: (401) an edit's reference image: the most bytes of encoded file this server takes (a 2048 x 2048 PNG of this model is ~6.6 MB)
MAX_IMAGE_BYTES = 32 * 1024 * 1024
#: formhp-image-refs-1130 (414): the reference images ONE edit may carry. To the refusal of two images.
#: Since the image part
#: computes in two sections one after the other ((413), cb016d418c) two reference images need 15 124 MiB of the 5090 (measured 30.11.;
#: one: 11 492; both sections at once would be ~21 900). Two are MEASURED; a third is extrapolated by the image part (18 756,
#: reference_calibrated False) -- taken only when the switch says so. The image phase still books the need of the real count before it starts.
MAX_REFS_ENV = "FLLIPER_FORMHP_IMAGE_MAX_REFS"
MAX_REFS_DEFAULT = 2


def max_reference_images() -> int:
    import os

    try:
        return max(1, min(8, int(os.environ.get(MAX_REFS_ENV, "") or MAX_REFS_DEFAULT)))
    except ValueError:
        return MAX_REFS_DEFAULT


def form_images(files: Any) -> List[bytes]:
    """(401) The encoded images of an edit form, in order: the field ``image`` (one file) and ``image[]`` (Open WebUI's name when it sends
    several). ``files`` maps a field to ``(filename, bytes, content type)`` or to a list of such tuples."""
    out: List[bytes] = []
    for key in ("image", "image[]"):
        v = (files or {}).get(key)
        if v is None:
            continue
        for item in (v if isinstance(v, list) else [v]):
            out.append(bytes(item[1]))
    return out


def request_from_form(form: Any, images: Sequence[bytes], *, mask: bool = False) -> ImageGenReqInput:
    """(401) The scheduler's request of an OpenAI ``/v1/images/edits`` form.
    Open WebUI 0.11.4 sends ``model``, ``prompt``, ``response_format=b64_json``, ``n`` and ``size``
    only when set, and the file as ``image`` (several as ``image[]``); it never sends a mask. Without a ``size`` the request carries width =
    height = 0: the output follows the reference image. Raises ValueError with the reason (-> HTTP 400)."""
    if not isinstance(form, Mapping):
        raise ValueError("the form must carry fields")
    prompt = form.get("prompt")
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("prompt must be a non-empty string")
    if mask:
        raise ValueError("mask: this image model takes no mask -- say in the prompt what is to change")
    imgs = [bytes(b) for b in (images or ())]
    if not imgs:
        raise ValueError("image: an image file is required (form field 'image')")
    cap = max_reference_images()
    if len(imgs) > cap:
        raise ValueError(f"{len(imgs)} images: this server takes at most {cap} reference image{'s' if cap != 1 else ''} per request "
                         f"({MAX_REFS_ENV})")
    for i, b in enumerate(imgs):
        which = "image" if len(imgs) == 1 else f"image {i + 1} of {len(imgs)}"
        if not b:
            raise ValueError(f"{which}: the file is empty")
        if len(b) > MAX_IMAGE_BYTES:
            raise ValueError(f"{which}: {len(b)} bytes, at most {MAX_IMAGE_BYTES}")
    n = form.get("n")
    if n not in (None, "", 1, "1"):
        raise ValueError(f"n={n!r}: this server computes one image per request (send {n} requests)")
    fmt = form.get("response_format") or "b64_json"
    if fmt != "b64_json":
        raise ValueError(f"response_format={fmt!r}: only 'b64_json' (the server keeps no file store for a url)")
    raw = form.get("size")
    w, h = (0, 0) if raw in (None, "", "auto") else _size(raw)
    seed = form.get("seed")
    return ImageGenReqInput(prompt=prompt, width=w, height=h, images=imgs, seed=None if seed in (None, "") else int(seed))


def response_of(ret: ImageGenReqOutput) -> Tuple[Dict[str, Any], int]:
    """(JSON body, HTTP status) of the scheduler's answer: 200 with the image, 503 with the reason when the phase was refused."""
    if ret.success and ret.image:
        body: Dict[str, Any] = {"created": int(time.time()), "data": [{"b64_json": base64.b64encode(ret.image).decode("ascii")}]}
        if ret.phase_ms:
            body["flliper"] = {"seconds": ret.seconds, "phase_ms": dict(ret.phase_ms), "format": ret.format}
        return body, 200
    if ret.success and ret.phase_ms is not None:      # (386) a dry phase: no image, the measurements
        return {"created": int(time.time()), "data": [], "flliper": {"dry": True, "phase_ms": dict(ret.phase_ms), "message": ret.message}}, 200
    return {"error": {"message": ret.message or "the image could not be computed", "type": "server_error", "code": "image_phase_refused"}}, 503
