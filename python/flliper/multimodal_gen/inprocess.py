# SPDX-License-Identifier: Apache-2.0
"""Image generation inside the caller's process.

The seam for running the diffusion part in the inference server's own process:
load a model onto one device, compute images, unload and hand every byte back
to the driver. No HTTP server, no scheduler process, no child process.

    model = InProcessImageModel(
        "/path/Qwen-Image-2.1-Turbo",
        device_index=0,
        transformer_weights_path=".../qwen_image_2.1_turbo_int8_convrot.safetensors",
        text_encoder_weights_path=".../qwen3vl_8b_int8_convrot.safetensors",
    )
    model.load()
    result = model.generate("a hedgehog", width=1024, height=1024, seed=1)
    open("out.png", "wb").write(result["image"])
    model.unload()

What it touches in the process, so the caller can decide where to call it:
- ``torch.cuda.set_device(device_index)`` and the environment variables
  LOCAL_RANK / RANK / WORLD_SIZE / MASTER_ADDR / MASTER_PORT for the duration of
  each call; the previous current device and environment are restored after it.
- the diffusion part's global server args (``set_global_server_args``) and its
  own parallel groups (world size 1). With ``distributed=False`` (the default)
  these are stand-ins and ``torch.distributed`` is never touched: no process
  group, no TCP rendezvous, nothing written into ``flliper.srt``'s parallel
  state. ``distributed=True`` takes the regular path, which initializes
  ``torch.distributed`` (world size 1, tcp://127.0.0.1:dist_port) unless the
  process already did.
- one model at a time per process: the diffusion part keeps its server args and
  groups in module globals.
"""

from __future__ import annotations

import gc
import io
import logging
import os
import random
import tempfile
import time
import uuid
from contextlib import contextmanager
from typing import Any

import torch

logger = logging.getLogger(__name__)

_ENV_KEYS = ("LOCAL_RANK", "RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")

# Where the Qwen-Image 2.1 Turbo files live. The start names each of them in the
# environment variable of the same name; only the kernel cache has a default.
#   FLLIPER_IMAGE_MODEL_PATH       diffusers layout: model_index.json, configs, VAE
#   FLLIPER_IMAGE_TRANSFORMER_WEIGHTS   serialized Comfy INT8 DiT file
#   FLLIPER_IMAGE_TEXT_ENCODER_WEIGHTS  serialized Comfy INT8 Qwen3-VL file
#   FLLIPER_IMAGE_TRITON_CACHE_DIR      persistent Triton kernel cache
DEFAULT_PATHS = {
    "FLLIPER_IMAGE_MODEL_PATH": "",
    "FLLIPER_IMAGE_TRANSFORMER_WEIGHTS": "",
    "FLLIPER_IMAGE_TEXT_ENCODER_WEIGHTS": "",
    "FLLIPER_IMAGE_TRITON_CACHE_DIR": "~/.triton-pictures",
}


def configured_path(name: str) -> str:
    """The path for ``name`` (a key of DEFAULT_PATHS): environment, else default."""
    path = os.environ.get(name) or DEFAULT_PATHS[name]
    if not path:
        raise ValueError(
            f"{name} is not set: pictures need the files of Qwen-Image 2.1 Turbo "
            "(docs/basic_usage/qwen3_8_flash_next.md, PICTURES_DIR)"
        )
    return os.path.expanduser(path)


def _release_module_storage(root: torch.nn.Module) -> None:
    """Empty every parameter, buffer and tensor attribute below ``root``.

    Dropping the references is not enough to return the memory: stages, caches
    and closures of the pipeline keep modules alive after the pipeline object is
    gone (measured 2026-11-30: 15.9 GiB still allocated after such an unload).
    Emptying the storage frees the device memory whoever still holds the module."""
    for module in root.modules():
        for name, parameter in list(module._parameters.items()):
            if parameter is not None:
                parameter.data = torch.empty(0, dtype=parameter.dtype)
        for name in list(module._buffers):
            module._buffers[name] = None
        for name, value in list(vars(module).items()):
            if name in ("_parameters", "_buffers", "_modules"):
                continue
            if torch.is_tensor(value):
                setattr(module, name, None)
            elif isinstance(value, (list, tuple)) and any(
                torch.is_tensor(item) for item in value
            ):
                setattr(module, name, type(value)())
            elif isinstance(value, dict) and any(
                torch.is_tensor(item) for item in value.values()
            ):
                value.clear()


class InsufficientDeviceMemory(RuntimeError):
    """load() refused: the device has less free memory than the model needs."""


# Working memory above the weights while one image is computed, in MiB.
# Measured in process on an RTX 5090 on 2026-11-30 (torch.compile off, tiled VAE
# decode, torch 2.11.0): max_memory_allocated minus the loaded weights was
# 463 MiB at 1024x1024 and 1660 MiB at 2048x2048 (the denoiser sets the peak;
# the tile size did not change it). Linear in megapixels between those points,
# with a margin on top.
_WORK_BASE_MIB = 463.0
_WORK_PER_EXTRA_MEGAPIXEL_MIB = (1660.0 - 463.0) / 3.0
_WORK_MARGIN_MIB = 200.0
_WORK_CALIBRATED = True
# Loading reads each checkpoint tensor onto the device and fills its parameter
# from it, releasing the source right after. Measured 2026-11-30: the
# torch peak while loading equals the loaded weights (15902 MiB), no transient.
_LOAD_TRANSIENT_MIB = 100.0
_LOAD_CALIBRATED = True
# What the DRIVER shows above the weights, without the CUDA context: the
# allocator holds blocks beyond what torch reports as allocated. Same run
# (context 507 MiB): 17399 while loading, 17883 at 1024x1024, 19869 at
# 2048x2048, against 15888 MiB of weights.
_DRIVER_LOAD_OVER_WEIGHTS_MIB = 17399.0 - 507.0 - 15888.0
_DRIVER_RUN_BASE_OVER_WEIGHTS_MIB = 17883.0 - 507.0 - 15888.0
_DRIVER_RUN_PER_EXTRA_MEGAPIXEL_MIB = (19869.0 - 17883.0) / 3.0
# The first image a process computes needs a little more than the later ones
# (kernels are loaded, libraries come into the process). Measured 2026-11-30: in
# the measuring process no extra at all (first text-to-image 17819 MiB against
# 17827-17883 warm, first edit 20047 against 20047); in the text server's process
# about 180 MiB above the warm need at the first image of a boot (boot Z1E36).
# 300 covers that with reserve.
_DRIVER_FIRST_RUN_EXTRA_MIB = 300.0
_FIRST_RUN_CALIBRATED = True
# Editing: one reference image, measured in process on 2026-11-30 (RTX
# 5090, reference 1024x1024): torch peak 18531 MiB against 16364 for
# text-to-image at 1024x1024, driver peak 20047 against 17883 -- about 2165 MiB
# more, and nearly the same for a 768x768 output (driver 19765): the reference
# is brought to about one megapixel whatever the output size. More than one
# reference has not been measured.
_WORK_PER_REFERENCE_MIB = 18531.0 - 16364.0
_DRIVER_RUN_PER_REFERENCE_MIB = 20047.0 - 17883.0
_REFERENCE_CALIBRATED_UP_TO = 1

# Sections, each alone on the device. Measured 2026-11-30 (RTX 5090,
# torch peak / driver peak, the driver's 507 MiB of CUDA context taken off):
#   encoder (weights 8968 by file, 8984-8995 in torch): load driver 9210;
#     run without a reference 9019 / 9226, one reference 9456 / 9706,
#     two references 9894 / 10290
#   denoiser (weights 7565 by file, 7575 in torch): load driver 8566-10160 (the
#     load transient varies between loads; the largest is booked);
#     run 1024x1024 without a reference 7993 / at most 10160, one reference
#     10194 / 11292, two references 12698 / 14924; 2048x2048 without 9197 / 10824
# A second reference costs more than the first (the sequence grows), so the
# denoiser's need is a table over the number of references, not a slope.
_ENCODE_WORK_BASE_MIB = 35.0
_ENCODE_WORK_PER_REFERENCE_MIB = 450.0
_ENCODE_DRIVER_LOAD_OVER_WEIGHTS_MIB = 9210.0 - 8968.0
_ENCODE_DRIVER_RUN_BASE_OVER_WEIGHTS_MIB = 9226.0 - 8968.0
_ENCODE_DRIVER_RUN_PER_REFERENCE_MIB = (10290.0 - 9226.0) / 2
_DENOISE_WORK_BY_REFERENCES_MIB = (7993.0 - 7575.0, 10194.0 - 7575.0, 12698.0 - 7575.0)
_DENOISE_WORK_PER_EXTRA_MEGAPIXEL_MIB = (9197.0 - 7993.0) / 3
_DENOISE_DRIVER_LOAD_OVER_WEIGHTS_MIB = 10160.0 - 7565.0
_DENOISE_DRIVER_RUN_BY_REFERENCES_MIB = (
    10160.0 - 7565.0,
    11292.0 - 7565.0,
    14924.0 - 7565.0,
)
_DENOISE_DRIVER_RUN_PER_EXTRA_MEGAPIXEL_MIB = (10824.0 - 10160.0) / 3
_SECTION_REFERENCES_CALIBRATED_UP_TO = 2
_SECTIONS_CALIBRATED = True


def _by_references(table: tuple[float, ...], references: int) -> float:
    """``table[references]``; beyond the table every further reference costs
    what the last measured one did."""
    if references < len(table):
        return table[references]
    return table[-1] + (table[-1] - table[-2]) * (references - len(table) + 1)


def _split_default() -> bool:
    """Text encoder and denoiser one after the other: on unless
    FLLIPER_IMAGE_SPLIT says 0 / false / no / off."""
    value = str(os.environ.get("FLLIPER_IMAGE_SPLIT", "1") or "1").strip().lower()
    return value not in ("0", "false", "no", "off")
# Stays in the process after unload() until it exits (context excluded):
# driver 891 MiB against a 507 MiB context.
DRIVER_RESIDUE_AFTER_UNLOAD_MIB = 891.0 - 507.0


def _fingerprint(value) -> str:
    """Shape, mean, spread and largest magnitude of a tensor (or of the first
    tensor of a list): enough to see where two runs of one request part."""
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    if not torch.is_tensor(value):
        return "-" if value is None else str(value)[:40]
    data = value.detach().float()
    if data.numel() == 0:
        return f"{tuple(value.shape)} empty"
    return (
        f"{tuple(value.shape)} {str(value.dtype).replace('torch.', '')}"
        f" m={data.mean().item():+.4f} s={data.std().item():.4f}"
        f" max={data.abs().max().item():.3f}"
    )


def _stage_facts(batch) -> str:
    extra = getattr(batch, "extra", None) or {}
    positive = extra.get("qwen21_positive") or {}
    layouts = positive.get("layouts") or [{}]
    layout = layouts[0] if isinstance(layouts[0], dict) else {}
    images = layout.get("image_indices")
    timesteps = getattr(batch, "timesteps", None)
    facts = [
        f"size={getattr(batch, 'width', None)}x{getattr(batch, 'height', None)}",
        f"steps={getattr(batch, 'num_inference_steps', None)}",
        f"guidance={getattr(batch, 'guidance_scale', None)}",
        f"true_cfg={getattr(batch, 'true_cfg_scale', None)}",
        f"cfg={getattr(batch, 'do_classifier_free_guidance', None)}",
        f"seeds={getattr(batch, 'seeds', None)}",
        f"mu={extra.get('qwen21_mu')}",
        f"embeds=[{_fingerprint(getattr(batch, 'prompt_embeds', None))}]",
        f"prefix_len={layout.get('encoder_seq_len')}",
        f"image_tokens={None if images is None else int(images.numel())}",
        f"condition=[{_fingerprint(positive.get('condition_latents'))}]",
        f"latents=[{_fingerprint(getattr(batch, 'latents', None))}]",
        "timesteps="
        + (
            "-"
            if not torch.is_tensor(timesteps)
            else str([round(float(t), 1) for t in timesteps.flatten().tolist()[:12]])
        ),
    ]
    return " ".join(facts)


def _moved(value, device):
    """``value`` with every tensor in it (dicts, lists, tuples) on ``device``."""
    if torch.is_tensor(value):
        return value.detach().to(device)
    if isinstance(value, dict):
        return {key: _moved(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_moved(item, device) for item in value)
    if isinstance(value, list):
        return [_moved(item, device) for item in value]
    return value


# Entries of the request's ``extra`` that the encoding stage fills with tensors
# (the transfer code of the disaggregation layer carries only JSON-safe extras).
_PACKAGE_EXTRA = ("qwen21_positive", "qwen21_negative")


def pack_package(package: dict[str, Any]) -> bytes:
    """An encoder package as bytes, to carry it to another process or card."""
    stream = io.BytesIO()
    torch.save(package, stream)
    return stream.getvalue()


def unpack_package(data: bytes) -> dict[str, Any]:
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def _install_stage_trace(pipeline, lines: list[str]) -> None:
    """One line of facts after every pipeline stage, collected per request
    (``generate`` logs them and returns them as ``trace``). A failure to read a
    fact never disturbs the request."""

    def wrap(stage):
        inner, name = stage.forward, type(stage).__name__

        def forward(batch, *args, **kwargs):
            result = inner(batch, *args, **kwargs)
            try:
                lines.append(f"{name}: {_stage_facts(result if result is not None else batch)}")
            except Exception as error:  # noqa: BLE001
                lines.append(f"{name}: trace failed ({type(error).__name__}: {error})")
            return result

        stage.forward = forward

    for stage in pipeline.stages:
        wrap(stage)


class InProcessImageModel:
    def __init__(
        self,
        model_path: str,
        *,
        device_index: int = 0,
        transformer_weights_path: str | None = None,
        text_encoder_weights_path: str | None = None,
        distributed: bool = False,
        dist_port: int = 29790,
        output_dir: str | None = None,
        role: str = "monolithic",
        split: bool | None = None,
        encoder_device_index: int | None = None,
        **server_args_overrides: Any,
    ) -> None:
        if role not in ("monolithic", "encoder", "denoiser"):
            raise ValueError(f"role must be monolithic, encoder or denoiser: {role!r}")
        self.role = role
        # monolithic only: text encoder and denoiser one after the other on the
        # device instead of both resident (see INPROCESS.md, "Sections")
        self.split = role == "monolithic" and (
            _split_default() if split is None else bool(split)
        )
        self.encoder_device_index = int(
            device_index if encoder_device_index is None else encoder_device_index
        )
        self._parts: dict[str, "InProcessImageModel"] = {}
        self._part_kwargs = dict(
            transformer_weights_path=transformer_weights_path,
            text_encoder_weights_path=text_encoder_weights_path,
            distributed=distributed,
            dist_port=dist_port,
            output_dir=output_dir,
            **server_args_overrides,
        )
        self._trace: list[str] = []
        self.model_path = model_path
        self.device_index = int(device_index)
        self.distributed = bool(distributed)
        self.dist_port = int(dist_port)
        self.output_dir = output_dir
        self._server_args_kwargs: dict[str, Any] = {
            "model_path": model_path,
            # everything resident on the card; nothing parked in host RAM
            "performance_mode": "speed",
            "pin_cpu_memory": False,
            # no synthetic request at load; the caller decides when to compute
            "warmup_mode": "off",
        }
        if transformer_weights_path is not None:
            self._server_args_kwargs["transformer_weights_path"] = (
                transformer_weights_path
            )
        if text_encoder_weights_path is not None:
            self._server_args_kwargs["text_encoder_weights_path"] = (
                text_encoder_weights_path
            )
        if role != "monolithic":
            self._server_args_kwargs["disagg_role"] = role
        self._server_args_kwargs.update(server_args_overrides)
        self.server_args = None
        self._worker = None

    def _part(self, role: str) -> "InProcessImageModel":
        """The encoder or denoiser section of a split model (built on first use)."""
        if role not in self._parts:
            self._parts[role] = InProcessImageModel(
                self.model_path,
                device_index=(
                    self.encoder_device_index if role == "encoder" else self.device_index
                ),
                role=role,
                **self._part_kwargs,
            )
        return self._parts[role]

    @classmethod
    def from_env(cls, *, device_index: int = 0, **kwargs: Any) -> "InProcessImageModel":
        """The model at the configured paths (see DEFAULT_PATHS). Also points
        TRITON_CACHE_DIR at the persistent kernel cache unless it is already set:
        without one, the first request after every process start recompiles the
        kernels (12.9 s instead of 4.1 s, measured 2026-11-30)."""
        os.environ.setdefault(
            "TRITON_CACHE_DIR", configured_path("FLLIPER_IMAGE_TRITON_CACHE_DIR")
        )
        return cls(
            configured_path("FLLIPER_IMAGE_MODEL_PATH"),
            device_index=device_index,
            transformer_weights_path=configured_path(
                "FLLIPER_IMAGE_TRANSFORMER_WEIGHTS"
            ),
            text_encoder_weights_path=configured_path(
                "FLLIPER_IMAGE_TEXT_ENCODER_WEIGHTS"
            ),
            **kwargs,
        )

    # -- process state ------------------------------------------------------

    @contextmanager
    def _on_device(self):
        saved_env = {key: os.environ.get(key) for key in _ENV_KEYS}
        previous_device = (
            torch.cuda.current_device() if torch.cuda.is_available() else None
        )
        os.environ.update(
            LOCAL_RANK=str(self.device_index),
            RANK="0",
            WORLD_SIZE="1",
            MASTER_ADDR="localhost",
            MASTER_PORT=str(self.dist_port),
        )
        if previous_device is not None:
            torch.cuda.set_device(self.device_index)
        try:
            yield
        finally:
            if previous_device is not None:
                torch.cuda.set_device(previous_device)
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def memory(self) -> dict[str, float]:
        """MiB as torch sees them and as the driver sees the device."""
        if not torch.cuda.is_available():
            return {}
        free, total = torch.cuda.mem_get_info(self.device_index)
        mib = 1024 * 1024
        return {
            "allocated_mib": torch.cuda.memory_allocated(self.device_index) / mib,
            "reserved_mib": torch.cuda.memory_reserved(self.device_index) / mib,
            "peak_allocated_mib": torch.cuda.max_memory_allocated(self.device_index)
            / mib,
            "driver_used_mib": (total - free) / mib,
            "driver_free_mib": free / mib,
        }

    @property
    def loaded(self) -> bool:
        return self._worker is not None or any(
            part.loaded for part in self._parts.values()
        )

    @staticmethod
    def output_size(images: list[bytes]) -> tuple[int, int]:
        """Width and height an edit produces when the request names no size: the
        last reference image brought to about one megapixel, sides multiples of
        32 (the rule the pipeline applies). Reads the image header only."""
        import io

        from PIL import Image

        from flliper.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.qwen_image21 import (
            reference_size,
        )

        if not images:
            return 1024, 1024
        with Image.open(io.BytesIO(images[-1])) as image:
            return reference_size(image.width, image.height)

    def weights_mib(self) -> float:
        """Bytes the model's weights occupy on the device, read from the file
        headers (nothing is loaded): the tensors the loaders actually read."""
        from flliper.multimodal_gen.runtime.loader.direct_safetensors import (
            read_safetensors_header,
        )

        def total(path: str, skip) -> int:
            table, _ = read_safetensors_header(path)
            return sum(
                meta["data_offsets"][1] - meta["data_offsets"][0]
                for name, meta in table.items()
                if not skip(name)
            )

        def directory(component: str) -> int:
            folder = os.path.join(self.model_path, component)
            return sum(
                total(os.path.join(folder, name), lambda _n: False)
                for name in sorted(os.listdir(folder))
                if name.endswith(".safetensors")
            )

        kwargs = self._server_args_kwargs
        # every section keeps the VAE (encoding references, decoding the result)
        size = directory("vae")
        dit = kwargs.get("transformer_weights_path")
        if self.role != "encoder":
            size += (
                total(
                    dit,
                    lambda n: n.endswith((".comfy_quant", ".comfy_attention.config")),
                )
                if dit
                else directory("transformer")
            )
        encoder = kwargs.get("text_encoder_weights_path")
        if self.role != "denoiser":
            size += (
                total(
                    encoder,
                    lambda n: n.endswith(".comfy_quant") or n.startswith("lm_head."),
                )
                if encoder
                else directory("text_encoder")
            )
        return size / (1024 * 1024)

    def need_mib(
        self, width: int = 1024, height: int = 1024, reference_images: int = 0
    ) -> dict[str, Any]:
        """Device memory needed to load and compute one ``width`` x ``height``
        image, without loading anything. ``weights_mib`` is exact (file headers);
        ``work_mib`` comes from the device measurement named at ``_WORK_BASE_MIB``
        and covers computing, not the CUDA context (about 500 MiB on its own).
        ``load_peak_mib`` / ``run_peak_mib`` are torch-allocated peaks, the
        ``driver_*`` entries what the driver shows for the same moments."""
        if self.split:
            # one after the other on the device: the larger section decides
            parts = {
                role: self._part(role).need_mib(width, height, reference_images)
                for role in ("encoder", "denoiser")
            }
            merged: dict[str, Any] = {}
            for key, value in parts["denoiser"].items():
                other = parts["encoder"][key]
                if isinstance(value, bool):
                    merged[key] = value and other
                else:
                    merged[key] = max(value, other)
            merged["split"] = True
            merged["sections"] = parts
            return merged
        weights = self.weights_mib()
        references = max(0, int(reference_images))
        megapixels = width * height / (1024 * 1024)
        extra_megapixels = max(0.0, megapixels - 1)
        calibrated_references = _REFERENCE_CALIBRATED_UP_TO
        if self.role == "encoder":
            work = _ENCODE_WORK_BASE_MIB + _ENCODE_WORK_PER_REFERENCE_MIB * references
            driver_load = _ENCODE_DRIVER_LOAD_OVER_WEIGHTS_MIB
            driver_run = (
                _ENCODE_DRIVER_RUN_BASE_OVER_WEIGHTS_MIB
                + _ENCODE_DRIVER_RUN_PER_REFERENCE_MIB * references
            )
            calibrated_references = _SECTION_REFERENCES_CALIBRATED_UP_TO
        elif self.role == "denoiser":
            work = (
                _by_references(_DENOISE_WORK_BY_REFERENCES_MIB, references)
                + _DENOISE_WORK_PER_EXTRA_MEGAPIXEL_MIB * extra_megapixels
            )
            driver_load = _DENOISE_DRIVER_LOAD_OVER_WEIGHTS_MIB
            driver_run = (
                _by_references(_DENOISE_DRIVER_RUN_BY_REFERENCES_MIB, references)
                + _DENOISE_DRIVER_RUN_PER_EXTRA_MEGAPIXEL_MIB * extra_megapixels
            )
            calibrated_references = _SECTION_REFERENCES_CALIBRATED_UP_TO
        else:
            work = (
                _WORK_BASE_MIB
                + _WORK_PER_EXTRA_MEGAPIXEL_MIB * extra_megapixels
                + _WORK_PER_REFERENCE_MIB * references
            )
            driver_load = _DRIVER_LOAD_OVER_WEIGHTS_MIB
            driver_run = (
                _DRIVER_RUN_BASE_OVER_WEIGHTS_MIB
                + _DRIVER_RUN_PER_EXTRA_MEGAPIXEL_MIB * extra_megapixels
                + _DRIVER_RUN_PER_REFERENCE_MIB * references
            )
        work += _WORK_MARGIN_MIB
        load_peak = weights + _LOAD_TRANSIENT_MIB
        run_peak = weights + work
        return {
            "weights_mib": round(weights),
            "work_mib": round(work),
            # torch-allocated peaks; the caller books the larger one
            "load_peak_mib": round(load_peak),
            "run_peak_mib": round(run_peak),
            "total_mib": round(max(load_peak, run_peak)),
            # the driver's view (allocator reserve included, CUDA context excluded);
            # a memory distributor that counts against the driver books these
            "driver_load_peak_mib": round(weights + driver_load),
            "driver_run_peak_mib": round(weights + driver_run + _WORK_MARGIN_MIB),
            "split": False,
            "role": self.role,
            # True: the section's figures were measured with the section alone
            "section_calibrated": self.role == "monolithic" or _SECTIONS_CALIBRATED,
            # extra need of the first image a process computes, above
            # driver_run_peak_mib; later images do not need it
            "driver_first_run_extra_mib": round(_DRIVER_FIRST_RUN_EXTRA_MIB),
            "driver_residue_after_unload_mib": round(DRIVER_RESIDUE_AFTER_UNLOAD_MIB),
            "work_calibrated": _WORK_CALIBRATED,
            "load_calibrated": _LOAD_CALIBRATED,
            "first_run_calibrated": _FIRST_RUN_CALIBRATED,
            # True up to the number of reference images that has been measured
            "reference_calibrated": references <= calibrated_references,
        }

    # -- load / generate / unload -------------------------------------------

    def load(
        self,
        *,
        budget_mib: float | None = None,
        width: int = 1024,
        height: int = 1024,
        reference_images: int = 0,
    ) -> dict[str, Any]:
        """Load onto the device. Refuses instead of loading (and touches nothing)
        when ``need_mib(width, height)`` exceeds ``budget_mib`` -- the amount the
        caller has freed and booked -- or the free memory the driver reports."""
        if self.loaded:
            raise RuntimeError("model is already loaded")
        if self.split:
            # the first section a request needs; generate() brings the other
            return self._part("encoder").load(
                budget_mib=budget_mib,
                width=width,
                height=height,
                reference_images=reference_images,
            )
        need = self.need_mib(width, height, reference_images)
        # budget and free memory are driver figures, so compare the driver's view
        required = max(need["driver_load_peak_mib"], need["driver_run_peak_mib"])
        if budget_mib is not None and required > budget_mib:
            raise InsufficientDeviceMemory(
                f"need {required} MiB on the driver for {width}x{height} "
                f"(weights {need['weights_mib']}, load peak "
                f"{need['driver_load_peak_mib']}, run peak "
                f"{need['driver_run_peak_mib']}), budget is {budget_mib:.0f} MiB"
            )
        if torch.cuda.is_available():
            free_mib = torch.cuda.mem_get_info(self.device_index)[0] / (1024 * 1024)
            if required > free_mib:
                raise InsufficientDeviceMemory(
                    f"need {required} MiB on the driver for {width}x{height}, it "
                    f"reports {free_mib:.0f} MiB free on cuda:{self.device_index}"
                )
        from flliper.multimodal_gen.runtime.distributed import (
            get_cfg_group,
            get_sp_group,
            get_tp_group,
            maybe_init_distributed_environment_and_model_parallel,
        )
        from flliper.multimodal_gen.runtime.managers.gpu_worker import (
            GPUWorker,
            RealtimeSessionCache,
        )
        from flliper.multimodal_gen.runtime.pipelines_core import build_pipeline
        from flliper.multimodal_gen.runtime.server_args import server_args as _sa

        started = time.monotonic()
        with self._on_device():
            self.server_args = _sa.ServerArgs.from_kwargs(**self._server_args_kwargs)
            _sa.set_global_server_args(self.server_args)
            if self.distributed:
                maybe_init_distributed_environment_and_model_parallel(
                    tp_size=1,
                    sp_size=1,
                    distributed_init_method=f"tcp://127.0.0.1:{self.dist_port}",
                )
            else:
                from flliper.multimodal_gen.runtime.distributed.single_process import (
                    install_single_process_groups,
                )

                install_single_process_groups(
                    torch.device(f"cuda:{self.device_index}")
                    if torch.cuda.is_available()
                    else torch.device("cpu"),
                    local_rank=self.device_index,
                )
            pipeline = build_pipeline(self.server_args)
            # GPUWorker owns request execution and output saving. Its constructor
            # also renames the process and builds the pipeline itself, so the
            # instance is assembled here instead of constructed.
            worker = GPUWorker.__new__(GPUWorker)
            worker.local_rank = self.device_index
            worker.rank = 0
            worker.master_port = self.dist_port
            worker.server_args = self.server_args
            worker.pipeline = pipeline
            worker.sp_group = get_sp_group()
            worker.sp_cpu_group = worker.sp_group.cpu_group
            worker.tp_group = get_tp_group()
            worker.tp_cpu_group = worker.tp_group.cpu_group
            worker.cfg_group = get_cfg_group()
            worker.cfg_cpu_group = worker.cfg_group.cpu_group
            worker._realtime_sessions = RealtimeSessionCache(max_sessions=1)
            worker.memory_occupation = None
            self._trace = []
            _install_stage_trace(pipeline, self._trace)
            self._worker = worker
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return {"seconds": time.monotonic() - started, "need": need, **self.memory()}

    def _sampling_request(
        self,
        directory: str,
        prompt: str,
        images: list[bytes] | None,
        width: int | None,
        height: int | None,
        seed: int,
        num_inference_steps: int | None,
        negative_prompt: str | None,
        output_format: str | None,
    ):
        """One request of the pipeline, its reference images written below
        ``directory``. -> (request, extension, number of reference images)"""
        from flliper.multimodal_gen.runtime.entrypoints.openai.image_api import (
            _resolve_image_output_format,
            choose_output_image_ext,
        )
        from flliper.multimodal_gen.runtime.entrypoints.openai.utils import (
            build_sampling_params,
        )
        from flliper.multimodal_gen.runtime.entrypoints.utils import prepare_request

        ext = choose_output_image_ext(
            _resolve_image_output_format(output_format, self.server_args), None
        )
        request_id = uuid.uuid4().hex
        image_paths = []
        for index, data in enumerate(images or []):
            if not isinstance(data, (bytes, bytearray)) or not data:
                raise ValueError(f"images[{index}] must be non-empty bytes")
            path = os.path.join(directory, f"{request_id}_ref{index}.img")
            with open(path, "wb") as stream:
                stream.write(data)
            image_paths.append(path)
        if not image_paths:
            # text-to-image keeps its square default
            width = 1024 if width is None else width
            height = 1024 if height is None else height
        sampling = build_sampling_params(
            request_id,
            prompt=prompt,
            # None leaves the size to the pipeline (it follows the reference)
            width=width,
            height=height,
            image_path=image_paths or None,
            num_outputs_per_prompt=1,
            output_file_name=f"{request_id}.{ext}",
            output_path=directory,
            num_frames=1,
            seed=seed,
            num_inference_steps=num_inference_steps,
            negative_prompt=negative_prompt,
        )
        return prepare_request(self.server_args, sampling), ext, len(image_paths)

    def _computed_image(self, request, ext: str, started: float, **facts: Any):
        """Run ``request`` to its image file and return the result of generate."""
        output = self._worker.execute_forward([request])
        error = getattr(output, "error", None)
        if error:
            raise RuntimeError(f"image generation failed: {error}")
        paths = getattr(output, "output_file_paths", None) or []
        if not paths:
            raise RuntimeError("image generation returned no output file")
        with open(paths[0], "rb") as stream:
            image = stream.read()
        trace = list(self._trace)
        logger.info("IMAGE-TRACE %s | %s", facts, " | ".join(trace))
        return {
            "image": image,
            "format": ext,
            "seconds": time.monotonic() - started,
            "trace": trace,
            **facts,
            **self.memory(),
        }

    def generate(
        self,
        prompt: str,
        *,
        images: list[bytes] | None = None,
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        negative_prompt: str | None = None,
        output_format: str | None = None,
    ) -> dict[str, Any]:
        """Compute one image. Returns its encoded bytes, format, seconds and the
        peak of torch-allocated memory during this call.

        ``images``: encoded reference images (PNG, JPEG, WebP bytes) for editing;
        the prompt says what to change. Without ``width`` / ``height`` the output
        is 1024x1024 for text-to-image and follows the last reference image for an
        edit. Masks are not an input of this model. Without a ``seed`` one is
        drawn per request (the sampling default is one fixed seed)."""
        if self.role != "monolithic":
            raise RuntimeError(f"a {self.role} section has no generate(); see encode / denoise")
        if not self.loaded:
            raise RuntimeError("model is not loaded")
        if self.split:
            return self._generate_split(
                prompt,
                images=images,
                width=width,
                height=height,
                seed=seed,
                num_inference_steps=num_inference_steps,
                negative_prompt=negative_prompt,
                output_format=output_format,
            )
        if seed is None:
            seed = random.SystemRandom().randrange(2**31)
        started = time.monotonic()
        with self._on_device(), tempfile.TemporaryDirectory(
            dir=self.output_dir
        ) as directory:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device_index)
            self._trace.clear()
            request, ext, references = self._sampling_request(
                directory,
                prompt,
                images,
                width,
                height,
                seed,
                num_inference_steps,
                negative_prompt,
                output_format,
            )
            return self._computed_image(
                request, ext, started, seed=seed, reference_images=references
            )

    def _generate_split(self, prompt: str, *, output_format, **arguments: Any):
        """Encoder section, then denoiser section: the text encoder has left the
        device before the denoiser comes up."""
        started = time.monotonic()
        encoder, denoiser = self._part("encoder"), self._part("denoiser")
        references = len(arguments.get("images") or [])
        times: dict[str, float] = {}
        mark = time.monotonic()
        if denoiser.loaded:
            denoiser.unload()
        if not encoder.loaded:
            encoder.load(reference_images=references)
        times["encoder_load_s"] = time.monotonic() - mark
        mark = time.monotonic()
        package = encoder.encode(prompt, **arguments)
        times["encode_s"] = time.monotonic() - mark
        encoder_peak = encoder.memory().get("peak_allocated_mib")
        mark = time.monotonic()
        encoder.unload()
        request = package["request"]
        denoiser.load(
            width=request["width"],
            height=request["height"],
            reference_images=request["reference_images"],
        )
        times["denoiser_load_s"] = time.monotonic() - mark
        mark = time.monotonic()
        result = denoiser.denoise(package, output_format=output_format)
        times["denoise_s"] = time.monotonic() - mark
        result["seconds"] = time.monotonic() - started
        result["sections"] = {
            **{key: round(value, 2) for key, value in times.items()},
            "encoder_peak_allocated_mib": encoder_peak,
        }
        result["trace"] = list(package.get("trace", [])) + result["trace"]
        return result

    def encode(
        self,
        prompt: str,
        *,
        images: list[bytes] | None = None,
        width: int | None = None,
        height: int | None = None,
        seed: int | None = None,
        num_inference_steps: int | None = None,
        negative_prompt: str | None = None,
    ) -> dict[str, Any]:
        """Encoder section: prompt and reference images to the package the
        denoiser section needs -- the request's facts and CPU tensors (text
        embedding, layout, reference latents; a few MiB). ``pack_package`` makes
        bytes of it for another process or card."""
        if self.role != "encoder":
            raise RuntimeError("encode() belongs to the encoder section (role='encoder')")
        if self._worker is None:
            raise RuntimeError("encoder section is not loaded")
        if seed is None:
            seed = random.SystemRandom().randrange(2**31)
        started = time.monotonic()
        with self._on_device(), tempfile.TemporaryDirectory(
            dir=self.output_dir
        ) as directory:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device_index)
            self._trace.clear()
            request, _, references = self._sampling_request(
                directory,
                prompt,
                images,
                width,
                height,
                seed,
                num_inference_steps,
                negative_prompt,
                None,
            )
            from flliper.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
                extract_transfer_fields,
            )

            encoded = self._worker.execute_forward([request], return_req=True)
            error = getattr(encoded, "error", None)
            if error:
                raise RuntimeError(f"image encoding failed: {error}")
            # the disaggregation layer's own split of a request into tensors and
            # JSON-safe scalars: text embedding, noise latents, timesteps, ...
            tensors, scalars = extract_transfer_fields(encoded)
            extra = {
                name: _moved(encoded.extra[name], "cpu")
                for name in _PACKAGE_EXTRA
                if encoded.extra.get(name) is not None
            }
            if "qwen21_positive" not in extra or "prompt_embeds" not in tensors:
                raise RuntimeError("the encoding stage left no conditioning")
            package = {
                "version": 1,
                "request": {
                    "width": int(encoded.width),
                    "height": int(encoded.height),
                    "seed": int(seed),
                    "reference_images": references,
                },
                "tensors": _moved(tensors, "cpu"),
                # plain containers, as after the JSON hop of the transfer layer
                "scalars": _moved(scalars, "cpu"),
                "extra": extra,
                "trace": list(self._trace),
                "seconds": time.monotonic() - started,
            }
            del encoded
        return package

    def denoise(
        self, package: dict[str, Any], *, output_format: str | None = None
    ) -> dict[str, Any]:
        """Denoiser section: a package of ``encode`` to the image (denoising and
        VAE decode). Returns what ``generate`` returns."""
        if self.role != "denoiser":
            raise RuntimeError("denoise() belongs to the denoiser section (role='denoiser')")
        if self._worker is None:
            raise RuntimeError("denoiser section is not loaded")
        if package.get("version") != 1:
            raise ValueError(f"unknown package version {package.get('version')!r}")
        from flliper.multimodal_gen.runtime.disaggregation.scheduler_mixin import (
            SchedulerDisaggMixin,
            _init_request_scheduler_from_template,
        )
        from flliper.multimodal_gen.runtime.entrypoints.openai.image_api import (
            _resolve_image_output_format,
            choose_output_image_ext,
        )

        facts = package["request"]
        started = time.monotonic()
        ext = choose_output_image_ext(
            _resolve_image_output_format(output_format, self.server_args), None
        )
        device = (
            torch.device(f"cuda:{self.device_index}")
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        with self._on_device(), tempfile.TemporaryDirectory(
            dir=self.output_dir
        ) as directory:
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(self.device_index)
            self._trace.clear()
            # the disaggregation layer's own rebuild of a request on the receiver
            request = SchedulerDisaggMixin._build_disagg_req(
                None, dict(package["scalars"]), _moved(package["tensors"], device)
            )
            for name, value in package["extra"].items():
                request.extra[name] = _moved(value, device)
            # the transfer layer leaves the data type to the receiver: without it
            # the result would be written as a video
            request.sampling_params.data_type = (
                self.server_args.pipeline_config.task_type.data_type()
            )
            # the result is written here, not where the encoder section ran
            request.output_path = directory
            request.output_file_name = f"{uuid.uuid4().hex}.{ext}"
            _init_request_scheduler_from_template(
                self._worker.pipeline.get_module("scheduler"), request, device
            )
            return self._computed_image(
                request,
                ext,
                started,
                seed=facts["seed"],
                reference_images=facts["reference_images"],
            )

    def release_cache(self) -> dict[str, float]:
        """Hand the allocator's unused blocks back to the driver (weights stay)."""
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self.memory()

    def unload(self) -> dict[str, float]:
        """Drop the model and return everything to the driver."""
        for part in self._parts.values():
            if part.loaded:
                part.unload()
        worker, self._worker = self._worker, None
        if worker is not None:
            pipeline, worker.pipeline = worker.pipeline, None
            if pipeline is not None:
                modules = getattr(pipeline, "modules", None)
                if isinstance(modules, dict):
                    for module in modules.values():
                        if isinstance(module, torch.nn.Module):
                            _release_module_storage(module)
                    modules.clear()
                for stage in list(getattr(pipeline, "stages", None) or []):
                    stage.__dict__.clear()
            del pipeline, worker
        try:
            from flliper.multimodal_gen.runtime.cache import conditioning

            # every live conditioning cache holds encoder outputs on the device
            for cache in list(getattr(conditioning, "_live_caches", ())):
                cache.clear()
        except Exception:  # the cache is an optimization, never a reason to fail
            pass
        if not self.distributed:
            from flliper.multimodal_gen.runtime.distributed.single_process import (
                remove_single_process_groups,
            )

            remove_single_process_groups()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return self.memory()
