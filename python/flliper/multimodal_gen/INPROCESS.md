# Image generation inside the server process

`flliper.multimodal_gen.inprocess.InProcessImageModel` loads Qwen-Image 2.1
Turbo onto one device, computes images and unloads again, inside the calling
process: no HTTP server, no scheduler process, no child process.

```python
from flliper.multimodal_gen.inprocess import InProcessImageModel, InsufficientDeviceMemory

model = InProcessImageModel.from_env(device_index=0)      # paths: see "Files"
need = model.need_mib(1024, 1024)                          # nothing is loaded
model.load(budget_mib=..., width=1024, height=1024)        # refuses instead of loading
result = model.generate("a hedgehog", width=1024, height=1024, seed=1)
png = result["image"]                                      # encoded bytes
model.unload()                                             # memory back to the driver
```

## Constructor

`InProcessImageModel(model_path, *, device_index=0, transformer_weights_path=None,
text_encoder_weights_path=None, distributed=False, dist_port=29790,
output_dir=None, **server_args_overrides)`

- `device_index`: CUDA index inside the process (after `CUDA_VISIBLE_DEVICES`),
  not the NVML number.
- `transformer_weights_path`, `text_encoder_weights_path`: serialized Comfy INT8
  files; read directly, file to card, nothing is quantized at load time.
- `distributed=False` (default): world-size-1 stand-in groups; `torch.distributed`
  is never touched.
- `output_dir`: where the temporary image file is written before its bytes are
  returned (default: the system temp directory).
- `server_args_overrides`: further diffusion server args. Defaults set here:
  `performance_mode="speed"` (everything resident on the card),
  `pin_cpu_memory=False`, `warmup_mode="off"`.

`InProcessImageModel.from_env(device_index=0, **kwargs)` takes the paths from the
environment (see "Files") and sets `TRITON_CACHE_DIR` if it is unset.

## Calls

| call | returns |
|---|---|
| `need_mib(width, height)` | dict, see below; reads file headers only |
| `load(budget_mib=None, width=1024, height=1024)` | `{seconds, need, allocated_mib, reserved_mib, peak_allocated_mib, driver_used_mib, driver_free_mib}` |
| `generate(prompt, width=1024, height=1024, seed=None, num_inference_steps=None, negative_prompt=None, output_format=None)` | `{image: bytes, format, seconds, ...memory fields}`; `output_format=None` gives PNG (the model's RGBA output) |
| `output_size(images)` (static) | `(width, height)` an edit produces when no size is given; reads the image header only |
| `release_cache()` | memory fields; returns the allocator's unused blocks, the weights stay |
| `unload()` | memory fields; empties all weights and returns the memory |
| `memory()` | memory fields, any time |
| `loaded` | bool |

`need_mib` fields (MiB, CUDA context excluded):

| field | meaning | 1024x1024 | 2048x2048 |
|---|---|---|---|
| `weights_mib` | weights on the device, exact from the file headers | 15888 | 15888 |
| `work_mib` | working memory while computing, measured + 200 margin | 663 | 1860 |
| `load_peak_mib` | torch-allocated peak while loading | 15988 | 15988 |
| `run_peak_mib` | torch-allocated peak while computing | 16551 | 17748 |
| `total_mib` | larger of the two torch peaks | 16551 | 17748 |
| `driver_load_peak_mib` | what the driver shows while loading | 16892 | 16892 |
| `driver_run_peak_mib` | what the driver shows while computing, + 200 margin | 17576 | 19562 |
| `driver_first_run_extra_mib` | extra need of the first image a process computes, above `driver_run_peak_mib` | 300 | 300 |
| `driver_residue_after_unload_mib` | stays in the process after `unload()` | 384 | 384 |
| `work_calibrated`, `load_calibrated` | True: the figure is a device measurement | True | True |
| `first_run_calibrated` | True: measured, none in the measuring process and about 180 MiB in the text server's process | True | True |

The driver figures are larger than the torch figures because the allocator
holds blocks beyond what torch reports as allocated. A memory distributor that
counts against the driver books `max(driver_load_peak_mib, driver_run_peak_mib)`;
`load(budget_mib=...)` compares exactly that against the budget and against the
free memory `torch.cuda.mem_get_info` reports.

## Exceptions

- `InsufficientDeviceMemory` (a `RuntimeError`) from `load()`: the need exceeds
  the budget or the device's free memory. Nothing was loaded or changed.
- `RuntimeError` from `load()` when a model is already loaded, from `generate()`
  when none is, or when the pipeline reports an error.

## What a call touches in the process

- For the duration of each `load()` / `generate()` call: `torch.cuda.set_device(device_index)`
  and the environment variables `LOCAL_RANK`, `RANK`, `WORLD_SIZE`, `MASTER_ADDR`,
  `MASTER_PORT`. Both are restored when the call returns.
- Module globals of the diffusion part: its server args and its parallel groups
  (stand-ins of world size 1, removed again by `unload()`). One model per
  process at a time.
- Not thread-safe: run the calls on the thread that owns the device; no other
  thread may rely on `torch.cuda.current_device()` while a call is running.
- The process is not renamed and no signal handlers are installed.

## Rules for the scheduler process

- Never pass `distributed=True` and never construct `GPUWorker` there. That path
  initializes `torch.distributed` over TCP and writes the diffusion part's world
  group into `flliper.srt.distributed.parallel_state._WORLD` when that is unset.
- After the first `load()` about 384 MiB stay on the device for the life of the
  process (CUDA kernels, a small allocator reserve); `unload()` does not return
  them. Book them as a standing item, not as part of the loan.
- `release_cache()` between requests returns almost nothing (2 MiB measured);
  only `unload()` gives the card back.

## Measured (RTX 5090, torch 2.11.0, 2026-11-30)

load 10.4 s (8.6 s on a second load in the same process); first image after a
process start 4.1 s with a Triton cache, 12.9 s without; 1024x1024 2.0-2.2 s;
2048x2048 12.2 s; unload 0.4 s; process RSS about 2.9 GiB; the INT8 files are
read without entering the page cache.

## Files

| environment variable | default |
|---|---|
| `FLLIPER_IMAGE_MODEL_PATH` | `/models/Qwen-Image-2.1-Turbo` (model_index.json, configs, VAE) |
| `FLLIPER_IMAGE_TRANSFORMER_WEIGHTS` | `/models/Comfy-Qwen-Image-2.1/diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors` |
| `FLLIPER_IMAGE_TEXT_ENCODER_WEIGHTS` | `/models/Comfy-Qwen-Image-2.1/text_encoders/qwen3vl_8b_int8_convrot.safetensors` |
| `FLLIPER_IMAGE_TRITON_CACHE_DIR` | `/srv/flliper/bild-dienst/cachefork/triton` |

Python packages beyond the server image: `requirements-bild.txt` in this
directory, to be installed with `--no-deps`.

## Editing

`generate(prompt, images=[bytes])` edits: the prompt says what to change. One
reference image for now (more than one needs a hash kernel the fork does not
carry); masks are not an input of this model. `need_mib(width, height,
reference_images=1)` and `load(..., reference_images=1)` add the measured need of
one reference image: about 2165 MiB, nearly independent of the output size
(`driver_run_peak_mib` 19740 at 1024x1024 including the 200 MiB margin; text-to-image
17576). Measured: an edit takes 3.0-3.6 s warm at 1024x1024. For a request without a size: `w, h = InProcessImageModel.output_size(images)`.

## Not covered

LoRA, more than one device, more than one reference image, and JPEG output of
the RGBA image have not been run through this class.

## Seed and trace

Without a `seed` the image part draws one per request (the sampling default would
be one fixed seed: the same prompt would give the same image every time). The
result carries the `seed` used and `trace`: one line of facts after every
pipeline stage (size, steps, guidance, seeds, shape / mean / spread of the prompt
embeddings, of the reference latents and of the latents, timesteps). The same
lines go to the log as `IMAGE-TRACE`. Two runs of one request with one seed must
give the same lines; the first stage whose line differs is where they part.

## Sections: text encoder and denoiser apart

The model has two sections that never need the device at the same time. They
are the roles of the disaggregation layer this package already carries
(`disagg_role`), not a second implementation:

| section | role | stages | modules |
|---|---|---|---|
| encoder | `encoder` | input validation, encoding (text encoder with vision tower, VAE encode of the references), noise latents, timesteps | text encoder, processor, VAE, scheduler |
| denoiser | `denoiser` | denoising, VAE decode | transformer, VAE, scheduler |

```python
encoder = InProcessImageModel.from_env(role="encoder", device_index=k)
encoder.load(reference_images=1)
package = encoder.encode(prompt, images=[data], seed=seed)   # CPU tensors
encoder.unload()
data = pack_package(package)                                  # bytes, any process / card

denoiser = InProcessImageModel.from_env(role="denoiser", device_index=0)
denoiser.load(width=package["request"]["width"],
              height=package["request"]["height"],
              reference_images=package["request"]["reference_images"])
result = denoiser.denoise(unpack_package(data))               # as generate()
```

The package is the request as the transfer layer splits it (`tensors`,
`scalars`) plus the layout and the reference latents of this model (`extra`);
`request` names the resolved size, the seed and the number of references.

`generate()` of an instance without a role runs both sections one after the
other on its device (the text encoder has left before the denoiser comes up):
this is the default; `split=False` or `FLLIPER_IMAGE_SPLIT=0` keeps both
resident as before. In this mode `load()` loads the encoder section only,
`generate()` leaves the denoiser section loaded, and a further `generate()`
swaps back. `encoder_device_index` puts the encoder section on another device
of the same process.

`need_mib` of a section counts its own weights and work; of a split instance it
is the larger of the two (the driver's load peak and run peak each), with both
under `sections`. Measured 2026-11-30 with each section alone on the
device (driver, CUDA context excluded, MiB; `driver_run_peak_mib` adds 200):

| | load | run, no reference | one reference | two references | 2048x2048, none |
|---|---|---|---|---|---|
| encoder | 9210 | 9226 | 9706 | 10290 | 9226 |
| denoiser | up to 10160 | up to 10160 | 11292 | 14924 | 10824 |

Both resident, one reference needs 19540. The split image is byte for byte the
image of the unsplit run with the same seed. Times: encoder load 5.1-6.2 s,
encode 0.1-0.9 s, denoiser load 3.8-4.2 s; a first image after `load()` 7.4 s,
every further one in the same load 11.8-12.7 s (the encoder comes back).

Several reference images work (the BLAKE3 hash kernel of the conditioning cache
is `runtime/kernels21/gpu_tensor_hash_blake3.py`, from upstream SGLang); two
were measured, `reference_calibrated` is False beyond.
