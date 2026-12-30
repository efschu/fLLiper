# docker/flliper: the start profiles, and how the image was built before 0.1

The image is built with [`docker/Dockerfile`](../Dockerfile) ([how](../../docs/flliper/build_image.md)). It takes from this folder the profiles of Qwen3.8-27B, the measurements
these name, and the health check. The other models are started with the scripts in [`scripts/serve`](../../scripts/serve).

| path | what |
|---|---|
| `profiles_release/*.env` | The start profiles: which checkpoint, which cards, which switches. The entrypoint reads the one `FLLIPER_PROFILE` names. The image holds `27b`, `27b-nvfp4`, `27b-fp8` and what they read; [`docker/Dockerfile`](../Dockerfile) has the list. The others are only here: they were not started on the state of 0.1, or do not start any more. What the words in `PROFILE_STATUS` mean is on the [page of the models](../../docs/flliper/models.md). |
| `profiles_release/*x3090.env`, `_3090_common.sh` | Profiles for two to seven RTX 3090. They are calculated: nobody has started one yet. Not in the image. |
| `profiles/`, `profiles_vorbereitet/` | Forms that were tried or prepared. Not in the image. |
| `*.env.alt` | The same profiles from before the product had its name, for comparison. No server reads them. |
| `profile_data/` | What the profiles point to: the measured speeds of the cards, and what the cards hand to each other at a change between prefill and decode. |
| `healthcheck.sh` | The container's health check. |
| `Dockerfile.flliper`, `make_flat_ctx.sh`, `fi_seed_export.sh` | How the image was built before 0.1, from a folder put together on the reference machine out of two checkouts, wheels and an environment that are not here. They do not run from this repository alone. |
| `host_publish_flliper.sh` and its self-test | The locks an image had to pass before it was published. |

The variables in the container begin with `FLLIPER_`. The older names are still read; where both are set the new one wins, and the log says so.
