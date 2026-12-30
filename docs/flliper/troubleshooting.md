# Troubleshooting

Messages of the server that point here, and what to do.

## The kernel package

The server's own CUDA kernels come in the Python module `sgl_kernel`. Two packages install a module of that name:

| Package | What it is |
|---|---|
| `sglang-kernel` | the one fLLiper asks for; the version is in `python/pyproject.toml` |
| `sgl-kernel` | SGLang's older package. Some versions lack kernels that fLLiper needs, for example `int8_scaled_mm` for INT8 models |

pip sees two different names and reports no conflict. Whichever was installed last owns the files. A later `pip install` that pulls in `sgl-kernel` therefore takes kernels away without a word.

**Check** (reads the installed files, loads nothing):

```bash
python python/flliper/srt/utils/kernel_dist_guard.py \
    --site-packages "$(python -c 'import site; print(site.getsitepackages()[0])')" --require-arm
```

`verdict=ARMED` means: one package owns the module and the INT8 kernel is in it.

**Repair.** Stop every server that runs from this Python environment first: replacing the files under a running process breaks it.

```bash
pip uninstall -y sgl-kernel sglang-kernel
pip install sglang_kernel-*.whl      # the right one
```

Build the wheel from `sgl-kernel/` in this repository; `docker/kernel-wheel/README.md` says how an image gets it. The release image has the right one already.

## An answer ends with "FORMHP-WRONG-SUM ... please ask again"

The server checks its own work: every expert of every token has to be computed exactly once, by one card or by the
processor. This answer did not pass, so it was ended with an error (503) instead of being given wrong. Ask again: the
text is read anew, and nothing that was computed wrong stays in a cache or on the disk. The server goes on.

`/server_info` says what has happened since the start, in `internal_states[0]["formhp_wrong_sum"]`:

| Field | Meaning |
|---|---|
| `found` | Wrong sums since the start. Each has ended the answers it was in |
| `disk` | `open`; `stands` until what was wrong is out of the caches; `closed`: no conversation is stored any more until the next start (from the second wrong sum on), those that are there are still read |
| `restart_server` | `true`: something that was computed wrong is left in the caches. Start the server anew. `why` says what happened |

If it happens more than once, please report it with the log lines that contain `WRONG SUM`.

## Which network device carries what

Only for a server that spans several machines. Four kinds of traffic exist:

| Traffic | Carried by | Chosen with |
|---|---|---|
| small messages between the cards of a group (decode) | one UCX context per rank | `--collective-net-small` |
| large messages between the cards of a group (prefill) | the same context | `--collective-net-small` |
| K/V caches between a prefill and a decode server, and the cache on disk or in RAM | the transfer engine | `--collective-net-bulk`, which sets `--disaggregation-ib-device` |
| start and control messages | gloo | `--dist-init-addr`, `GLOO_SOCKET_IFNAME` |

- **The first two cannot be separated.** They share one context, whatever the two flags say. The server writes that to its log when the flags name different devices.
- **When it pays:** a host with two usable links, one with the lower latency and one with the higher bandwidth. With a single link the flags only name what happens anyway.
- **The values differ between the machines.** Each side names its own device (`rocep4s0f1:1`, a list with commas, or `all`); what has to match is the cable. A device that does not exist is refused at the start, with the names of those that do.
