"""formhp-pf2b-runner-1108 S1g (part 4): a stage EPISODE on a worker rank over the real model -- the shells of the stage's layers filled from the
place swap, the layers' attention geometry the host's, the MoE cursor walking the stage's layers; and everything back at the end.

Keys are MODULE PATHS (``model.named_modules()``): host and worker build the same module tree, so the path of a worker's shell names exactly
the host module whose tensors it needs (a checkpoint prefix need not equal the module path: the QSA projections sit directly on the decoder
layer). The host side collects the tensors by path (``collect_stage_weights``: what the place swap moves P2P, formhp_pf2b_swap), the worker
side materializes by path (``StageEpisode.enter``) and drops them again (``leave``).
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

from torch import nn

from flliper.srt import formhp_pf2b_shells as SH


def shell_paths(model: nn.Module, layers: Iterable[int]) -> Dict[str, SH.StageShell]:
    want = {int(x) for x in layers}
    return {p: m for p, m in model.named_modules() if isinstance(m, SH.StageShell) and m.layer in want}


def collect_stage_weights(host_model: nn.Module, paths: Iterable[str]) -> Dict[str, Dict[str, Any]]:
    """The host's parameters + buffers of the modules at ``paths`` (relative names) -- the payload of the place swap's dense direction."""
    mods = dict(host_model.named_modules())
    skip_rope = SH.rope_cache_skip_on()
    out: Dict[str, Dict[str, Any]] = {}
    for p in paths:
        m = mods.get(p)
        if m is None:
            raise SH.StageWeightMismatch(f"the host has no module at {p!r}")
        d = dict(m.named_parameters())
        # pf2b-prefill-1111 part 2: derivable RoPE caches stay on the host (the stage fills its own at the ARM, formhp_pf2b_stagesvc);
        # moving the indexer's 640 MiB cache refused every 3080 QSA stage (boot int9 065038, episodes 23/36).
        d.update({k: v for k, v in m.named_buffers() if not (skip_rope and SH.is_derivable_rope_buffer(k))})
        out[p] = d
    return out


def materialize_by_path(model: nn.Module, paths: Mapping[str, SH.StageShell], weights: Mapping[str, Mapping[str, Any]], *, dtype: Any = None,
                        device: Any = None) -> int:
    """Build every shell at ``paths`` with its own build (stage_build, under the model's ``dtype`` / ``device`` -- formhp-pf2bswmm-1110: the model's own
    construction ran under both, an episode's build must too) and load ``weights[path]``; the parent layers enter the stage geometry once. Returns
    how many modules were materialized."""
    mods = dict(model.named_modules())
    entered = set()
    n = 0
    for path, sh in paths.items():
        parent_path, _, name = path.rpartition(".")
        parent = mods[parent_path] if parent_path else model
        if id(parent) not in entered and hasattr(parent, "pf2b_enter_stage"):
            parent.pf2b_enter_stage()
            entered.add(id(parent))
        if sh.build is None:
            raise SH.StageWeightMismatch(f"shell {path!r} ({sh.kind}) carries no build")
        with SH.stage_build(dtype, device):
            real = sh.build()
        if path in weights:
            SH.load_swapped(real, weights[path])
        object.__setattr__(real, "_pf2b_shell", sh)
        setattr(parent, name, real)
        n += 1
    return n


class StageEpisode:
    """One stage's episode on a worker: ``enter(weights)`` materializes the stage layers and sets the MoE cursor's range, ``leave()`` restores
    the shells, the geometry and the cursor (the memory goes back to the experts with the modules)."""

    def __init__(self, model: nn.Module, layers: Sequence[int], *, cursor: Any = None, dtype: Any = None, device: Any = None):
        self.model, self.layers, self.cursor = model, sorted(int(x) for x in layers), cursor
        self.dtype, self.device = dtype, device
        self.paths = shell_paths(model, self.layers)
        self.active = False

    def enter(self, weights: Mapping[str, Mapping[str, Any]]) -> int:
        n = materialize_by_path(self.model, self.paths, weights, dtype=self.dtype, device=self.device)
        if self.cursor is not None:
            self.cursor.set_range(self.layers)
        self.active = True
        return n

    def leave(self) -> int:
        n = SH.dematerialize_shells(self.model)
        if self.cursor is not None:
            self.cursor.set_range(None)
        self.active = False
        return n
