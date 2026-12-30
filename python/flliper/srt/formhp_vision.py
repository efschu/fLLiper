# SPDX-License-Identifier: Apache-2.0
"""Form B vision tower on the host (formhp-vision-1026).

WHAT THE LAYOUT SAYS
--------------------
Under ``--formhp`` the host (TP rank 0, the 5090) becomes a world of one after the peer detach
(``formhp_detach``); the two 3080 peers then only serve expert requests in a flag loop and never run model code
again. A vision tower can therefore only run on the host, and only unsharded: weight-TP = 1, no collective in its
forward (a TP=3 tower would all-reduce with peers that are not coming -- before the detach a hang, after it a
:class:`formhp_detach.FormhpDetachedCollective`). This is the same move formhp-u made for embed / lm_head
(``formhp_heads.vocab_is_unsharded``).

  host   builds ``Qwen3VLMoeVisionModel(use_data_parallel=True)``: every Linear / VisionAttention / pos_embed with
         tp_size 1 (the upstream DP-encoder construction, no ``tensor_model_parallel_*`` call reachable), and calls it
         DIRECTLY in ``get_image_feature`` / ``get_video_feature`` -- not ``run_dp_sharded_mrope_vision_model``, whose
         image split + ``attn_tp_group.all_gather`` reads ``get_parallel().attn_tp_size`` (3 at construction).
  peers  build NO tower (``visual = None``): no parameter, no VRAM; ``Qwen4Exp.weight_name_needed`` already vetoes
         every ``visual.*`` tensor on a Form A worker, and ``skip_vision_weight`` drops any that still arrives.

The plan books the tower on the host (``formhp_construct.solve_boot_plan``: the host card ``carries_vision``; its
weights measured from the checkpoint's ``visual.*`` headers, 0.836 GiB on the dealignai export = 7 host slots of
0.1236 GiB, a trade accepted 26.10.).

LEASE MODE (formhp-vision-lease-1026, the Form B DEFAULT)
-----------------------------------------------------
``FLLIPER_FORMHP_VISION=lease`` (launcher: ``--pdflip-vision transient`` under ``--formhp``, the default for an unset flag):
the tower is NOT resident. The model is built with ``language_model_only`` (no tower on any rank, no ``visual.*`` read at
load, the processor still tokenizes images) and the plan books NO tower and NO ViT post on the host -- the host keeps the
text-only slot count. Per image request the host's scheduler runs the in-rank vision stage (``pdflip.vision_rank_runner``,
place ``weights``) with :class:`pdflip.vision_victim_formhp.FormhpHostExpertVictims` as the victim source: the tower's
parameters become views on rows of the host's OWN resident expert arena (the Marlin w13 / w2 tensors of the host tier),
whose bytes are first copied to a host-RAM image; the tower is read from the checkpoint into those views, the image is
encoded (one item at a time; its activations come from the allocator's idle prefill transient), the rows are written back
from the host image and checksummed (a mismatch is W110c, FATAL -- the host never decodes on foreign bytes). The stage runs
synchronously inside one scheduler pass before the admission, after PP0's last forward was waited for: no decode / verify
window can run while the rows are lent. ``resident`` stays an explicit option (``--pdflip-vision resident``).

Everything here is a pure function of process state (env + the published Form B role), identical on every start of a
rank; nothing here refuses or gates at runtime. Form A and every classic boot: ``formhp_vision_role`` returns None and
the model builds the tower exactly as before.
"""

from __future__ import annotations

import logging
from typing import Optional

logger = logging.getLogger(__name__)

__all__ = [
    "VISION_HOST",
    "VISION_PEER_SKIP",
    "VISION_LEASE",
    "VISION_LEASE_ENV",
    "formhp_vision_role",
    "formhp_vision_lease_active",
    "images_only",
    "vision_build_line",
]

#: formhp-vision-lease-1026: the group-D env the launcher publishes for a lease boot (registered in environ.py)
VISION_LEASE_ENV = "FLLIPER_FORMHP_VISION"
#: its value: the tower is leased per image request on the host (no resident tower, no resident plan post)
VISION_LEASE = "lease"


def formhp_vision_lease_active(env=None) -> bool:
    """True in a ``--formhp`` process whose launcher published ``FLLIPER_FORMHP_VISION=lease`` (any rank; the stage itself
    arms only on the host). Pure env read: the same answer in the plan, the scheduler and the D-guard."""
    import os

    e = os.environ if env is None else env
    on = str(e.get("FLLIPER_FORMHP", "") or "").strip().lower() in ("1", "true", "yes", "on")
    return on and str(e.get(VISION_LEASE_ENV, "") or "").strip().lower() == VISION_LEASE


def images_only(videos: bool, audio: bool) -> Optional[str]:
    """What a client is told whose request brings more than text and images, or None. The stage that encodes under the lease knows still images alone (``vision_rank_runner.run_stage``): a video went all the way to
    it and came back as a failure of the server's, to be tried again (HTTP 503). A model whose processor has no videos (Mistral Large 5) let it fall and answered without it."""
    brought = [kind for kind, there in (("videos", videos), ("audio", audio)) if there]
    if not brought or not formhp_vision_lease_active():
        return None
    return f"This server takes text and images, but no {' and no '.join(brought)}." + (" Single frames of a video can be sent as images." if videos else "")


#: this process is the Form B host: build the tower unsharded (TP = 1) and run it rank-locally
VISION_HOST = "host"
#: this process is a Form B peer: build no tower (it never runs model code after the detach)
VISION_PEER_SKIP = "peer-skip"


def formhp_vision_role() -> Optional[str]:
    """``VISION_HOST`` / ``VISION_PEER_SKIP`` under Form B, None everywhere else (Form A, classic boots, desk).

    The role comes from the Form B boot plan published BEFORE the model is built (``formhp_construct.
    formhp_prepare_process`` -> ``role_of_current_process``). Before a plan exists (the draft worker, tests) the Form A
    role plan decides: a worker rank skips, any other rank is the host."""
    from flliper.srt.formhp_worker_forward import formhp_active

    if not formhp_active():
        return None
    try:
        from flliper.srt.formhp_construct import role_of_current_process

        role = role_of_current_process()
    except Exception:  # noqa: BLE001 -- no plan module state (desk): fall back to the role plan
        role = None
    if role is not None:
        return VISION_HOST if role == "host" else VISION_PEER_SKIP
    from flliper.srt.rank_role import this_rank_is_form_a_worker

    return VISION_PEER_SKIP if this_rank_is_form_a_worker() else VISION_HOST


def vision_build_line(role: str, *, built: bool, params: int = 0, nbytes: int = 0, dtype: str = "",
                      lease: bool = False) -> str:
    """The one log line per rank that names what this rank did with the tower."""
    if role == VISION_HOST and lease and not built:
        return (
            "FORMHP-VISION host: vision tower NOT resident -- LEASED per image request (formhp-vision-lease-1026): the "
            "in-rank stage borrows rows of this host's resident expert arena for the tower weights, encodes, writes them "
            "back and checksums them; no tower post and no ViT post are booked on the host"
        )
    if role == VISION_HOST:
        return (
            f"FORMHP-VISION host: vision tower BUILT on the host, unsharded (TP=1, use_data_parallel, no collective in "
            f"its forward; called rank-locally, never run_dp_sharded): {params} parameters "
            f"{nbytes / 2**30:.3f} GiB {dtype} -- booked on the host by the Form B plan"
            if built else
            "FORMHP-VISION host: vision tower NOT built (--no-enable-multimodal / language_model_only): text-only boot"
        )
    return (
        "FORMHP-VISION peer: no vision tower on this rank (Form B peers serve experts only and never run model code "
        "after the detach; the tower lives on the host)"
    )
