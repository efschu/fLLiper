# SPDX-License-Identifier: Apache-2.0
"""Gated-DeltaProduct (GDP) state backend: the linear half of the runtime's hybrid attention backend for Mistral Large 5
(nemochonk-1219 s4).

GDP is the gated delta rule with R Householder updates a token on an fp32 ``[H, V, K]`` state behind a causal conv window. Its
state lives where every hybrid model's does -- the runtime's state pool (``HybridReqToTokenPool.mamba_pool``: ``temporal``
[layers, slots, H, V, K] and ``conv`` [layers, slots, conv_dim, kernel - 1], sized from
``MistralLarge5Config.mamba2_cache_params``) -- so slot allocation, the prefix tree's state snapshots, HiCache and the
speculative commit are the runtime's, not the model's.

This class is the base class's contract (metadata, CUDA-graph state, state slots per request) plus three calls into the
mixer's own arithmetic (``models.mistral_large_5.GDPMixer``): the decode step, the verify pass, the prefill pass -- on the pool
layer's tensors. A verify pass leaves the state after every token and the conv windows in the pool's intermediate caches, in the
layout the GDN backend leaves them, so ``HybridLinearAttnBackend.update_mamba_state_after_mtp_verify`` commits unchanged.

Why not the GDN backend's kernels (read 19.12.): ``fla.fused_recurrent.fused_recurrent_gated_delta_rule_packed_decode`` runs
ONE delta step a token on a packed [q | k | v] row with equal q and k widths and one beta a head; GDP has R steps a token (decay
on the first, the read on the last), R keys / values / betas a head.

Fremdprojekte: sgl-project/sglang PR #59290 ``srt/layers/attention/linear/gdp_backend.py`` (Apache-2.0) -- the form (a
``MambaAttnBackendBase`` subclass, verify into the intermediate caches by batch row); its kernels are FlashInfer's, which need
sm_90 / sm_100 (that file's ``_gdp_prefill_backend``) -- this rig runs sm_120 / sm_86, so the kernels are the tree's
(``kernels/ops/mamba/gdp_step.py``, fla's chunk kernels with the monotone cumsum).
"""
from __future__ import annotations

from typing import Optional

import torch

from flliper.srt.layers.attention.hybrid_linear_attn_backend import MambaAttnBackendBase, _track_rows_host
from flliper.srt.mem_cache.memory_pool import MambaPool
from flliper.srt.runtime_context import get_server_args

__all__ = ["GDPAttnBackend"]


class GDPAttnBackend(MambaAttnBackendBase):
    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner):
        super().__init__(model_runner)
        pool = self.req_to_token_pool.mamba_pool
        self.conv_states_shape = pool.mamba_cache.conv[0].shape
        # rows of the intermediate caches a verify pass writes = batch positions (the GDN backend's rule: the commit reads row i
        # for request i of the pass)
        self.verify_intermediate_state_indices = torch.arange(
            self.req_to_token_pool.size, dtype=torch.int32, device=model_runner.device)
        # nemochonk-1222: a snapshot is exact at every row, so a pass that runs as two overlapping ranges writes a turn's second track in the range that holds it
        from flliper.srt import formhp_pf_overlap as _pfo

        _pfo.note_turn_cut_backend()

    # ---- the pool layer -------------------------------------------------------------------------------------------------------
    def _layer(self, layer_id: int):
        return self.req_to_token_pool.mamba2_layer_cache(layer_id)

    def _window_phys(self, layer_id: int) -> Optional[torch.Tensor]:
        """The layer's shared intermediate conv buffer [rows, conv_dim, D + kernel - 2] where the pool keeps the per-token
        windows overlapped (CUDA, chain drafts), else None (one window a token)."""
        pool = self.req_to_token_pool.mamba_pool
        phys = getattr(pool, "_intermediate_conv_window_phys", None)
        if not phys or phys[0].dim() != 4:
            return None
        return phys[0][self.req_to_token_pool.mamba_map[layer_id]]

    # The base class prepares the GDN / Mamba2 kernels' snapshot sources for a tracked prefill (rows of the packed input, the chunk
    # kernel's per-chunk states). GDP's prefill takes the snapshot where it is exact -- between two parts of the sequence
    # (:meth:`_extend_track`) -- so neither is built.
    def _init_track_conv_indices(self, query_start_loc, forward_batch):
        return None

    def _init_track_ssm_indices(self, mamba_cache_indices, forward_batch):
        return None, None, None, None

    def init_forward_metadata(self, forward_batch):
        super().init_forward_metadata(forward_batch)
        # nemochonk-1219 (p2): the snapshot plan of a tracked prefill is built HERE, from the batch the metadata is built from. A
        # prefill-graph replay (formhp_pfgraph) hands forward() the graph's static batch: lengths and slots live, the track fields
        # none (they are no graph slot under a speculative algorithm) -- read there, a replayed pass would raise or, worse, drop
        # the prefix tree's snapshot.
        self._track_of = None
        md = self.forward_metadata
        mode = forward_batch.forward_mode
        # getattr: forward-batch doubles predating the field carry no plan
        turn = getattr(forward_batch, "pdflip_turn_tracks", None)
        own = bool(getattr(md, "has_mamba_track_mask", False))
        if (own or getattr(turn, "piece", False)) and mode.is_extend() and not mode.is_target_verify():
            # a range of an overlapped pass can hold the turn's track without the row's own one: that lies in the other range
            plan = self._track_plan(forward_batch, md, _track_rows_host(self, forward_batch)) if own else {}
            if turn is not None:
                self._turn_rows(forward_batch, plan)
            self._track_of = (md, plan)

    def _turn_rows(self, forward_batch, plan) -> None:
        """nemochonk-1220 (k29) TURN ANCHOR (pdflip/turn_anchor.py; the GDN backend's ``_pdflip_turn_rows``): the batch's SECOND tracks
        join the snapshot plan -- the state after ``target - prefix`` tokens of the row's pass also goes into the turn slot (the
        sequence runs in one more part, :meth:`GDPMixer.extend_pool`) -- and the descriptor is marked written (``gdn``: the recurrent
        state; GDP has no side states). The row's own track stays. A batch whose geometry is not the planned one gets no rows and no
        mark (the tree frees the slot, inserts the node split-only)."""
        from flliper.srt.pdflip import turn_anchor as _ta

        tt = _ta.forward_rows(forward_batch)
        if tt is None:
            return
        dst = self._translate_mamba_indices(torch.cat([s.view(-1) for s in tt.slots]).to(device=self.device, dtype=torch.int64))
        for k, (row, t, p) in enumerate(zip(tt.rows, tt.targets, tt.prefixes)):
            cuts = plan.get(int(row))
            cuts = [] if cuts is None else (list(cuts) if isinstance(cuts, list) else [cuts])
            cuts.append((int(t) - int(p), dst[k: k + 1]))
            plan[int(row)] = cuts
        tt.dst_phys = dst
        tt.done.add("gdn")

    # ---- forward ----------------------------------------------------------------------------------------------------------------
    def forward_decode(self, layer, forward_batch, mixed_qkv: torch.Tensor = None, **kwargs) -> torch.Tensor:
        cache = self._layer(layer.layer_id)
        conv_states, ssm_states = cache.conv[0], cache.temporal
        idx = self.forward_metadata.mamba_cache_indices
        out = layer.decode_step(mixed_qkv, ssm_states, conv_states, idx, conv_cm=True)
        self._track_mamba_state_decode(forward_batch, conv_states, ssm_states, idx)
        return out

    def forward_extend(self, layer, forward_batch, mixed_qkv: torch.Tensor = None, **kwargs) -> torch.Tensor:
        md = self.forward_metadata
        cache = self._layer(layer.layer_id)
        conv_states, ssm_states = cache.conv[0], cache.temporal
        idx = md.mamba_cache_indices
        if forward_batch.forward_mode.is_target_verify():
            if not isinstance(cache, MambaPool.SpeculativeState) or cache.intermediate_ssm is None:
                raise RuntimeError("GDP target verify: the state pool has no per-draft intermediate state (a pool built without "
                                   "--speculative-num-draft-tokens, or the ReplaySSM spec ring: GDN only)")
            if md.retrieve_parent_token is not None:
                raise NotImplementedError("GDP target verify: chain drafts only (--speculative-eagle-topk 1)")
            w = int(forward_batch.spec_info.draft_token_num)
            b_n = mixed_qkv.shape[0] // w
            if b_n * w != mixed_qkv.shape[0]:
                raise RuntimeError(f"GDP target verify: {mixed_qkv.shape[0]} rows are not whole passes of {w} tokens")
            return layer.verify_pool(mixed_qkv, ssm_states, conv_states, idx[:b_n], cache.intermediate_ssm,
                                     cache.intermediate_conv_window[0], self.verify_intermediate_state_indices[:b_n], w,
                                     phys=self._window_phys(layer.layer_id), **({} if (at := getattr(self.req_to_token_pool.mamba_pool, "verify_places", None)) is None else {"places": at.table}))
        lens = forward_batch.extend_seq_lens_cpu
        if lens is None:
            lens = forward_batch.extend_seq_lens.tolist()
        prefix = forward_batch.extend_prefix_lens_cpu
        if prefix is None:
            prefix = forward_batch.extend_prefix_lens.tolist()
        bounds = [0]
        for n in lens:
            bounds.append(bounds[-1] + int(n))
        return layer.extend_pool(mixed_qkv, ssm_states, conv_states, idx, bounds, [int(p) == 0 for p in prefix],
                                 track=self._extend_track(forward_batch))

    def _extend_track(self, forward_batch):
        """{row: (cut, slot)} of the prefill rows whose state the prefix tree snapshots: the state after ``cut`` tokens of the
        row's pass (``ForwardBatch.mamba_track_aligned_lens``: the tracked length floored to the snapshot chunk -- the one home
        of that rule) goes into the row's track slot; k29: a row with a TURN ANCHOR maps to a list of such pairs (:meth:`_turn_rows`).
        None = no row is tracked. Computed once a pass (every GDP layer reads it)."""
        md = self.forward_metadata
        got = getattr(self, "_track_of", None)
        if got is not None and got[0] is md:
            return got[1]
        if not md.has_mamba_track_mask:
            return None
        track = self._track_plan(forward_batch, md, _track_rows_host(self, forward_batch))      # a metadata object set by another path than init_forward_metadata
        self._track_of = (md, track)
        return track

    @staticmethod
    def _track_plan(forward_batch, md, rows=None):
        """``rows``: ``hybrid_linear_attn_backend._track_rows_host`` (nemochonk-1224): with it nothing is read from the card, which may still be at the piece before."""
        dst = md.mamba_track_indices
        if rows is not None and dst is not None:
            chunk = get_server_args().mamba_cache_chunk_size
            return {i: (n // chunk * chunk, dst[i: i + 1]) for i, n, _first in rows}
        aligned = forward_batch.mamba_track_aligned_lens()
        if aligned is None or dst is None:
            raise RuntimeError("GDP prefill: the batch asks for state snapshots (mamba_track_mask) without the tracked lengths / "
                               "track slots")
        mask = forward_batch.mamba_track_mask.tolist()
        cuts = aligned.tolist()
        return {i: (int(cuts[i]), dst[i: i + 1]) for i, m in enumerate(mask) if m}
