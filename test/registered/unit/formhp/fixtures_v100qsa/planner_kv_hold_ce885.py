"""VERBATIM extract of formhp_pf2b_stages.py @ ce885f487 (planner line desk/formhp-pf2b-v100qsa-plan-1109): the constants and v100_kv_hold_bytes. Test fixture ONLY."""
V100_KV_HKV, V100_KV_HEAD_DIM, V100_IDX_DIM, V100_IDX_RATIO, V100_KV_PAGE = 2, 256, 128, 4, 64


def v100_kv_hold_bytes(ntok: int, max_reqs: int = 1) -> int:
    """Bytes ONE V100 QSA layer holds in KV / indexer pages for an episode whose requests end at ``ntok`` tokens: the V100 stage sizes its pages PER
    REQUEST for the full length -- ``formhp_pf2b_compute_1cat.Pages`` (desk/formhp-v100qsa-1109 @ dd9215af9, line 1265ff.): ``reqs = [[r, 0, ntok] for r in
    range(max_reqs)]``, ``ntok = max(max_ctx, rest_tokens + prefix0)``; per request ``n = ceil(ntok / 64)`` K / V pages and ``ceil(ceil(ntok / 4) / 64)``
    indexer pages (at least 1), plus ONE scratch page of each; ``planned_bytes`` per attention layer:
    ``2 * hkv * pages_total * page * head_dim * 2 + ipages_total * page * idx_dim * 2``. So the hold is ~``max_reqs`` x 2112 B per token and layer
    (a shared page pool, later, makes this smaller again). The planner's ``ntok`` is the episode's prefix end; its ``requests`` stands for ``max_reqs``."""
    page, R = V100_KV_PAGE, V100_IDX_RATIO
    ntok, reqs = max(int(ntok), 1), max(1, int(max_reqs))
    n = -(-ntok // page)
    ni = max(-(-(-(-ntok // R)) // page), 1)
    return 2 * V100_KV_HKV * (reqs * n + 1) * page * V100_KV_HEAD_DIM * 2 + (reqs * ni + 1) * page * V100_IDX_DIM * 2
