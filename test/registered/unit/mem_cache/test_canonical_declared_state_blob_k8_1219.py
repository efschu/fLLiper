"""nemochonk-1219 (k8, taken over by line l3 21.12. -- main): the disk tier's canonical state blob of a DECLARED
state shape (``canonical_page_store.derive_mamba_blob_spec``). The two tests of k8 stood in the k5 sidecar file, which this tree does not carry;
they are moved here unchanged. CPU only."""
import types

import pytest
import torch


def test_the_canonical_state_blob_of_a_declared_shape():
    """nemochonk-1219 (k8): the disk tier's canonical state blob for a linear-attention family that is not the Qwen GDN one -- the
    first hierarchy boot of Mistral Large 5 died here (19.12.: 'CanonicalPageError: the model config does not expose
    linear_num_value_heads, linear_num_key_heads ...'). The spec comes from the unsharded state shape the config declares; its
    bytes are the state pool's bytes of one request."""
    import json
    import os

    hdr = "/srv/flliper/work/nemochonk-1219/hdr/mistralai_NemoChonk-Nano-95B-A7B-Preview.params.json"
    if not os.path.isfile(hdr):
        pytest.skip("the checkpoint's params.json is not on this box")
    from flliper.srt.configs.mistral_large_5 import mistral_large_5_config_from_params
    from flliper.srt.mem_cache.canonical_page_store import CanonicalPageError, derive_mamba_blob_spec

    cfg = mistral_large_5_config_from_params(json.load(open(hdr)))
    n_gdp = len(cfg.gdp_layer_ids)
    pool = types.SimpleNamespace(temporal_dtype=torch.float32, conv_dtype=torch.bfloat16)
    spec = derive_mamba_blob_spec(cfg, pool, num_linear_layers=n_gdp)
    shape = cfg.mamba2_cache_params_host.shape
    assert (spec.num_layers, spec.num_heads, spec.head_dim, spec.state_size) == (n_gdp,) + tuple(int(x) for x in shape.temporal)
    assert spec.conv_dim == int(shape.conv_dim) == spec.key_dim * 2 + spec.value_dim
    assert spec.conv_width == int(shape.conv_kernel) - 1
    assert spec.temporal_layer_bytes == 24 * 64 * 128 * 4
    assert spec.total_bytes == n_gdp * (24 * 64 * 128 * 4 + int(shape.conv_dim) * (int(shape.conv_kernel) - 1) * 2)
    # a config that declares nothing is still refused by name
    with pytest.raises(CanonicalPageError, match="linear_num_value_heads"):
        derive_mamba_blob_spec(types.SimpleNamespace(), pool, num_linear_layers=4)


def test_the_qwen_gdn_blob_geometry_is_unchanged():
    """k8 must not move the Qwen GDN family's canonical blob (its store on disk is read by that geometry): a config WITH the GDN
    fields is priced by ``qwen3_5_mamba_spec`` exactly as before -- also when it carries a declared shape beside them."""
    from flliper.srt.mem_cache.canonical_page_store import derive_mamba_blob_spec
    from flliper.srt.mem_cache.hicache_migrate import qwen3_5_mamba_spec

    fields = dict(linear_num_value_heads=48, linear_value_head_dim=128, linear_key_head_dim=128, linear_num_key_heads=16,
                  linear_conv_kernel_dim=4)
    pool = types.SimpleNamespace(temporal_dtype=torch.float32, conv_dtype=torch.bfloat16)
    want = qwen3_5_mamba_spec(fields, num_linear_layers=36, units=16, temporal_itemsize=4, conv_itemsize=2)
    assert derive_mamba_blob_spec(types.SimpleNamespace(**fields), pool, num_linear_layers=36) == want
    bogus = types.SimpleNamespace(shape=types.SimpleNamespace(conv_dim=10, intermediate_size=2, num_heads=1, head_dim=1,
                                                              state_size=1, conv_kernel=2))
    assert derive_mamba_blob_spec(types.SimpleNamespace(mamba2_cache_params_host=bogus, **fields), pool,
                                  num_linear_layers=36) == want
    coarse = qwen3_5_mamba_spec(fields, num_linear_layers=36, units=8, temporal_itemsize=4, conv_itemsize=2)
    assert derive_mamba_blob_spec(types.SimpleNamespace(gdn_tp_units=8, **fields), pool, num_linear_layers=36) == coarse
