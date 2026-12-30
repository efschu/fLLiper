# SPDX-License-Identifier: Apache-2.0
"""formhp_l3d_kernels -- the disk tier's index rows of EVERY layer in one launch (line l3).

Basalt (basalt-v010, MIT) keeps a position's cells of every layer side by side in one range of its pool (models/mistral5/session.cpp:330-340,
cell_sizes at 83-88: per SDSA layer the K/V row and the index row), positions one after the other -- so its restore_cells
(session_state.cpp:176-190) is ONE contiguous host-to-device copy. Here every layer has its own index buffer
(sparse_mqa_kv_pool.index_k_buffer_pool) and a batch's rows are scattered over the pool by the allocator, so no single memcpy can do it:
the one call is one kernel over (rows x layers) that reads the batch's mapped staging (layer-major [L][n][ROW] bytes, filled by the
readers) and writes each row into its layer's buffer at its row id, the layers' buffers named by a pointer table. On a side thread every
torch / ctypes call hands the GIL to the busy scheduler thread and waits up to the switch interval for it back; one launch instead of one
index_copy_ per layer.
"""
import triton
import triton.language as tl

#: the decoration of l3d_idx_rows -- also what the compile probe for the card's target builds it with (test_formhp_l3d_kernels_compile_1221)
JIT_KW = {"do_not_specialize": ["n"]}
#: its arguments as the restore passes them: the readers' staging (mapped pinned uint8), the pointer table (mapped pinned int64[L]), the
#: batch's row ids (int64, the staging's ids region), the row count; ROW = the pool's index row in bytes (132 in the operation: the fp8
#: index pool is uint8), BLOCK = ROW rounded up to a power of two
SIGNATURE = {"src": "*u8", "tab": "*i64", "ids": "*i64", "n": "i32", "ROW": "constexpr", "BLOCK": "constexpr"}


@triton.jit(**JIT_KW)
def l3d_idx_rows(src, tab, ids, n, ROW: tl.constexpr, BLOCK: tl.constexpr):
    """Row j of layer l of the staging ``src`` -> byte row ``ids[j]`` of the buffer at ``tab[l]``. Grid (n, L); BLOCK >= ROW, a power of 2."""
    j = tl.program_id(0).to(tl.int64)
    lay = tl.program_id(1).to(tl.int64)
    base = tl.load(tab + lay).to(tl.pointer_type(tl.uint8))
    row = tl.load(ids + j)
    o = tl.arange(0, BLOCK)
    m = o < ROW
    v = tl.load(src + (lay * n + j) * ROW + o, mask=m)
    tl.store(base + row * ROW + o, v, mask=m)
