# SPDX-License-Identifier: Apache-2.0
"""formhp-peerzc-1031 GPU check: the 3080's zero-copy share of the FORMAT path on a card. Not a test (no GPU in CI).

Run by the GPU holder on a 3080 (the card the peers run on), image flliper:0.1.0-formb218-cu130 or newer, from the desk's worktree:

  docker run --rm --gpus device=1 -v /srv/flliper:/srv/flliper -e PYTHONPATH=/srv/flliper/wt-fl-peerzc-1031/python \\
    flliper:0.1.0-formb218-cu130 python3 /srv/flliper/wt-fl-peerzc-1031/test/manual/formhp_peerzc_gpu_check_1031.py

One JSON line per check; "ok" is the verdict. Checks:
  A visible          register_host_range (Portable | Mapped) on a memfd-like mmap -> formhp_zc.device_visible True at the base AND inside;
                     an UNREGISTERED anonymous mmap -> False (the AWQ boot of 31.10.: Triton's "cannot be accessed (cpu tensor?)")
  B grouped_peer     a ColdShare of grouped rows (relocated + published), PeerZc(format path) on the card: views at attach, warm_fmt,
                     activate() (card self-test, READY), compute/add through the mapped views == the same kernel over device copies (bit)
  C fold             the bf16 fold (fold_selftest) on the card
  (GGUF: its type table comes from a checkpoint -- the GGUF boot's own FORMHP-ZC peer lines are its check)
"""

from __future__ import annotations

import json
import mmap
import time

import torch


def emit(**kw):
    kw["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    print(json.dumps(kw), flush=True)


def check_visible(dev):
    from flliper.srt.layers.moe import formhp_transport as TR
    from flliper.srt.layers.moe import formhp_zc as Z

    n = 8 << 20
    mm = mmap.mmap(-1, n)
    buf = (torch.frombuffer(mm, dtype=torch.uint8))
    base = buf.data_ptr()
    before = Z.device_visible(base)
    emit(check="A_unregistered_mmap", visible=before[0], why=before[1], ok=not before[0])
    reg = TR.register_host_range(base, n)
    a, b = Z.device_visible(base), Z.device_visible(base + 5 * (1 << 20) + 64)
    emit(check="A_registered_mmap", registered=reg, base=a[0], inside=b[0], ok=bool(reg and a[0] and b[0]))
    TR.unregister_host_range(base)


def _world(fmt, dev):
    """A single-process ColdShare of 2 layers x 6 rows of ``fmt`` rows, relocated + published; READY words / arithmetic like the host."""
    from flliper.srt.layers.moe import formhp_peer_cold as PC
    from flliper.srt.layers.moe import formhp_transport as TR
    from flliper.srt.layers.moe import formhp_zc as Z

    if fmt == "grouped":
        from flliper.srt.expfmt.descriptor import FormatDescriptor as FD
        from flliper.srt.expfmt.kernel_impl import grouped_cpu as gc
        import flliper.srt.expfmt.formats.grouped as G
        from flliper.srt import formhp_expert_format as EF

        d = FD("int-sym", 4, 32, "bfloat16", "ct-pack-quantized")
        entry = G.make_entry(d)
        EF.current = lambda: entry   # this process serves one boot format
        G.current = lambda: entry
        H, I = 512, 256
        g = torch.Generator().manual_seed(3)
        ex = [gc.cpu_rows(d, gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, I, H, g), gc.synthetic_record(d, H, I, g))
              for _ in range(6)]
        copy = lambda rows: [gc.GroupedCpuRows(e.gu.clone(), e.down.clone(), e.n_embd, e.n_ff) for e in rows]  # noqa: E731
    else:
        raise SystemExit("gguf rows need a checkpoint type table: run the GGUF boot's own FORMHP-ZC peer lines instead")
    arenas = {l: copy(ex) for l in range(2)}
    sh = PC.create_local(PC.ColdShare.layout_for(arenas))
    PC.relocate_into_share(sh, arenas, threads=1)
    sh.pinned = bool(TR.register_host_range(sh.base_ptr(), sh.size))
    sh.publish(arenas)
    Z.publish_zc_arith(sh, host_a16=False)
    return Z, sh, arenas, H


def check_peer(dev, fmt="grouped"):
    Z, sh, arenas, H = _world(fmt, dev)
    K = 4
    pz = Z.PeerZc(sh, device=dev, seat=0, hidden=H, top_k=K, max_rows=8, z_max=8, lib_obj=Z.lib())
    emit(check="B_attach", fmt_path=pz.fmt_path, views=len(pz._views), ok=bool(pz.fmt_path and pz._views))
    ok, why = pz.warm_fmt()
    emit(check="B_warm", ok=ok, why=why)
    ready = pz.activate()
    emit(check="B_activate", ready=bool(ready), failed=pz.failed, rows_mapped=pz.rows_mapped, ok=bool(ready))
    if not ready:
        return
    ok2, why2 = pz.fold_selftest()
    emit(check="C_fold", ok=ok2, why=why2)
    # one more look at the mapped read: a REAL window through compute/add against the device copies
    g = torch.Generator().manual_seed(11)
    T = 6
    x = (torch.randn(T, H, generator=g) * 0.5).to(torch.bfloat16).to(dev)
    slots = torch.randint(-1, 6, (T, K), generator=g, dtype=torch.int32).to(dev)
    w = torch.rand(T, K, generator=g).to(dev)
    for i, tab in enumerate((pz.tab_sg, pz.tab_su, pz.tab_sd)):
        tab[0, :] = torch.from_numpy(sh.zc_scale[i, 0].copy()).to(dev)
    out = torch.zeros(T, H, device=dev)
    pz.compute(0, x, slots, w)
    pz.add(0, x, slots, w, out)
    from flliper.srt import formhp_expert_format as EF

    gu = torch.stack([arenas[0][r].gu for r in range(6)]).to(dev)
    dn = torch.stack([arenas[0][r].down for r in range(6)]).to(dev)
    one = torch.ones(6, device=dev)
    ref = EF.current().ops.zc_row_moe(0, gu, dn, x, slots, w, one, one, one)
    torch.cuda.synchronize(dev)
    emit(check="B_window_vs_device_copy", equal=bool(torch.equal(out, ref)), ok=bool(torch.equal(out, ref)))


def main():
    dev = torch.device("cuda", 0)
    emit(check="card", name=torch.cuda.get_device_name(dev), cc=list(torch.cuda.get_device_capability(dev)), ok=True)
    for fn in (check_visible, check_peer):
        try:
            fn(dev)
        except Exception as exc:  # noqa: BLE001 -- the error IS the result
            emit(check=fn.__name__, ok=False, error=f"{type(exc).__name__}: {str(exc)[:500]}")


if __name__ == "__main__":
    main()
