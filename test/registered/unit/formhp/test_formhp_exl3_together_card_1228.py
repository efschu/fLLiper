"""The joint kernel of a prompt's experts (expfmt/kernel_impl/exl3_recon.py) on a card, called as FORMHP-PD calls it (formhp_pd_exl3.Together): DeepSeek-V4.1's experts with random codes, a wave of 32 of a
block's 384, pieces of 20 000 and 24 000 tokens (312 and 375 rows an expert), 2, 4 and 8 experts unpacked at a time. How long a wave takes, and which launches take it. No stream waits for anything here that the
kernel does not wait for itself."""
import time

import pytest
import torch

CARDS = [i for i in range(torch.cuda.device_count()) if torch.cuda.get_device_capability(i)[0] >= 8] if torch.cuda.is_available() else []
HID, INTER, EXPERTS, WAVE, TOP, BITS = 5120, 2304, 384, 32, 6, 2.5
#: experts a time, rows of a group
SIZES = ((2, 4096), (4, 4096), (8, 4096), (8, 8192))
PIECES = (20000, 24000)


class Marked:
    """The module's launches with an event in front of each and behind it; they are read when everything is done."""

    def __init__(self, ext):
        self._ext, self.at = ext, []

    def __getattr__(self, name):
        f = getattr(self._ext, name)
        if not callable(f):
            return f

        def fn(*a):
            e = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            e[0].record()
            got = f(*a)
            e[1].record()
            self.at.append((name, *e))
            return got
        return fn

    def ms(self):
        out = {}
        for name, a, e in self.at:
            n, t = out.get(name, (0, 0.0))
            out[name] = n + 1, t + a.elapsed_time(e)
        return out


def block(dev, kind):
    """A block of ``WAVE`` experts in the arena's layout: random codes, signs and small scales."""
    from flliper.srt.expfmt.kernel_impl import exl3_rows as R

    g = torch.Generator().manual_seed(1)
    ng, nd = R.row_bytes(HID, INTER, BITS, BITS, 2)
    lay = R.row_layout(HID, INTER, BITS, BITS, 2)
    rows = torch.empty((WAVE, ng + nd), dtype=torch.uint8).random_(0, 256, generator=g)
    for f, at in (("su13", 0), ("sv13", 0), ("su2", ng), ("sv2", ng)):
        _run, off, nb = lay[f]
        v = torch.where(torch.rand((WAVE, nb // 2), generator=g) < 0.5, -1.0, 1.0) * (1.0 if f.startswith("su") else 0.02)
        rows[:, at + off: at + off + nb] = v.half().contiguous().view(torch.uint8)
    return R.block_from_rows(rows[:, :ng].to(dev), rows[:, ng:].to(dev), HID, INTER, BITS, BITS, "mul1")


@pytest.mark.parametrize("card", CARDS or [pytest.param(None, marks=pytest.mark.skip(reason="needs a 5090 or a 3080"))])
def test_card_how_many_at_a_time(card, monkeypatch):
    from flliper.srt.expfmt import entry
    from flliper.srt.expfmt.kernel_impl import exl3_recon as R
    from flliper.srt.expfmt.registry import ExpertKind
    from flliper.srt.formhp_pd_exl3 import Together
    from flliper.srt.formhp_pd_supply import Lanes

    kind = ExpertKind(clamp=10.0)
    monkeypatch.setattr(entry, "current_kind", lambda: kind)
    dev = torch.device("cuda", card)
    with torch.cuda.device(card):
        name, own, g, where = torch.cuda.get_device_name(card)[-8:], block(dev, kind), torch.Generator().manual_seed(2), [(e, e) for e in range(WAVE)]
        for T in PIECES:
            asked = 0.4 * torch.randn(EXPERTS, generator=g)                             # (some experts are asked more often than others: drawn by weight, six different ones a token)
            ids = torch.cat([(asked - torch.log(-torch.log(torch.rand((2000, EXPERTS), generator=g).clamp(1e-9, 1 - 1e-7)))).topk(TOP).indices for _ in range(T // 2000)]).to(dev)
            lanes, x = Lanes(ids, torch.rand((T, TOP), generator=g).to(dev) + 0.05, EXPERTS), (torch.randn((T, HID), device=dev) * 0.5).half()
            n, sums, first = sum(lanes.count[:WAVE]), {}, None
            print(f"\nZEIT {name}, Stueck {T} Token: {WAVE} Experten, {n} Zeilen, {n / WAVE:.0f} je Experte ({min(lanes.count[:WAVE])} bis {max(lanes.count[:WAVE])})", flush=True)
            for group, rows in SIZES:
                monkeypatch.setenv(R.ENV_GROUP, str(group)), monkeypatch.setenv(R.ENV_ROWS, str(rows))
                k = Together(dev, HID, INTER)
                k.open(), k.know(own)
                out, ms, host = None, [], []
                for i in range(6):
                    out = torch.zeros((T, HID), device=dev)
                    a, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    torch.cuda.synchronize()
                    a.record()
                    t0 = time.perf_counter()
                    k(out, x, own, where, lanes)
                    host.append((time.perf_counter() - t0) * 1e3)
                    e.record()
                    torch.cuda.synchronize()
                    ms.append(a.elapsed_time(e))
                k.settle()
                all_, wait = sorted(ms[1:])[2], sorted(host[1:])[2]
                plain, k.ext = k.ext, Marked(k.ext)
                k(torch.zeros((T, HID), device=dev), x, own, where, lanes)
                torch.cuda.synchronize()
                parts, k.ext = k.ext.ms(), plain
                k.settle(), k.close()
                called = {"reconstruct_had_batch": "Entpacken", "hgemm_ragged": "Produkte", "exl3_moe_rows": "Zeilen holen"}
                said = {v: parts.get(n_, (0, 0.0)) for n_, v in called.items()}
                rest = all_ - sum(t for _n, t in said.values())
                print(f"ZEIT {name}, Gruppe {group}, {rows} Zeilen: {all_:.2f} ms = {1e3 * all_ / WAVE:.0f} us je Experte ({1e3 * all_ / WAVE * 7680 / 1e6:.2f} s je Stueck von 20 Schichten), Host {wait:.1f} ms, Puffer "
                      f"{k.bytes / 2**20:.0f} MiB | " + ", ".join(f"{v} {1e3 * t / WAVE:.0f} us in {c} Aufrufen" for v, (c, t) in said.items()) + f", Rest {1e3 * rest / WAVE:.0f} us", flush=True)
                first = out if first is None else first
                sums[group, rows] = float((out - first).norm() / first.norm())
            assert all(v < 1e-2 for v in sums.values()) and bool(first.isfinite().all()) and float(first.norm()) > 0, sums
            lanes = x = out = first = None
        own = None
        torch.cuda.empty_cache()
