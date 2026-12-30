# SPDX-License-Identifier: Apache-2.0
"""What a stage of DeepSeek-V4.1 allocates on a card, found out without one: the real code at the checkpoint's own sizes on tensors that have a device, a shape and a type but no bytes (``torch``'s FakeTensorMode). The
kernels' Python sides run as they are, with every buffer they make; only the launches do nothing. PyTorch's MemTracker (torch.distributed._tools, BSD) says when a storage comes and when it goes.

:func:`segments` = torch's caching allocator over such a list, for one pool in a room of so many bytes: what does not fit there does not fit on the card."""
import contextlib
import types

import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode
from torch.distributed._tools.mem_tracker import MemTracker, _UpdateType

from flliper.srt import formhp_pd_exl3 as EX
from flliper.srt import formhp_pd_supply as S
from flliper.srt.expfmt.kernel_impl import exl3_cuda as G
from flliper.srt.expfmt.kernel_impl import exl3_recon as R
from flliper.srt.expfmt.kernel_impl import exl3_sm70
from flliper.srt.models import deepseek_v41 as D
from flliper.srt.models import deepseek_v41_index as index
from flliper.srt.models import deepseek_v41_kernels as K
from flliper.srt.models import deepseek_v41_prompt_attn as attn
from flliper.srt.models import deepseek_v41_stage as ST
from flliper.srt.models import deepseek_v41_streams as streams

CARD, MIB, EXPERTS = torch.device("cuda:0"), 1 << 20, 56
#: DeepSeek-V4.1-Flash's config.json
CFG = D.V41Config(hidden=5120, inter=2304, layers=40, heads=64, head_dim=512, rope_dim=64, groups=8, window=128, ratios=(0, 0) + (2,) * 18 + (1,) * 20, kv_sources=(2, 8, 14, 20),
                  index_sources=(2, 8, 14, 20, 24, 28, 32, 36), index_heads=32, index_dim=128, index_topk=512, candidate_layer=20, candidate_blocks=2048, candidate_size=8, rope_theta=10000.0, compress_theta=160000.0,
                  yarn={"original_max_position_embeddings": 65536, "beta_fast": 32, "beta_slow": 1, "factor": 16.0}, experts=384, top_k=6, route_scale=1.5, limit=10.0, eps=1e-20, hc=4, hc_iters=20, hc_eps=1e-6,
                  engram_layers=(1, 14), engram={}, vocab=129280, max_positions=1048576)


def names():
    """The dense tensors of its blocks as :meth:`Dense.names` has them."""
    half, brain, full, out = torch.float16, torch.bfloat16, torch.float32, {}
    for l in range(CFG.layers):
        a, f, p = f"layers.{l}.attn.", f"layers.{l}.ffn.", f"layers.{l}."
        packed = {a + "wq_a": (5120, 1280, 80), a + "wq_b": (1280, 32768, 80), a + "wkv": (5120, 512, 80), a + "wo_b": (8192, 5120, 80), **{f"{a}wo_a.slice.{g}": (4096, 1024, 80) for g in range(8)},
                  f + "shared_experts.w1": (5120, 2304, 80), f + "shared_experts.w2": (2304, 5120, 80), f + "shared_experts.w3": (5120, 2304, 80)}
        plain = {a + "attn_sink": ((64,), full), a + "kv_norm.weight": ((512,), brain), a + "q_norm.weight": ((1280,), brain), p + "attn_norm.weight": ((5120,), brain), p + "ffn_norm.weight": ((5120,), brain),
                 f + "gate.weight": ((384, 5120), half), f + "gate.bias": ((384,), half),
                 **{f"{p}hc_{s}_{n}": (k, full) for s in ("attn", "ffn") for n, k in (("fn", (24, 20480)), ("base", (24,)), ("scale", (3,)))}}
        if l in CFG.kv_sources:
            plain.update({a + "compressor.wkv.weight": ((512, 5120), half), a + "compressor.norm.weight": ((512,), brain), a + "indexer.wk.weight": ((128, 512), half), a + "indexer.k_norm.weight": ((128,), brain)})
            if CFG.ratios[l] > 1:
                plain[a + "compressor.wgate.weight"] = ((512, 5120), half)
        if l in CFG.index_sources:
            packed[a + "indexer.wq_b"], plain[a + "indexer.weights_proj.weight"] = (1280, 4096, 96), ((32, 5120), half)
        if l in CFG.engram_layers:
            plain.update({p + "engram.wkv.weight": ((25600, 6144), half), p + "engram.q_weight": ((4, 5120), brain), p + "engram.k_weight": ((4, 5120), brain)})
        for n, (k, m, w) in packed.items():
            plain.update({n + ".trellis": ((k // 16, m // 16, w), torch.int16), n + ".suh": ((k,), half), n + ".svh": ((m,), half)})
        out.update((n, {"file": "", "dtype": t, "shape": s, "bytes": int(torch.Size(s).numel()) * t.itemsize, "at": 0}) for n, (s, t) in plain.items())
    return out


class Ext:
    """exllamav3_ext, and the V100's: every launch by its name, and nothing happens."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *a, **k: None

    @staticmethod
    def hc_mix_num_chunks(_rows, row_len):
        return -(-row_len // 4096)


class Sm70(exl3_sm70.Ext):
    """A V100's module: its Python sides are its own."""

    def __init__(self):
        pass

    def _go(self, *_a, **_k):
        return None

    hc_mix_num_chunks = staticmethod(Ext.hc_mix_num_chunks)


class Launch:
    """A function of a library that does nothing, and says that all is well."""
    argtypes = restype = None

    def __call__(self, *_a):
        return 0


class Event:
    def __init__(self, *_a, **_k): ...

    def record(self, *_a): ...

    synchronize = wait = record

    def query(self):
        return True


class Trace(MemTracker):
    """[(which storage, bytes; 0 = it is gone)] of everything that comes onto the card inside, in its order."""

    def __init__(self):
        super().__init__()
        self.log = []

    def _update_snap(self, u_type, winfo, **k):
        super()._update_snap(u_type, winfo, **k)
        if winfo.device.type == "cuda" and u_type in (_UpdateType.ADD, _UpdateType.DEL):
            self.log.append((id(winfo), winfo.mem_consumed if u_type == _UpdateType.ADD else 0, winfo))        # (the last one keeps its number from being given again)

    def theirs(self, *tensors):
        """What stands there and belongs to somebody else: it is not counted, nor what looks at it."""
        n = len(self.log)
        self.track_external(*tensors)
        del self.log[n:]


def live(log):
    """(the most bytes at once, how many of the list's entries had been when they stood)."""
    have, now, most, at = {}, 0, 0, 0
    for i, (k, n, _w) in enumerate(log):
        if n:
            have[k] = n
            now += n
        else:
            now -= have.pop(k, 0)
        if now > most:
            most, at = now, i
    return most, at


class Full(Exception):
    pass


def segments(log, room, primed=False):
    """torch's caching allocator (c10/cuda/CUDACachingAllocator.cpp) over ``log``, one stream, one pool whose segments lie in ``room`` bytes, lowest first and never given back: small tensors in segments of 2 MiB, 32
    MiB of them beside the room (``formhp_pd_room.SMALL``), those below 10 MiB in segments of 20, larger ones in one of their own (whole 2 MiB); of the free blocks that are large enough the smallest, what is left of
    it by 1 MiB and more a free block again, free neighbours joined. ``primed`` = the room has been one tensor before, so it is one segment. -> bytes of the room in segments; raises :class:`Full`."""
    blocks, at, where = [], 0, {}                            # [segment, offset, size, free]
    if primed:
        blocks.append([0, 0, room, True])
        at = room
    small, small_at = [], 0

    def give(pool, k, n, least):
        fit = min((b for b in pool if b[3] and b[2] >= n), key=lambda b: (b[2], b[0], b[1]), default=None)
        if fit is None:
            return False
        rest = fit[2] - n
        if rest > least or least == 512 and rest >= 512:
            pool.insert(pool.index(fit) + 1, [fit[0], fit[1] + n, rest, True])
            fit[2] = n
        fit[3], where[k] = False, (pool, fit)
        return True

    for k, n, _w in log:
        if not n:
            if k not in where:
                continue
            pool, b = where.pop(k)
            b[3], i = True, pool.index(b)
            for j in (i + 1, i - 1):
                if 0 <= j < len(pool) and pool[j][3] and pool[j][0] == b[0]:
                    lo, hi = sorted((pool.index(b), pool.index(pool[j])))
                    pool[lo][2] += pool[hi][2]
                    b = pool[lo]
                    del pool[hi]
            continue
        n = -(-n // 512) * 512
        if n <= MIB:
            if not give(small, k, n, 512):
                small.append([small_at, 0, 2 * MIB, True])
                small_at += 1
                assert give(small, k, n, 512)
            continue
        if not give(blocks, k, n, MIB):
            size = 20 * MIB if n < 10 * MIB else -(-n // (2 * MIB)) * 2 * MIB
            if at + size > room:
                raise Full(f"{n / MIB:.0f} MiB asked, {at / MIB:.0f} of {room / MIB:.0f} are in segments, {sum(b[2] for b in blocks if b[3]) / MIB:.0f} of these free, the largest {max((b[2] for b in blocks if b[3]), default=0) / MIB:.0f}")
            blocks.append([len(blocks) + 1000 * at, 0, size, True])
            at += size
            assert give(blocks, k, n, MIB)
    return at


@contextlib.contextmanager
def card(monkeypatch, v100=False, small=True):
    """A card of tensors without bytes. -> its stage and dense weights. ``small`` = it has the launches that take the streams as they lie, in fp16 (``deepseek_v41_streams``); else they go through fp32."""
    ext = Sm70() if v100 else Ext()
    here = types.SimpleNamespace(cuda_stream=0, wait_event=lambda *_a: None, synchronize=lambda: None, record_event=lambda *_a: Event())
    for name, v in (("current_stream", lambda *_a: here), ("current_device", lambda: 0), ("Event", Event), ("device", lambda *_a: contextlib.nullcontext()), ("is_current_stream_capturing", lambda: False)):
        monkeypatch.setattr(torch.cuda, name, v)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *_a: (7, 0) if v100 else (8, 6))
    monkeypatch.setattr(FakeTensor, "data_ptr", lambda self: 0, raising=False)
    monkeypatch.setattr(FakeTensor, "tolist", lambda self: [card.lanes] * int(self.numel()), raising=False)                 # (the host counts lanes: every expert has as many)
    monkeypatch.setattr(G, "ext", lambda: ext), monkeypatch.setattr(G, "kind_words", lambda *_a: (True, 0, 0, 10.0)), monkeypatch.setattr(K, "_HYPER", K.Hyper(ext))
    monkeypatch.setattr(R, "gated_pin", lambda make, shape, dtype=None, **_k: make(shape, dtype=dtype)), monkeypatch.setattr(R, "settle", lambda wait=True: R._CHECKS.clear()), monkeypatch.setattr(R, "_BUF", {})
    monkeypatch.setattr(attn, "_LIB", {"cuda": lambda *_a: 0, "sm70": lambda *_a: 0}), monkeypatch.setattr(attn, "_right", lambda _d: True)
    launches = types.SimpleNamespace(formhp_ds41_streams_read=Launch(), formhp_ds41_streams_write=Launch())
    monkeypatch.setattr(streams, "_CARDS", {0: streams.Streams(launches) if small else None})
    launch = type("Launch", (), {"__getitem__": lambda self, _grid: lambda *_a, **_k: None})()
    monkeypatch.setattr(index, "_KERNELS", types.SimpleNamespace(every=launch, among=launch))
    dense = ST.Dense(CFG, "", back=8)
    dense._names = names()
    monkeypatch.setattr(dense, "_read", lambda _jobs, total: torch.empty(total, dtype=torch.uint8))
    monkeypatch.setattr(D, "_LUT", {})
    with FakeTensorMode():
        dense.ready(CARD)
        yield types.SimpleNamespace(dense=dense, stage=ST.Stage(CFG, dense=dense), v100=v100)


card.lanes = 0


class Store:
    """So many experts a block, ``own`` of them on the card. (Not 384: what a call of the kernel takes goes by its rows, and these have all the lanes.)"""

    def __init__(self, own=24):
        self.n, self.ring = own, self._block(192)
        self.mine = self._block(own)

    @staticmethod
    def _block(n):
        return types.SimpleNamespace(num_experts=n, k13=2.5, k2=2.5)

    def sources(self, _b):
        return [S.Source(S.OWN, (e,)) if e < self.n else S.Source(S.RAM, (e,)) for e in range(EXPERTS)]

    def own(self, _b):
        return self.mine

    def ahead(self, _coming): ...

    def bring(self, _wave, _after):
        return None


def supply():
    """The real one over a store whose experts are nowhere, with the real joint kernel."""
    store, kernel = Store(), EX.Together(CARD, CFG.hidden, CFG.inter)
    for b in (store.ring, store.mine):
        kernel.tables[id(b)] = tuple(torch.empty(b.num_experts, dtype=torch.int64, device=CARD) for _ in range(9))
    s = S.Supply(store, kernel, lambda _b: EXPERTS, 192, 32)
    s.clock.card = None
    return s, kernel

