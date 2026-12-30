"""Boot 230v5d (06.11.): host_window_descriptor in production PUSH mode -- the host's inbox is a barlink DirectedRegion in the 5090's
VRAM; it must be held AS the V100 and handed over as host_window kind "bar1". CPU check (no GPU): fake region + fake holder; then
the V100 peer's own validate_handshake must accept a handshake with that host window (golden r3 with the window swapped in).
Run in the NF image: PYTHONPATH=<tree>/python python tools/v100/v100_inbox_region_check.py <tree>"""
import json, sys, types, importlib.util
tree = sys.argv[1]
from flliper.srt.layers.moe import formhp_v100_host as vh
from flliper.srt.distributed.device_communicators import barlink_bar1 as bb

calls = []
class FakeHolder:
    def hold(self, fd, bdf):
        calls.append(("hold", fd, bdf)); return 7, [bb.SgEntry(0x3000_0000_00 + 0x1600000, 1 << 30)], 1 << 30
    def release(self, h): calls.append(("release", h))
bb.Holder = FakeHolder
bb.bar1_window = lambda bdf: types.SimpleNamespace(base=0x3000_0000_00, size=32 << 30)
orig_prefix = bb.bar1_contiguous_prefix
bb.bar1_contiguous_prefix = lambda sg, win: (sg[0].dma_address, sg[0].length, 1)
vh._region_host_bdf = lambda reg: "0000:15:00.0"
golden = json.load(open(f"{tree}/tools/v100/golden/" + [f for f in __import__("os").listdir(f"{tree}/tools/v100/golden") if "r3" in f][0]))
need = int(golden["geometry"]["window_bytes"])
reg = types.SimpleNamespace(own=(0x7000, 99, need + 4096), dmabuf_fd=42, device=types.SimpleNamespace(index=0), cuda=None)
own = types.SimpleNamespace(bar1=reg)
ex = types.SimpleNamespace(transport=types.SimpleNamespace(own=own), geometry=types.SimpleNamespace(window_bytes=need, host_rank=0))
d = vh.host_window_descriptor(ex, "/dev/shm/x", v100_bdf="0000:14:00.0")
assert d == {"kind": "bar1", "bdf": "0000:15:00.0", "bar1_offset": 0x1600000, "size": need}, d
assert calls[0] == ("hold", 42, "0000:14:00.0"), calls
assert len(vh._HOST_REGION_HOLDS) == 1
try:
    vh.host_window_descriptor(ex, "/dev/shm/x", v100_bdf=None); raise SystemExit("no bdf must refuse")
except vh.V100JoinError as e:
    assert "bdf" in str(e)
print("descriptor OK:", d)
golden["host_window"] = d
json.dump(golden, open("/tmp/hs_bar1.json", "w"))
print("HANDSHAKE-WRITTEN /tmp/hs_bar1.json")
