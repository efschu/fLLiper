"""pd-v100: the V100 stage's batched expert copies (formhp_pdv100_worker.BatchCopy, one cudaMemcpyBatchAsync a block).

Every boot of 3966f2b9c4 / d980a03d27 logged "batched expert copies: self-test failed (TypeError: _MemLoc.__init__() takes 1 positional
argument but 3 were given) -- one by one": a @dataclasses.dataclass decorator on the ctypes structure _MemLoc generated an __init__ without
fields, so the call's attribute record could never be built and the copies always went one by one. Pinned here on the CPU with a stand-in
for the runtime's cudaMemcpyBatchAsync: the location and attribute records carry their fields, and the call hands the runtime the runs,
the attribute (source order stream, host -> this device, prefer overlap) and the stream. Mutant: the decorator back -> the first two tests
fail with the TypeError of the device log.
"""

from __future__ import annotations

import ctypes

from flliper.srt import formhp_pdv100_worker as W


def test_the_location_record_takes_its_fields_by_position():
    loc = W._MemLoc(W.BatchCopy.LOC_HOST, 0)
    assert (loc.type, loc.id) == (2, 0)
    dev = W._MemLoc(W.BatchCopy.LOC_DEVICE, 3)
    assert (dev.type, dev.id) == (1, 3)
    attr = W._MemcpyAttr(W.BatchCopy.SRC_ORDER_STREAM, loc, dev, W.BatchCopy.FLAG_OVERLAP)
    assert attr.srcAccessOrder == 1 and attr.flags == 1
    assert (attr.srcLocHint.type, attr.srcLocHint.id, attr.dstLocHint.type, attr.dstLocHint.id) == (2, 0, 1, 3)
    assert ctypes.sizeof(W._MemcpyAttr) == 4 + 8 + 8 + 4      # the 12.8 runtime's cudaMemcpyAttributes layout


def test_the_call_hands_the_runtime_the_runs_the_attribute_and_the_stream():
    seen = {}

    def fake(d, s_, z, n, attr_p, idx, n_attr, fail_p, stream):
        a = attr_p._obj
        seen.update(n=int(n), dst=[d[i] for i in range(n)], src=[s_[i] for i in range(n)], size=[z[i] for i in range(n)],
                    order=a.srcAccessOrder, src_loc=(a.srcLocHint.type, a.srcLocHint.id), dst_loc=(a.dstLocHint.type, a.dstLocHint.id),
                    flags=a.flags, n_attr=int(n_attr), idx0=idx[0], stream=stream.value)
        return 0

    bc = W.BatchCopy.__new__(W.BatchCopy)
    bc.fn, bc.ok, bc.dev, bc.why, bc.log = fake, True, 2, "test", (lambda _m: None)
    assert bc([0x1000, 0x2000], [0x9000, 0xA000], [64, 128], 0x77) is True
    assert seen == dict(n=2, dst=[0x1000, 0x2000], src=[0x9000, 0xA000], size=[64, 128], order=1, src_loc=(2, 0), dst_loc=(1, 2),
                        flags=1, n_attr=1, idx0=0, stream=0x77)


def test_a_refused_call_turns_the_batch_off_by_name():
    lines = []

    def refuse(*_a):
        return 1

    bc = W.BatchCopy.__new__(W.BatchCopy)
    bc.fn, bc.ok, bc.dev, bc.why, bc.log = refuse, True, 0, "test", lines.append
    assert bc([0x1000], [0x9000], [64], 0) is False
    assert bc.ok is False and "refused (cudaError 1" in bc.why and lines and "one by one from now on" in lines[0]
    assert bc([0x1000], [0x9000], [64], 0) is False                # off for good
