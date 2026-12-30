# SPDX-License-Identifier: Apache-2.0
"""Shared fakes of the v100lend-peer-1110 tests: a CUDA VMM driver that keeps the device's real invariants (a VA chunk is mapped at most once, an un-map names a mapped chunk, a
handle must live to be mapped, physical bytes = created and not yet released) plus a ``torch`` stand-in for ``kv_vmm_backing``. Not a test file."""

import threading
import types

G = 2 << 20          # the granule of the device (2 MiB)
MIB = 1 << 20


class _Res:
    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return self.name


SUCCESS, OOM, BAD = _Res("CUDA_SUCCESS"), _Res("CUDA_ERROR_OUT_OF_MEMORY"), _Res("CUDA_ERROR_INVALID_VALUE")


class _Enum:
    def __getattr__(self, k):
        return k


class _Prop:
    def __init__(self):
        self.type = None
        self.location = types.SimpleNamespace(type=None, id=None)


class FakeDriver:
    """The CUDA VMM calls the arena makes, with the invariants of the device. Results are tuples like cuda.bindings."""

    CUresult = types.SimpleNamespace(CUDA_SUCCESS=SUCCESS, CUDA_ERROR_OUT_OF_MEMORY=OOM)
    CUmemAllocationType = _Enum()
    CUmemLocationType = _Enum()
    CUmemAllocationGranularity_flags = _Enum()
    CUmemAccess_flags = _Enum()

    def CUmemAllocationProp(self):  # noqa: N802
        return _Prop()

    def CUmemAccessDesc(self):  # noqa: N802
        return types.SimpleNamespace(location=types.SimpleNamespace(type=None, id=None), flags=None)

    def __init__(self):
        self.va_next = 0x7F0000000000
        self.reserved = {}          # base -> size
        self.handles = {}           # id -> size (live)
        self.next_handle = 100
        self.maps = {}              # va -> (size, handle)
        self.memset = []            # (va, value, n)
        self.fail = {}              # call name -> remaining successful calls before it fails (BAD)
        self.oom_after_creates = None
        self.log = []                # (thread name, call) of every driver call
        self.creates = 0
        self.invalid_unmaps = self.invalid_maps = 0
        self.refuse = None                                    # (name, va, size, handle) -> the device says no to this one, every time

    def __getattribute__(self, name):
        attr = object.__getattribute__(self, name)
        if name.startswith("cuMem") and callable(attr):
            def logged(*a, **k):
                object.__getattribute__(self, "log").append((threading.current_thread().name, name))
                return attr(*a, **k)
            return logged
        return attr

    # failure injection: ``fail_on("cuMemMap", n)``: the n-th next call of that name (1-based) returns BAD
    def fail_on(self, name, nth):
        self.fail[name] = nth

    def _fails(self, name):
        n = self.fail.get(name)
        if n is None:
            return False
        if n == 1:
            del self.fail[name]
            return True
        self.fail[name] = n - 1
        return False

    def cuInit(self, flags):  # noqa: N802
        return (SUCCESS,)

    def cuMemGetAllocationGranularity(self, prop, flag):  # noqa: N802
        return (SUCCESS, G)

    def cuMemAddressReserve(self, size, align, addr, flags):  # noqa: N802
        base = self.va_next
        self.va_next += (size + (1 << 30)) // G * G
        self.reserved[base] = size
        return (SUCCESS, base)

    def cuMemAddressFree(self, base, size):  # noqa: N802
        assert self.reserved.pop(base) == size
        return (SUCCESS,)

    def cuMemCreate(self, size, prop, flags):  # noqa: N802
        if self.oom_after_creates is not None and self.creates >= self.oom_after_creates:
            return (OOM, 0)
        self.creates += 1
        self.next_handle += 1
        self.handles[self.next_handle] = size
        return (SUCCESS, self.next_handle)

    def cuMemMap(self, va, size, off, handle, flags):  # noqa: N802
        if self._fails("cuMemMap") or (self.refuse is not None and self.refuse("cuMemMap", va, size, handle)):
            return (BAD,)
        assert handle in self.handles, f"map of a dead handle {handle}"
        if self.maps.get(va) == (size, handle):               # the device answers an error code (a way back asks for what may still stand)
            self.invalid_maps += 1
            return (BAD,)
        for v, (z, _h) in self.maps.items():
            assert va + size <= v or v + z <= va, f"VA {va:#x}+{size} overlaps the mapping at {v:#x}+{z}"
        self.maps[va] = (size, handle)
        return (SUCCESS,)

    def _side_by_side(self, va, size):
        """The mappings that fill ``[va, va + size)`` without a hole and without a part of one; None = they do not (cuda.h: a range may hold several, never a part of one)."""
        got, at = [], va
        while at < va + size and at in self.maps:
            got.append(at)
            at += self.maps[at][0]
        return got if got and at == va + size else None

    def cuMemSetAccess(self, va, size, desc, count):  # noqa: N802
        if self._fails("cuMemSetAccess") or (self.refuse is not None and self.refuse("cuMemSetAccess", va, size, self.maps.get(va, (0, None))[1])):
            return (BAD,)
        assert self._side_by_side(va, size), f"access for [{va:#x}, +{size}): not all of it is mapped"
        return (SUCCESS,)

    def cuMemUnmap(self, va, size):  # noqa: N802
        if self._fails("cuMemUnmap"):
            return (BAD,)
        gone = self._side_by_side(va, size)
        if gone is None:                                      # the device answers an error code (the arena's rollback paths do this on purpose)
            self.invalid_unmaps += 1
            return (BAD,)
        for v in gone:
            del self.maps[v]
        return (SUCCESS,)

    def cuMemRelease(self, handle):  # noqa: N802
        self.handles.pop(handle)
        return (SUCCESS,)

    def cuMemsetD8(self, va, value, n):  # noqa: N802
        assert any(v <= va < v + z for v, (z, _h) in self.maps.items()), "memset of an un-mapped address"
        self.memset.append((va, value, n))
        return (SUCCESS,)

    # -- views the tests read
    def log_of(self, name):
        """The (thread, call) entries of one driver call name."""
        return [e for e in self.log if e[1] == name]

    def physical(self):
        return sum(self.handles.values())

    def mapped(self, va):
        """The handle that backs ``va`` (None = un-mapped)."""
        for v, (z, h) in self.maps.items():
            if v <= va < v + z:
                return h
        return None


class _NullCtx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_torch():
    return types.SimpleNamespace(cuda=types.SimpleNamespace(
        device=lambda *a, **k: _NullCtx(), synchronize=lambda *a, **k: None, empty_cache=lambda *a, **k: None,
        memory_reserved=lambda *a: 0, memory_allocated=lambda *a: 0, mem_get_info=lambda *a: (8 << 30, 16 << 30)))


