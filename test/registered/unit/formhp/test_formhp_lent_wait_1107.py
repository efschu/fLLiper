"""S-E1 step 3 / s-e3 C.15 (variant B, the decision 8.2b): the put kernels' LENT landing wait, the REAL kernel body compiled for the
host (formhp_host_sim.h, one block of N threads) over mapped-style words:

  * off (lent_code 0): nothing is read, nothing waits;
  * a lookup on a LENT expert waits until land_gen[layer, e] == ret_gen_open, then the block goes on; lookups of other tiers never wait;
  * a spin past its bound is a GIVE-UP (counted, named by the host), never a hang; a LENT lookup with no open list (ret_gen_open 0) is a give-up too (never a silent drop);
  * the numbers: lent lookups seen, lookups that spun, spin ns, give-ups, the longest spin.
"""

from __future__ import annotations

import ctypes
import subprocess
import threading
import time

import pytest

torch = pytest.importorskip("torch")

from flliper.srt.layers.moe import formhp_graph_ops as ops  # noqa: E402

try:
    from flliper.test.ci.ci_register import register_cpu_ci

    register_cpu_ci(est_time=120, suite="base-a-test-cpu")
except Exception:  # noqa: BLE001
    pass

vp, i32, u32, u64 = ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32, ctypes.c_uint64


class LentCfg(ctypes.Structure):
    _fields_ = [("land_gen", u64), ("ret_gen_open", u64), ("stats", u64), ("spin_max_ns", u64), ("lent_code", u32), ("experts", u32), ("pad_", u32 * 2)]


@pytest.fixture(scope="module")
def xsim(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("xsim_lent") / "libformhp_xchg_sim.so")
    r = subprocess.run(["make", "-C", ops.CSRC_DIR, f"SIM_SO={out}", out], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    lib = ctypes.CDLL(out)
    lib.formhp_sim_lent_config.argtypes = [ctypes.POINTER(LentCfg)]
    lib.formhp_sim_lent_config.restype = ctypes.c_int
    lib.formhp_sim_lent_wait.argtypes = [vp, u32, vp, u32, i32, i32]
    lib.formhp_sim_lent_abi.argtypes = [ctypes.POINTER(u64), ctypes.c_int]
    buf = (u64 * 2)()
    assert lib.formhp_sim_lent_abi(buf, 2) == 2 and tuple(buf) == (ctypes.sizeof(LentCfg), LentCfg.lent_code.offset)
    return lib


E, LAYERS, LENT = 16, 3, 4


class World:
    def __init__(self, xsim, lent_code=LENT, spin_max_ns=0):
        self.x = xsim
        self.land = torch.zeros(LAYERS * E, dtype=torch.int32)
        self.rgo = torch.zeros(16, dtype=torch.int32)
        self.stats = torch.zeros(5, dtype=torch.int64)
        self.tier = torch.zeros(E, dtype=torch.uint8)
        self.tier[3], self.tier[5] = LENT, LENT
        self.tier[7] = 1
        self.cfg = LentCfg(self.land.data_ptr(), self.rgo.data_ptr(), self.stats.data_ptr(), spin_max_ns, lent_code, E, (u32 * 2)(0, 0))
        assert xsim.formhp_sim_lent_config(ctypes.byref(self.cfg)) == 0

    def wait(self, ids, layer=1, threads=7):
        t = torch.tensor(ids, dtype=torch.int32)
        t0 = time.perf_counter()
        self.x.formhp_sim_lent_wait(t.data_ptr(), len(ids), self.tier.data_ptr(), E, layer, threads)
        return time.perf_counter() - t0

    def s(self):
        return [int(v) for v in self.stats]


def test_off_nothing_waits_and_nothing_is_counted(xsim):
    w = World(xsim, lent_code=0)
    w.rgo[0] = 9                                      # even with a list open and nothing landed: off = no wait
    assert w.wait([3, 5, 1]) < 0.5 and w.s() == [0, 0, 0, 0, 0]


def test_other_tiers_never_wait_and_landed_lookups_do_not_spin(xsim):
    w = World(xsim)
    w.rgo[0] = 9
    w.land[1 * E + 3] = 9
    assert w.wait([1, 2, 7, 3]) < 0.5                 # ids 1, 2, 7 are not LENT; 3 already landed in generation 9
    st = w.s()
    assert st[0] == 1 and st[1] == 0 and st[3] == 0   # one LENT lookup seen, no spin, no give-up


def test_a_lent_lookup_waits_for_its_landing_and_the_block_goes_on_when_it_lands(xsim):
    w = World(xsim, spin_max_ns=2_000_000_000)
    w.rgo[0] = 9
    w.land[1 * E + 3] = 8                             # an OLDER return's generation: not landed for list 9

    def land_later():
        time.sleep(0.05)
        w.land[1 * E + 3] = 9
    th = threading.Thread(target=land_later)
    th.start()
    dt = w.wait([3, 3, 1], layer=1)
    th.join()
    st = w.s()
    assert dt >= 0.04 and st[0] == 2 and st[1] >= 1 and st[3] == 0 and st[4] >= 40_000_000, (dt, st)    # the two threads that read id 3 spun ~50 ms
    assert st[2] >= st[4]


def test_the_layer_index_picks_the_right_row_of_land_gen(xsim):
    w = World(xsim, spin_max_ns=30_000_000)
    w.rgo[0] = 5
    w.land[2 * E + 5] = 5                             # landed for layer 2 only
    assert w.wait([5], layer=2) < 0.02 and w.s()[3] == 0
    assert w.wait([5], layer=0) >= 0.025 and w.s()[3] == 1      # layer 0's row is not landed: a give-up after the bound


def test_a_spin_past_the_bound_is_a_counted_give_up_never_a_hang(xsim):
    w = World(xsim, spin_max_ns=20_000_000)
    w.rgo[0] = 7
    dt = w.wait([3, 5], layer=0, threads=2)
    st = w.s()
    assert 0.018 <= dt < 2.0 and st[0] == 2 and st[1] == 2 and st[3] == 2 and st[4] >= 20_000_000, (dt, st)


def test_a_lent_lookup_with_no_open_return_list_is_a_give_up_not_a_silent_drop(xsim):
    w = World(xsim)
    assert int(w.rgo[0]) == 0
    assert w.wait([3]) < 0.5
    assert w.s() == [1, 0, 0, 1, 0]                   # seen, no spin (nothing will land), one give-up: the host names it


def test_the_effect_line_books_the_deltas_and_names_a_giveup_a_defect(caplog):
    import logging

    from flliper.srt.speculative import formhp_decodeown as fdo

    fdo.reset_for_tests()
    stats = torch.zeros(5, dtype=torch.int64)
    ended = []
    ls = fdo.LentSpin(stats.data_ptr(), every=0.0, on_giveup=ended.append)
    stats[:] = torch.tensor([40, 6, 3_000_000, 0, 900_000])
    with caplog.at_level(logging.INFO, logger=fdo.logger.name):
        line = ls.report()
    assert line is not None and "spun_lookups=6" in line and "spin_us_mean=500.0" in line and "spin_us_max=900.0" in line and ended == []
    assert fdo.snapshot()["counts"].get("lent_lookups") == 40 and fdo.snapshot()["counts"].get("lent_spun") == 6
    stats[3] = 2
    with caplog.at_level(logging.ERROR, logger=fdo.logger.name):
        ls.report()
    assert ended == [2] and any("DEFECT lent_giveup n=2" in r.getMessage() for r in caplog.messages and caplog.records)


def test_lent_decode_configure_hands_the_words_to_the_kernel_config(xsim):
    from flliper.srt.speculative import formhp_decodeown as fdo

    class Lib:
        def formhp_xchg_lent_config(self, ref):
            self.cfg = ref._obj
            return 0

    lib = Lib()
    cfg = fdo.lent_decode_configure(lib, land_gen=8, ret_gen_open=16, stats=24, lent_code=6, experts=256, spin_max_ns=1000)
    assert lib.cfg is cfg and (cfg.land_gen, cfg.ret_gen_open, cfg.stats, cfg.lent_code, cfg.experts, cfg.spin_max_ns) == (8, 16, 24, 6, 256, 1000)
    assert ctypes.sizeof(fdo.LentCfgC) == ctypes.sizeof(LentCfg)
