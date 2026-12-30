"""formhp unit tests. The CHUNK-FIT plan line is the hard line here (formhp-outtrace-1101, see the fixture). (The placement generation hold
of formhp-determ-1101 is removed.)"""
import os
import sys

# test-leaks-1103 F4: triton's jit DECORATES differently depending on TRITON_INTERPRET AT THE FIRST IMPORT of the decorated
# module -- whoever imports the QSA kernels first decides for the whole process. These unit dirs are CPU-only and run every
# kernel through the interpreter (test_formhp_kvstream_1102.py sets the same value), so set it here, before any test module
# is imported: the decoration is then the same in every collection order.
os.environ.setdefault("TRITON_INTERPRET", "1")

# Several "cards" in one process: every partner of a test loads its own copy of the simulated kernels, so that what a kernel keeps is its own.
# g++ gives the statics of a template or of an inline function ONE address for all copies in a process (GNU_UNIQUE): two partners counting at the
# same time wrote each other's words, and one count never ended. make takes SIM_DEFS from here (a test's own on the command line wins).
os.environ.setdefault("SIM_DEFS", "-fno-gnu-unique")

import pytest


#: modules whose scenarios run under BOTH width rules (p2wide-1103 review: the default of the line is "the deadline does not cap the width" =
#: FLLIPER_FORMHP_DEADLINE_CAPS_WIDTH=0; the capping rules stay as the A/B reference =1). The pdconc / deadline / curve / paket2 integration suites.
_BOTH_WIDTH_RULES = (
    "test_formhp_pdconc_", "test_formhp_pdconcfix_", "test_formhp_deadline_dump_", "test_formhp_pdcurve_", "test_formhp_paket2_1103",
    "test_formhp_k4_deadline_", "test_formhp_k5_deadline_line_", "test_formhp_k4_pdtail_", "test_feature_effect_lines_",
)


#: formhp-v100vramask-1110: the PF2b planner plans a V100 STAGE only on a MEASURED free figure (formhp_pf2b_stages.rates: the gate's planning-event
#: reading, else the household's last one) -- the static seeds (3258 / 10475 MiB) are gone, a V100 without a figure is no stage candidate. The planner suites that reason about plans
#: WITH V100 stages ask for this fixture EXPLICITLY (``pytestmark = pytest.mark.usefixtures("v100_measured")``, findable by grep): a measured figure stands in for the seat's answer
#: (the old seed values, now TEST DATA). test_formhp_v100_vramask_1110 tests the real path, including the case without a figure.
_V100_MEASURED_FREE = {"v100a": (3258.0, "nvml"), "v100b": (10475.0, "nvml")}


@pytest.fixture
def v100_measured(monkeypatch):
    from flliper.srt import formhp_pf2b_stages as _S

    monkeypatch.setattr(_S, "_v100_free", lambda card: _V100_MEASURED_FREE.get(card))
    yield _V100_MEASURED_FREE


@pytest.fixture
def card_free(monkeypatch):
    """The distributor asks the CARD before it books a hold or opens a scope (formhp-verein-1111, 11.11.: ``formhp_vram_mapper.frei``; unreadable =
    refused by name). The test box has none, and every test that books something on a hand-built ledger died of ScopeUnreadableError before its first
    check. Here the reading answers from the test's own memory (``FakeMem`` of test_formhp_vramledger_1029, the one built last), 20 GiB without one.
    Asked for EXPLICITLY (``pytestmark = pytest.mark.usefixtures("card_free")``); what an unreadable card does stays test_formhp_verein_1111's."""
    from flliper.srt import formhp_vram_mapper as _vm

    def frei(*_a, **_k):
        mem = getattr(sys.modules.get("test_formhp_vramledger_1029"), "FakeMem", None)
        last = getattr(mem, "LAST", None)
        return float(last.free) if last is not None else 20480.0

    monkeypatch.setattr(_vm, "frei", frei)
    yield frei


def pytest_generate_tests(metafunc):
    if "_formhp_caps_width" in metafunc.fixturenames and metafunc.module.__name__.rsplit(".", 1)[-1].startswith(_BOTH_WIDTH_RULES):
        # a scenario that pins a CAPPING rule says so with ``@pytest.mark.caps_width_only`` (it then runs under =1 only)
        marks = {m.name for m in metafunc.definition.iter_markers()}
        vals = ["1"] if "caps_width_only" in marks else ["1", "0"]
        metafunc.parametrize("_formhp_caps_width", vals, indirect=True, ids=[f"capw{v}" for v in vals])


def pytest_configure(config):
    config.addinivalue_line("markers", "caps_width_only: the scenario pins a rule that only exists with FLLIPER_FORMHP_DEADLINE_CAPS_WIDTH=1 (the A/B reference)")


class _LoopbackForUnix:
    """The ``socket`` module for formhp_peerwake where unix sockets may not be made: the same stream sockets over 127.0.0.1, an address is a name in ``ports``."""

    def __init__(self):
        import socket

        self._real, self.ports, me = socket, {}, self

        class Sock(socket.socket):
            def __init__(self, *_a):
                super().__init__(socket.AF_INET, socket.SOCK_STREAM)

            def bind(self, name):
                super().bind(("127.0.0.1", 0))
                me.ports[name] = self.getsockname()[1]

            def connect(self, name):
                if name not in me.ports:
                    raise ConnectionRefusedError(111, "nobody listens")
                self.setblocking(True)
                super().connect(("127.0.0.1", me.ports[name]))
                self.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.setblocking(False)

            def close(self):
                for n in [n for n, p in me.ports.items() if p == self.__dict__.get("_port")]:
                    me.ports.pop(n)
                super().close()

            def listen(self, n):
                self._port = self.getsockname()[1]
                super().listen(n)

        self.socket = Sock

    def socketpair(self):
        ls = self._real.socket(self._real.AF_INET, self._real.SOCK_STREAM)
        ls.bind(("127.0.0.1", 0))
        ls.listen(1)
        a = self._real.create_connection(ls.getsockname())
        b, _ = ls.accept()
        ls.close()
        return a, b

    def __getattr__(self, name):
        return getattr(self._real, name)


def _unix_sockets_allowed():
    """May this process make a unix socket and bind an abstract address? (The docker profile of the test box says no; asked once.)"""
    import socket

    got = _unix_sockets_allowed.__dict__.get("got")
    if got is None:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.bind(b"\0flliper-test-%d" % os.getpid())
            got = True
        except OSError:
            got = False
        _unix_sockets_allowed.got = got
    return got


@pytest.fixture(autouse=True)
def _peerwake_sockets(monkeypatch):
    """qwen-1224: the partner cards' wake (formhp_peerwake) talks over unix sockets, which the test box's containers may not make: every test of it was red there, on each side of each comparison, and
    nobody saw what it had to say. Where they are denied it talks over the loopback."""
    mods = [m for n, m in list(sys.modules.items()) if n.rsplit(".", 1)[-1].startswith("formhp_peerwake") and hasattr(m, "peer_addr")]   # (one test file loads it by its path)
    if mods and not _unix_sockets_allowed():
        for m in mods:
            monkeypatch.setattr(m, "socket", _LoopbackForUnix())
    yield


@pytest.fixture
def _formhp_caps_width(request):
    return getattr(request, "param", "1")


@pytest.fixture(autouse=True)
def _formhp_test_defaults(monkeypatch, _formhp_caps_width, request):
    # p2wide-1103 (Plan v4 / the rule 03.11., Basalt 1:1): the decode deadline no longer caps the chunk width on the line (default 0). The existing
    # scenarios (d74c0e751 .. 02c0974cf: deadline / efficiency / tail / reserve-fit widths) pin the CAPPING rules, which stay as the A/B reference
    # (=1); the integration suites in _BOTH_WIDTH_RULES run under BOTH values, the other suites under =1 (they do not touch the width rule).
    monkeypatch.setenv("FLLIPER_FORMHP_DEADLINE_CAPS_WIDTH", _formhp_caps_width)
    # formhp-outtrace-1101: CHUNK-FIT plans to the 1-GB corridor line in production (FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB=1024);
    # the existing scenarios reproduce boot decisions taken at the hard line (400) and keep it -- test_formhp_outtrace_1101 sets
    # the production line itself
    monkeypatch.setenv("FLLIPER_FORMHP_CHUNK_PLAN_LINE_MIB", "400")
    # formhp-prefill-first-1104 (plan v8 P-0): production is prefill-first (FLLIPER_FORMHP_PREFILL_FIRST default ON =
    # the pdconc line off, like FLLIPER_FORMHP_PDCONC=0). The existing pdconc / deadline / lane / side / curve scenarios pin the Basalt line,
    # which stays as the A/B reference (=0); test_formhp_prefill_first_1104 removes the variable and tests the production default.
    # formhp-pd-1228: so do the suites of the pipeline and of the models that have one: beside a decode no prompt goes through all cards (formhp_pd_tools.level).
    if not request.module.__name__.rsplit(".", 1)[-1].startswith(("test_formhp_pd_", "test_deepseek_v41_", "test_formhp_ml5_home", "test_formhp_ml5_line", "test_formhp_ml5_stage")):
        monkeypatch.setenv("FLLIPER_FORMHP_PREFILL_FIRST", "0")
    # formhp-placer-1113 ZP6B5x (14.11.): production plans the decode's pairs from the PLACER'S Soll (FLLIPER_FORMHP_PLACER_DECIDES default ON); the existing planner suites pin the old LFU candidate source (=0, the bisect form);
    # test_formhp_placer_decide_1114 deletes the variable and runs the production default
    monkeypatch.setenv("FLLIPER_FORMHP_PLACER_DECIDES", "0")
    # formhp-pf2b-runner-1108 REAL_RUNNER: production books the PF2b stage regions in the plan's posts and the host's post-pool reserve
    # (FLLIPER_FORMHP_PF2B_REGIONS_BOOK default ON); the existing plan / ledger scenarios pin boots from before PF2b and keep it off --
    # test_formhp_pf2b_book_regions_1109 removes the variable and tests the production booking
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_REGIONS_BOOK", "0")
    # formhp-pf2b-measureseed-1125 (189): the unit tests price a boot from ITS blocks ("nothing measured" is a state they pin); the seed has its own test
    monkeypatch.setenv("FLLIPER_FORMHP_PF2B_MEASURE_SEED", "0")
    # formhp-bootwindow-1125 (191b): production bakes the BOOT's in-round deadline (180 s) into a peer's captured wait kernels; the peer graph
    # scenarios pin the deadline they construct with (a sub-second device deadline that must fire) -- 0 = the serving deadline, as before.
    # test_formhp_boot_window_1125 removes the variable and tests the production figure.
    monkeypatch.setenv("FLLIPER_FORMHP_PEER_INROUND_DEADLINE_S", "0")
    # formhp-dcgate-1109: production runs the device collect on a prefill pass of >= FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS rows (641, the measured
    # break-even); the existing devcollect / xwin-credit scenarios drive 8-64 row passes through it and pin the device path itself -- they run
    # with the gate open (0). test_formhp_dcgate_1109 sets the threshold itself.
    monkeypatch.setenv("FLLIPER_FORMHP_SE5_DEVCOLLECT_MIN_ROWS", "0")
    # formhp-nospare-b5-1113 (NS4B5): production asks a V100 arrival for NO free local slot (the peer converts into its device buffer at the LAND, the COMMIT copies it into the home of
    # the expert that leaves: FLLIPER_FORMHP_V100_STAGE default ON). The existing admission / lack / take-check scenarios pin the contract before it (a V100 pair needs a free home:
    # K1, formhp-v100-directlane-1107) and keep the switch off; test_formhp_nospare_inplace_1113 removes the variable and tests the production default.
    monkeypatch.setenv("FLLIPER_FORMHP_V100_STAGE", "0")
    # formhp-nospare-b5-1113 (NS5B5, review A1'): production LANDs the 3080 halves of EVERY non-flip pair job into the card's device buffer (FLLIPER_FORMHP_PAIR_STAGE default ON); the older
    # scenarios pin the pair form that landed them at the COMMIT (no LAND cell for a 3080) and keep it off -- test_formhp_nospare_inplace_1113 / test_formhp_v100_stage_1114 run the default.
    monkeypatch.setenv("FLLIPER_FORMHP_PAIR_STAGE", "0")
    # formhp-pf2b-layerbound-1121: production runs PF2b LAYER-BOUND (FLLIPER_FORMHP_PF2B_LAYERBOUND default ON: every stage card computes its block alone, no expert
    # moves to the 5090, no table changes). The PF2b suites written before pin the multi-sender form (place swap, owner service, rows booking) and keep it (=0); the
    # test_formhp_pf2b_lb* files run the production default.
    if not request.module.__name__.rsplit(".", 1)[-1].startswith("test_formhp_pf2b_lb"):
        monkeypatch.setenv("FLLIPER_FORMHP_PF2B_LAYERBOUND", "0")
    # nemochonk-1224 (found by the Qwen line): once any file of the process has loaded formhp_pf2b_exec, PF2b bridges the first four long passes of every test that
    # drives the real ``chunk_fit_width`` with 4096 rows (FLLIPER_FORMHP_PF2B_FORCE_FIRST_N defaults to 6) -- a red that depends on the files beside it. The switch
    # file of the running server says 0; so does every module here that is not about PF2b.
    if "pf2b" not in request.module.__name__:
        monkeypatch.setenv("FLLIPER_FORMHP_PF2B_FORCE_FIRST_N", "0")
    yield


@pytest.fixture(autouse=True)
def _formhp_ceiling_free_window_fresh():
    """formhp-ceiling-a1-1112: the ledger ceiling's measured room reads min(now, the lowest driver-free reading of the last 5 s) -- a process-wide window. Tests that run within seconds of each other
    with different fake cards must not see each other's readings (a timing-dependent flake otherwise): every test starts with an empty window."""
    def _clear():
        try:
            from flliper.srt import formhp_chunk_fit

            formhp_chunk_fit._CEIL_FREE_HIST.clear()
        except Exception:  # noqa: BLE001 -- a test that does not import the module still runs
            pass

    _clear()
    yield
    _clear()


#: Facts of the whole process that a test sets and forgets, with what they are at birth: the armed card ledger and its plan (their OOM step is part of every hard floor)
#: and the user's reserve.
_PROCESS_FACTS = (("flliper.srt.formhp_vram_ledger", "_CARD", {"ledger": None}), ("flliper.srt.formhp_vram_ledger", "_PLAN", {"ledger": None}),
                  ("flliper.srt.formhp_chunk_fit", "_USER_RESERVE", {"bytes": 0}), ("flliper.srt.formhp_chunk_fit", "_ACTIVE_FIT", []))


@pytest.fixture(autouse=True)
def _formhp_process_facts_put_back():
    """nemochonk-1224: what a test left standing in the process, every test behind it computed with: the chunk fit it had built (``page_pass_mib`` prices the next prompt pass from it: the seats' line was
    1212 MiB instead of 400, 17 tests of three files red in one process and green alone), a user reserve (sidebook_1029: 896 MiB), an armed ledger. What stood before a test stands behind it again."""
    def _held(mod, attr):
        return getattr(sys.modules.get(mod), attr, None)

    before = {(m, a): type(born)(_held(m, a)) for m, a, born in _PROCESS_FACTS if _held(m, a) is not None}
    yield
    for m, a, born in _PROCESS_FACTS:
        d = _held(m, a)
        if d is None:
            continue
        was = before.get((m, a), born)
        if isinstance(born, dict):
            d.update(was)
        else:
            d[:] = was


@pytest.fixture(autouse=True)
def _formhp_prefill_chain_closed():
    """nemochonk-1224: the PREFILL CHAIN (``formhp_chunk_fit._CHAIN``, one per process) stands open from the sizing of a pass until a decode round ran. A test that sizes
    a pass and ends there left it open for every test behind it: the owed start of a fill, the room job's way back and the refill then waited for an end that never came
    (fillgrow_1112, f2_victims_1107, kvahead_due_1110 red in a run of many files, green alone). Every test starts with it closed and with no listener of an earlier driver."""
    def _clear():
        m = sys.modules.get("flliper.srt.formhp_chunk_fit")
        if m is not None and hasattr(m, "_CHAIN"):
            m._CHAIN.update(open=False, t0=None, r0=None)
            del m._CHAIN["listeners"][:]

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def _formhp_quarantine_and_r4_ledger_fresh():
    """formhp-nanscale-1102: the quarantine registry (``formhp_quarantine.QUARANTINE``, one per process in production, shared by the
    KV-elastic executor, the room RAM copy and the swap planner) and the R4 effect ledger start empty in every test."""
    def _clear():
        try:
            from flliper.srt import formhp_quarantine, formhp_r4_effect

            formhp_quarantine.QUARANTINE.clear()
            formhp_r4_effect.LEDGER.reset(full=True)
        except Exception:  # noqa: BLE001 -- a test that does not import the module still runs
            pass

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def _formhp_once_per_process_switches_fresh():
    """formhp-pfcppenv-1105: ``FLLIPER_FORMHP_PF_CPP`` is decided once per process (formhp_pfcpp.enabled); a test that set it (and
    monkeypatch's undo) must not leave its verdict to the next test. Only a module already imported is touched (no torch import here)."""
    def _clear():
        m = sys.modules.get("flliper.srt.layers.moe.formhp_pfcpp")
        if m is not None and hasattr(m, "reset_for_tests"):
            m.reset_for_tests()

    _clear()
    yield
    _clear()


@pytest.fixture(autouse=True)
def _feature_effect_side_thread_down(monkeypatch):
    """formhp-fe-side-1106: the unit tests read FEATURE-EFFECT lines from an explicit ``fe.tick()`` on their own thread -- the side thread
    (default ON in the server, armed by the round tick's ``formhp_side_elastic.effect_handover``) would take that close over. Off here;
    test_formhp_fe_side_1106 switches it on itself. After each test a thread armed anyway goes down (only a module already imported)."""
    monkeypatch.setenv("FLLIPER_FEATURE_EFFECT_SIDE", "0")
    yield
    m = sys.modules.get("flliper.srt.feature_effect")
    if m is not None and hasattr(m, "stop_side"):
        m.stop_side()
        del m._COLLECTORS[:]
        m._PENDING.clear()
        m._SIDE.update(failed=False, said=False, handovers=0, merged=0, dropped=0, inline_closes=0, collect_errors=0)  # review s24 L7
    se = sys.modules.get("flliper.srt.formhp_side_elastic")
    if se is not None and hasattr(se, "_HANDED"):
        se._HANDED.update(on=False, fe=None)


@pytest.fixture(autouse=True)
def _vramhaus_off_for_old_deciders(request, monkeypatch):
    """formhp-vramhaus-1108: the VRAM household (FLLIPER_FORMHP_VRAMHAUS) is default ON in production. The unit tests of the OLD deciders (CHUNK-ROOM
    lend / hold, LONGREST, Paket-S, Pass-Hold, linger, CHAINHOLD, ...) pin the fallback path the switch keeps (=0): set for every test module of this
    directory unless the module declares ``VRAMHAUS_ON = True`` (the household's own tests)."""
    if getattr(request.module, "VRAMHAUS_ON", False):
        yield
        return
    monkeypatch.setenv("FLLIPER_FORMHP_VRAMHAUS", "0")
    try:
        from flliper.srt import formhp_vram_haus as _vh

        _vh.reset_for_tests()
    except Exception:  # noqa: BLE001 -- the module may not import in a stripped test tree
        pass
    yield


#: formhp-roomoom-1110: ``FLLIPER_FORMHP_ROOM_DISCARD`` (default ON: a room grow's victims are discarded to their existing copy, no lane wait). The lane-hold suites (growlane,
#: lendnocpu, raumopfer, ...) pin the bisect path (=0, copy first); test_formhp_roomoom_1110 tests the default and takes this pin off itself.
@pytest.fixture(autouse=True)
def _formhp_room_discard_pin(request, monkeypatch):
    if request.module.__name__.rsplit(".", 1)[-1] != "test_formhp_roomoom_1110":
        monkeypatch.setenv("FLLIPER_FORMHP_ROOM_DISCARD", "0")
    yield

#: LA12B5i5: the AUTOMATIC reserve (learned remainder, OOM step, raise at an OOM / NEAR-OOM death) is OFF by default in the code
#: (``FLLIPER_FORMHP_VRAMLEDGER_AUTO``). The suites written for that machinery pin its LEGACY behaviour, so they run with the switch ON; the files that test the NEW default
#: (``_AUTO_OFF_MODULES``) run without it. Nothing else in these suites depends on the switch.
_AUTO_OFF_MODULES = ("test_formhp_einecode_la12l_booking_", "test_formhp_la12b5i5_")


@pytest.fixture(autouse=True)
def _ledger_auto_legacy(request, monkeypatch):
    name = request.module.__name__.rsplit(".", 1)[-1]
    if name.startswith(_AUTO_OFF_MODULES):
        monkeypatch.delenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO", raising=False)
    else:
        monkeypatch.setenv("FLLIPER_FORMHP_VRAMLEDGER_AUTO", "1")
    yield
