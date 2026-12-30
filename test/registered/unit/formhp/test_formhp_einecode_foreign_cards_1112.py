# SPDX-License-Identifier: Apache-2.0
"""formhp-einecode-rangstart-c (12.11.2026, Linie A stage c): the card of a foreign rank is resolved through the driver it lives under, by PCI address.

``entrypoints/foreign_rank_cards.py``: NVML 595 does not know the V100; the namespace of the rank's wrapper (nvv_c.sh, driver 580) does. The module asks that namespace
(``<wrapper> nvidia-smi --query-gpu=index,uuid,pci.bus_id,memory.total,memory.used,name``) and binds each foreign rank spec to its card by BDF: the child's ``gpu_id`` is the
ordinal INSIDE the namespace, the UUID / total memory / BDF reach the child as ``FLLIPER_FOREIGN_RANK_CARD_*``. Pinned:

(1) BDF normalisation (nvidia-smi 00000000:14:00.0 == sysfs 0000:14:00.0), the CSV parser (name with a comma, short / garbage lines named)
(2) bind: by BDF never by order (the cards listed in reverse), named refusals (unknown BDF lists what the namespace sees, no bdf, duplicate card)
(3) ONE query per wrapper; switch FLLIPER_FOREIGN_RANK_CARD_CHECK=0 = specs unchanged, named in the log
(4) the real query path over a fake wrapper script (argv, a failing wrapper = named error)
(5) ``bound_specs_from_env``: unset -> {} without any subprocess; set -> bound; launch off -> {}
(6) the engine seam: resolved once before the loops, applied inside the one launch closure
(7) the whole chain: a fake wrapper that answers nvidia-smi and execs everything else; the child gets --gpu-id = the namespace ordinal and the card env
Mutants: bind by order; duplicate card allowed; one query per spec.
"""
from __future__ import annotations

import os
import stat
import sys
import textwrap

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from flliper.srt.entrypoints import foreign_rank as fr  # noqa: E402
from flliper.srt.entrypoints import foreign_rank_cards as fc  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
ENGINE = os.path.join(ROOT, "python", "flliper", "srt", "entrypoints", "engine.py")

SMI = textwrap.dedent(
    """\
    0, GPU-aaaaaaaa-1111, 00000000:11:00.0, 16384, 12, Tesla V100-PCIE-16GB
    1, GPU-bbbbbbbb-2222, 00000000:14:00.0, 16384, 0, Tesla V100-PCIE-16GB
    """
)


def _spec(rank=3, bdf="0000:14:00.0", **kw):
    base = dict(tp_rank=rank, python="/py", wrapper="/w", entry="/e", bdf=bdf)
    base.update(kw)
    return fr.ForeignRankSpec(**base)


# ---------------------------------------------------------------------------------------------------------------- (1) parsing
@pytest.mark.parametrize("raw,want", [("00000000:14:00.0", "0000:14:00.0"), ("0000:14:00.0", "0000:14:00.0"), ("14:00.0", "0000:14:00.0"),
                                      ("00000000:1A:00.1", "0000:1a:00.1"), (" 0000:41:00.0 ", "0000:41:00.0")])
def test_bdf_normalisation(raw, want):
    assert fc.normalize_bdf(raw) == want


@pytest.mark.parametrize("raw", ["", "nope", "0000:14:00", "0000:14:00.9", "zz:00:00.0"])
def test_bdf_garbage_is_named(raw):
    with pytest.raises(fc.ForeignCardError, match="not a PCI address"):
        fc.normalize_bdf(raw)


def test_parse_smi_and_a_name_with_a_comma():
    cards = fc.parse_smi(SMI + "2, GPU-cc, 00000000:19:00.0, 32768, 0, Foo, Bar Edition\n\n")
    assert [c.index for c in cards] == [0, 1, 2] and cards[1].bdf == "0000:14:00.0" and cards[1].total_mib == 16384 and cards[0].used_mib == 12
    assert cards[2].name == "Foo, Bar Edition"


@pytest.mark.parametrize("bad", ["0, GPU-a, 00000000:11:00.0, 16384", "x, GPU-a, 00000000:11:00.0, 16384, 0, n", "0, GPU-a, 11:00.0, many, 0, n"])
def test_parse_smi_defects_are_named(bad):
    with pytest.raises(fc.ForeignCardError):
        fc.parse_smi(bad)


# ---------------------------------------------------------------------------------------------------------------- (2) bind
def test_bind_is_by_bdf_not_by_order_and_hands_the_card_to_the_child():
    cards = fc.parse_smi(SMI)
    b = fc.bind(_spec(rank=3, bdf="0000:14:00.0"), cards)
    assert b.gpu_id == 1 and b.bdf == "0000:14:00.0", "rank 3 is the card at bdf 14:00.0, which is namespace ordinal 1"
    assert dict(b.env)["FLLIPER_FOREIGN_RANK_CARD_UUID"] == "GPU-bbbbbbbb-2222" and dict(b.env)["FLLIPER_FOREIGN_RANK_CARD_TOTAL_MIB"] == "16384"
    r = fc.bind(_spec(rank=3, bdf="0000:14:00.0"), list(reversed(cards)))
    assert r.gpu_id == 1, "the index is the card's OWN index: listing order is irrelevant"
    assert fc.bind(_spec(rank=4, bdf="00000000:11:00.0"), cards).gpu_id == 0


def test_bind_keeps_the_specs_own_env_and_replaces_a_stale_card_env():
    s = _spec(env=(("A", "1"), ("FLLIPER_FOREIGN_RANK_CARD_UUID", "stale")))
    b = fc.bind(s, fc.parse_smi(SMI))
    assert dict(b.env)["A"] == "1" and dict(b.env)["FLLIPER_FOREIGN_RANK_CARD_UUID"] == "GPU-bbbbbbbb-2222"


def test_bind_refusals_are_named():
    cards = fc.parse_smi(SMI)
    with pytest.raises(fc.ForeignCardError, match="no card with bdf 0000:99:00.0.*0000:11:00.0"):
        fc.bind(_spec(bdf="0000:99:00.0"), cards)
    with pytest.raises(fc.ForeignCardError, match="names no bdf"):
        fc.bind(_spec(bdf=""), cards)
    with pytest.raises(fc.ForeignCardError, match="no card"):
        fc.bind(_spec(), [])


# ---------------------------------------------------------------------------------------------------------------- (3) resolve
def test_one_query_per_wrapper_and_two_ranks_on_one_card_are_refused():
    calls = []

    def runner(argv):
        calls.append(list(argv))
        return SMI

    out = fc.resolve_specs([_spec(3, "0000:14:00.0"), _spec(4, "0000:11:00.0")], runner, {})
    assert [s.gpu_id for s in out] == [1, 0] and len(calls) == 1, "ONE nvidia-smi for both ranks of the same wrapper"
    assert calls[0][0] == "/w" and calls[0][1] == "nvidia-smi" and "--query-gpu=" + fc.QUERY in calls[0]
    with pytest.raises(fc.ForeignCardError, match="same card"):
        fc.resolve_specs([_spec(3, "0000:14:00.0"), _spec(4, "00000000:14:00.0")], runner, {})


def test_a_second_wrapper_is_a_second_query():
    calls = []
    fc.resolve_specs([_spec(3, wrapper="/w1"), _spec(4, "0000:11:00.0", wrapper="/w2")],
                     lambda a: calls.append(a[0]) or SMI, {})
    assert calls == ["/w1", "/w2"]


def test_check_off_starts_specs_unchanged(caplog):
    s = _spec(gpu_id=7)
    with caplog.at_level("WARNING"):
        out = fc.resolve_specs([s], lambda a: pytest.fail("no query with the check off"), {fc.ENV_CHECK: "0"})
    assert out == [s] and fc.ENV_CHECK in caplog.text


# ---------------------------------------------------------------------------------------------------------------- (4) real query path
def _wrapper(tmp_path, body):
    p = tmp_path / "fake_nvv.sh"
    p.write_text("#!/bin/sh\n" + body + "\n")
    p.chmod(p.stat().st_mode | stat.S_IXUSR)
    return str(p)


def test_query_cards_runs_the_wrapper_with_nvidia_smi(tmp_path):
    csv = tmp_path / "smi.csv"
    csv.write_text(SMI)
    w = _wrapper(tmp_path, f'[ "$1" = nvidia-smi ] && {{ echo "$@" > {tmp_path}/argv; cat {csv}; exit 0; }}; exit 9')
    cards = fc.query_cards(w)
    assert [c.bdf for c in cards] == ["0000:11:00.0", "0000:14:00.0"]
    assert "--query-gpu=" + fc.QUERY in (tmp_path / "argv").read_text() and "--format=csv,noheader,nounits" in (tmp_path / "argv").read_text()


def test_a_failing_wrapper_is_a_named_error(tmp_path):
    w = _wrapper(tmp_path, 'echo "nvv_c: module nvidia_v not loaded" >&2; exit 3')
    with pytest.raises(fc.ForeignCardError, match="failed rc=3.*nvidia_v not loaded"):
        fc.query_cards(w)


# ---------------------------------------------------------------------------------------------------------------- (5) from the environment
def test_bound_specs_from_env():
    assert fc.bound_specs_from_env({}, lambda a: pytest.fail("no subprocess without the variable")) == {}
    env = {fr.ENV_SPECS: '[{"tp_rank": 3, "bdf": "0000:14:00.0", "wrapper": "/w"}, {"tp_rank": 4, "bdf": "0000:11:00.0", "wrapper": "/w"}]'}
    got = fc.bound_specs_from_env(env, lambda a: SMI)
    assert sorted(got) == [3, 4] and got[3].gpu_id == 1 and got[4].gpu_id == 0
    assert fc.bound_specs_from_env({**env, fr.ENV_SWITCH: "0"}, lambda a: pytest.fail("launch off: nothing to resolve")) == {}


# ---------------------------------------------------------------------------------------------------------------- (6) engine seam
def test_engine_resolves_once_before_the_loops_and_applies_inside_the_closure():
    src = open(ENGINE).read()
    a = src.index("foreign_rank_cards.bound_specs_from_env()")
    c = src.index("def _launch_foreign(", a)
    loop = src.index("for pp_rank in pp_rank_range:", a)
    assert a < c < loop, "once, before the closure and the loops"
    assert "_foreign_cards.get(_tp_rank, _foreign)" in src[c:loop]
    assert src.index("_foreign_cards.get(_tp_rank, _foreign)") < src.index("foreign_rank.write_ticket(", c), "the bound spec is what the payload / launch use"


# ---------------------------------------------------------------------------------------------------------------- (7) whole chain
def test_whole_chain_child_gets_the_namespace_ordinal_and_the_card_env(tmp_path):
    entry = tmp_path / "entry.py"
    entry.write_text(textwrap.dedent("""
        import os, sys
        from multiprocessing.connection import Connection
        a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
        w = Connection(int(a["--ready-fd"]), readable=False)
        w.send({"status": "ready", "gpu_id": a["--gpu-id"], "uuid": os.environ.get("FLLIPER_FOREIGN_RANK_CARD_UUID"),
                "total": os.environ.get("FLLIPER_FOREIGN_RANK_CARD_TOTAL_MIB")})
        w.close()
    """))
    csv = tmp_path / "smi.csv"
    csv.write_text(SMI)
    w = _wrapper(tmp_path, f'if [ "$1" = nvidia-smi ]; then cat {csv}; exit 0; fi; exec "$@"')
    env = {fr.ENV_SPECS: f'[{{"tp_rank": 3, "bdf": "0000:14:00.0", "wrapper": "{w}", "python": "{sys.executable}", "entry": "{entry}"}}]'}
    bound = fc.bound_specs_from_env(env)
    proc, reader = fr.launch_scheduler_rank(bound[3], "/tmp/p.pkl")
    try:
        assert reader.poll(30)
        msg = reader.recv()
    finally:
        proc.join(30)
    assert msg == {"status": "ready", "gpu_id": "1", "uuid": "GPU-bbbbbbbb-2222", "total": "16384"}


# ---------------------------------------------------------------------------------------------------------------- mutants
def _mutant_module(tmp_path, old, new):
    import importlib.util

    src = open(fc.__file__).read()
    assert src.count(old) == 1, old
    p = tmp_path / "fc_mut.py"
    p.write_text(src.replace(old, new))
    spec = importlib.util.spec_from_file_location("fc_mut", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["fc_mut"] = m   # dataclasses resolves its own module through sys.modules
    spec.loader.exec_module(m)
    return m


def test_mutant_bind_by_order_is_red(tmp_path):
    m = _mutant_module(tmp_path, "hit = [c for c in cards if c.bdf == want]", "hit = [cards[spec.tp_rank - 3]] if len(cards) > spec.tp_rank - 3 else []")
    cards = m.parse_smi(SMI)
    mutated = m.bind(_spec(rank=3, bdf="0000:14:00.0"), cards)
    real = fc.bind(_spec(rank=3, bdf="0000:14:00.0"), fc.parse_smi(SMI))
    assert real.gpu_id == 1 and mutated.gpu_id == 0, "the mutant binds rank 3 to the first listed card; the BDF's own index is 1 (pinned in the bind test)"


def test_mutant_duplicate_card_allowed_is_red(tmp_path):
    m = _mutant_module(tmp_path, "        if b.bdf in seen:", "        if False:")
    m.resolve_specs([_spec(3, "0000:14:00.0"), _spec(4, "0000:14:00.0")], lambda a: SMI, {})   # no error: the real one raises (pinned above)
    with pytest.raises(fc.ForeignCardError):
        fc.resolve_specs([_spec(3, "0000:14:00.0"), _spec(4, "0000:14:00.0")], lambda a: SMI, {})


def test_mutant_one_query_per_spec_is_red(tmp_path):
    m = _mutant_module(tmp_path, "        if s.wrapper not in cache:\n            cache[s.wrapper] = query_cards(s.wrapper, runner)", "        cache[s.wrapper] = query_cards(s.wrapper, runner)")
    calls = []
    m.resolve_specs([_spec(3, "0000:14:00.0"), _spec(4, "0000:11:00.0")], lambda a: calls.append(1) or SMI, {})
    assert len(calls) == 2, "the mutant queries once per rank; the real module asks once (pinned above)"
