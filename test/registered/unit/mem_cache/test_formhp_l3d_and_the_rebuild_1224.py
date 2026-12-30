# SPDX-License-Identifier: Apache-2.0
"""FORMHP-RUN-WRONG-ROW beside the 95B's and the 422B's store on the disk (FORMHP-L3D).

The guard behind a decode RUN closes the disk for the rest of the process and has tree, page lists and the pages in host RAM made anew, and every
boot of the model with the DFlash drafter shows that once. The MTP models have no such RUN. What this file holds:

* a boot of the 422B asks for no proof with its own defaults (``formhp_model_switches``), the 95B's does since it has run with the rebuild; either way a
  conversation written by one start is read by the next one, which goes on writing;
* where the rebuild does run beside that store -- somebody switched it on -- the files that stood there when the lists were last right stay as they
  are, byte for byte, and are read afterwards (the others: test_formhp_l3d_pool_rebuild_1226);
* only the finding itself, never the module's presence, says that a page may not go to the disk.

Two and three starts over one folder, on the real UnifiedRadixCache and the real files (the harness of test_formhp_l3d_1221). CPU only.
"""
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(__file__)

import types

import pytest

from flliper.srt import formhp_l3d as L3  # noqa: E402
from flliper.srt import formhp_model_switches as MS
from flliper.srt import formhp_pool_rebuild as RB
from flliper.srt.layers.moe import formhp_nan_response as NR
from flliper.srt.mem_cache import l3_write_behind as WB

from test_formhp_l3d_1221 import _check_rows, _no_tier_left_behind, _Server, _session, _turn  # noqa: F401 -- the fixture is autouse here too

MTP_MODELS = ("ml5", "ml5-exl3")
MORE = [7001 + i for i in range(90)]                                    # (a page is 64 tokens: every turn fills at least one more)
ANSWER = [9101, 9102, 9103, 9104]


@pytest.fixture(autouse=True)
def _fresh_rebuild():
    RB.reset_for_tests()
    yield
    RB.reset_for_tests()


def _with_its_defaults(monkeypatch, model):
    for name, value in MS.DEFAULTS[model].items():
        if name.startswith("FLLIPER_FORMHP_POOL_REBUILD"):
            monkeypatch.setenv(name, value)


def _files(root):
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file() and p.suffix != ".lock"}


def _root(tmp_path):
    (tmp_path / "l3").mkdir()
    return tmp_path / "l3" / "nc-direct"


def _restored(server, prompt, rid):
    """The conversation goes on at a server that has only the disk. -> (request, tokens that came from there)"""
    req, lk, rj = server.arrive_and_restore(rid + "-arrive", prompt)
    assert lk is not None and lk.answer is not None and rj is not None and rj.ok, rj and rj.why
    r = server.req(rid, prompt)
    assert len(r.prefix_indices) == rj.d
    _check_rows(server, r, prompt, rj.d)
    return r, rj.d


@pytest.mark.parametrize("model, asks", [("ml5", True), ("ml5-exl3", False)])
def test_whether_the_boot_of_an_mtp_model_asks_for_the_proof(monkeypatch, model, asks):
    from flliper.srt import formhp_cxxwarm as CW
    from flliper.srt.entrypoints import http_server as HS

    _with_its_defaults(monkeypatch, model)
    asked = []
    monkeypatch.setattr(RB, "prove", lambda *a, **k: asked.append(1) or "stop")
    monkeypatch.setattr(CW, "enabled", lambda: True)
    monkeypatch.setattr(CW, "warming", lambda: True)
    monkeypatch.setenv("FLLIPER_FORMHP_DRAFTER", "mtp")
    args = types.SimpleNamespace(speculative_algorithm="NEXTN", api_key=None, url=lambda: "http://nobody", ssl_verify=lambda: False)
    assert CW.drafter_kind(args) == "mtp"
    assert HS._formhp_pool_proof(args) is not asks and asked == [1] * asks
    asked.clear()
    monkeypatch.setenv("FLLIPER_FORMHP_POOL_REBUILD", "1")               # the counter-check: with the switch on this very call asks
    assert HS._formhp_pool_proof(args) is False and asked == [1]


@pytest.mark.parametrize("model", MTP_MODELS)
def test_a_start_reads_what_the_one_before_wrote_and_goes_on_writing(monkeypatch, tmp_path, model):
    _with_its_defaults(monkeypatch, model)
    root = _root(tmp_path)
    _s1, prompt, out, _states = _session(monkeypatch, root)
    first = _files(root)
    assert first
    s2 = _Server(monkeypatch, root)
    assert s2.verdict == "match"
    talk = list(prompt) + list(out) + MORE
    req, deep = _restored(s2, talk, "b")
    s2.finish(req, talk, ANSWER, (len(talk) + len(ANSWER)) // 64 * 64)
    s2.write_states()
    assert s2.drain_persist() >= 1
    second = _files(root)
    assert set(first) < set(second) and all(second[k] == v for k, v in first.items() if k.endswith(L3.PAGE_EXT))      # nothing of the first start is gone, the second one's pages stand beside them
    s3 = _Server(monkeypatch, root)
    assert s3.verdict == "match"
    _req, deeper = _restored(s3, talk + ANSWER + MORE, "c")
    assert deeper > deep
    assert RB.status()["n"] == 0 and RB.disk_waits() is None and WB.quiet_reason() is None and not NR.kv_l3_blocked()


def test_a_rebuild_beside_that_store_leaves_alone_what_stood_there_at_the_last_count(monkeypatch, tmp_path):
    monkeypatch.setenv("FLLIPER_FORMHP_POOL_REBUILD", "1")
    root = _root(tmp_path)
    s1, prompt, out, _states = _session(monkeypatch, root)
    before = _files(root)
    RB.note_clean("pages"), RB.note_clean("states")
    sched = types.SimpleNamespace(tree_cache=s1.cache, req_to_token_pool=s1.pool, token_to_kv_pool_allocator=s1.allocator, waiting_queue=[], running_batch=None, last_batch=None,
                                  chunked_req=None, is_fully_idle=lambda: True, idle_blockers=lambda: [])
    assert RB.lost("a finding made up by a test") is not False
    RB._ST["host"] = True                                                 # as the boot's proof has it
    assert RB.tick(sched) is True
    assert RB.status()["n"] == 1 and not s1.path_states() and _files(root) == before
    s2 = _Server(monkeypatch, root)
    assert s2.verdict == "match"
    _restored(s2, list(prompt) + list(out) + MORE, "b")


def test_only_the_finding_closes_the_disk():
    assert RB.disk_waits() is None and WB.quiet_reason() is None and not NR.kv_l3_blocked()
    RB.first_round(True)                                                  # a RUN's first round: some milliseconds, the model with the DFlash drafter alone
    assert WB.quiet_reason() == "a-run's-first-round" and not NR.kv_l3_blocked()
    RB.first_round(False)
    assert WB.quiet_reason() is None
    RB.wrong_cells("found by a test")
    assert WB.quiet_reason() == "wrong-cells" and NR.kv_l3_blocked()
