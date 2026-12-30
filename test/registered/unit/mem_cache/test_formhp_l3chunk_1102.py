# SPDX-License-Identifier: Apache-2.0
"""formhp-l3chunk-1102: Form B publishes every prefill chunk's chain to L2 while the request still prefills.

Boot 230ac (312624a6a, boot_..._1102_132012): rid 4540cbdd came back from L3 at kv=72000 (``#1040 EXTENT STATE-ALIGN
... key_match_depth=72000``) although the boot before (boot_..._1102_110326) had prefilled the same conversation to 85248
(``#1469 RETAIN rid=de33d3c0 ... cache_len=85248`` at its SIGTERM). That boot logged no ``CHUNK-PUBLISH`` line: the
per-chunk publish (xsn346) was gated to group P, Form B runs group D, ``hicache_write_policy=write_back`` keeps an unfinished
request's chunks device-only until its turn end, and the SIGTERM drain moves only L2 -> L3 (``written=0``). The first page keys
the 13:27 reads missed are absent from the L3 store; every stored page has its full size (no torn entry).
"""
from flliper.srt.pdflip import retain_publish as rp

FORMB = {"FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_FORMHP": "1"}  # the Form B host (nf_nvfp4_b argv: group D)


def test_red_form_b_publishes_each_chunk_while_the_request_prefills():
    assert rp.publish_at_chunk_on(FORMB)  # RED before: group D -> False, the chunks stayed device-only to the turn end


def test_the_27b_flip_groups_keep_their_gate_and_the_switch_still_turns_it_off():
    assert rp.publish_at_chunk_on({"FLLIPER_PDFLIP_GROUP": "P"})
    assert not rp.publish_at_chunk_on({"FLLIPER_PDFLIP_GROUP": "D"})  # the 27B D group: its flip's flush is the backstop
    assert not rp.publish_at_chunk_on({"FLLIPER_PDFLIP_GROUP": "D", "FLLIPER_FORMHP": "0"})
    assert not rp.publish_at_chunk_on(dict(FORMB, **{rp.CHUNK_ENV: "0"}))  # Notaus


def test_the_chunk_site_calls_the_gate_for_every_unfinished_insert():
    from pathlib import Path

    from flliper.srt.mem_cache import unified_radix_cache as urc

    src = Path(urc.__file__).read_text()
    pub = src.split("def _pdflip_publish_at_chunk(self, req, radix_key)", 1)[1].split("\n    def ", 1)[0]
    assert "if not _rp.publish_at_chunk_on() or not self.enable_storage:" in pub
    assert "self._pdflip_publish_at_chunk(req, radix_key)   # xsn346: the chunk's node goes out now" in src
