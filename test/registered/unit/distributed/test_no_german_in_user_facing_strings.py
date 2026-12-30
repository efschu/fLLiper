# Copyright 2025 SGLang Team
# Licensed under the Apache License, Version 2.0
"""No German left in a string an operator can read.

WHY A SCAN AND NOT A LINE ASSERTION
-----------------------------------
Tasks translated this fork's German to English, strand by
strand: the HTCCL/barlink transport, then bar1ep. Strand-by-strand is how a
remnant survives -- the dual-group planner was in neither, so
``check_nesting`` went on refusing ratio pairs with "the Verband's weight
bytes" until a boot-matrix arm hit it in sweep 2 and someone read the
message.

A test that pins the one message that was found would not have found it. This
one asks the question the sweeps were asking, over the whole tree, every run:
does any string an operator can READ still contain German?

TWO SCANNERS, TWO SCOPES, ONE VOCABULARY
----------------------------------------
``scan_tree`` is unchanged: user-facing STRINGS only. Comments and docstrings
stay out of ITS scope, and the test pinning that is still below.

``scan_tree_prose`` was added later and covers comments and docstrings, because
the rule is that all code is English -- not only the parts an
operator reads at 3am. The original scoping note argued that a German comment;
that was a judgement about cost, and the law is not a
judgement about cost. Both scanners share ``GERMAN_WORDS``, so a remnant found
by either teaches the other.

The prose sweep found eleven islands the string sweep could not see by
construction -- including one word of English prose in
``distributed/dual_group.py``, "the serving Verband", which several passes over
that file had walked straight past.

WHAT COUNTS AS USER-FACING
--------------------------
Strings that reach a person: the message of a raised exception, a logging
call, ``print``, and the ``help=``/``why=``/``reason=`` keywords that end up
in CLI help or a rendered report. That is where a wrong language costs
someone time; a German comment costs a reader nothing at 3am.

ADDING A WORD is the point. When the next remnant turns up, put it in
``GERMAN_WORDS`` rather than only fixing the site -- the list is what makes
the next one fail here instead of in someone's boot log.
"""

import ast
import io
import os
import re
import tokenize
import unittest
from typing import Dict, List, Tuple

import flliper
from flliper.test.ci.ci_register import register_cpu_ci
from flliper.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

SRT_ROOT = os.path.join(os.path.dirname(os.path.abspath(flliper.__file__)), "srt")

#: Words that are German and are not also English. Deliberately not a
#: dictionary: a broad list would fire on "gross size" (English, and correct
#: for a BAR1 aperture) and teach everyone to skip the failure.
GERMAN_WORDS: Tuple[str, ...] = (
    "Verband", "Verbands", "Verbaende",
    "Raenge", "Rang", "Karte", "Karten", "Gruppe", "Gruppen",
    "Fenster", "Schlitz", "Schlitze", "Beleg", "Belege",
    "Runde", "Runden", "Zeile", "Zeilen", "Spalte", "Spalten",
    "Puffer", "Traeger", "Knoten", "Speicher", "Anzahl",
    "Groesse", "Laenge", "Aufteilung", "Verhaeltnis", "Vorgabe",
    "Zustand", "Vorbehalt", "Gitter", "Halter", "Ladeform", "Quelle",
    "Freigabe", "Deckel", "Domaenen", "Staffel", "Planer",
    "nicht", "oder", "keine", "einen", "diese", "wurde", "muss",  # codespell:ignore
)
_WORD_RE = re.compile(r"\b(" + "|".join(GERMAN_WORDS) + r")\b")
_UMLAUT_RE = re.compile(r"[äöüÄÖÜß]")

#: Calls whose string arguments a person reads.
_USER_FACING_CALLS = frozenset(
    {"warning", "warning_once", "info", "error", "critical", "debug",
     "exception", "fatal", "print"}
)
#: Keywords that end up in CLI help or a rendered report.
_USER_FACING_KWARGS = frozenset({"help", "why", "reason", "detail", "msg", "message"})

#: Strings that are German ON PURPOSE. Each needs a reason, because an
#: allowlist without one is just a way to make this test stop working.
ALLOWED: Dict[str, str] = {
    # MGSM is the multilingual grade-school-math benchmark; its German split
    # carries a German instruction by definition. Translating it would change
    # what the benchmark measures.
    "test/simple_eval_mgsm.py": "MGSM's German prompt is the benchmark itself",
}


def _is_allowed(path: str) -> bool:
    return any(path.endswith(suffix) for suffix in ALLOWED)


def _literals(node: ast.AST) -> List[Tuple[int, str]]:
    out = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.append((sub.lineno, sub.value))
    return out


def user_facing_strings(tree: ast.AST) -> List[Tuple[int, str]]:
    """Every string literal in ``tree`` that a person can end up reading.

    Docstrings and comments are excluded STRUCTURALLY rather than filtered: a
    docstring is a bare ``Expr`` statement and a comment is not in the AST at
    all, so neither can be an argument to a raise or to a user-facing call.
    An explicit filter here would be dead code that looks load-bearing --
    which is worse than no filter, because the test below would then appear to
    prove something the code never does.
    """
    out: List[Tuple[int, str]] = []
    for node in ast.walk(tree):
        found: List[Tuple[int, str]] = []
        if isinstance(node, ast.Raise) and node.exc is not None:
            found += _literals(node.exc)
        elif isinstance(node, ast.Call):
            name = ""
            if isinstance(node.func, ast.Attribute):
                name = node.func.attr
            elif isinstance(node.func, ast.Name):
                name = node.func.id
            if name in _USER_FACING_CALLS:
                for arg in node.args:
                    found += _literals(arg)
            for kw in node.keywords or []:
                if kw.arg in _USER_FACING_KWARGS:
                    found += _literals(kw.value)
        out += found
    return out


def scan_tree(root: str) -> List[Tuple[str, int, str, str]]:
    """(path, line, matched word, text) for every German user-facing string."""
    hits: List[Tuple[str, int, str, str]] = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            if _is_allowed(path):
                continue
            try:
                tree = ast.parse(open(path, encoding="utf-8").read())
            except (SyntaxError, UnicodeDecodeError, OSError):
                continue
            for lineno, text in user_facing_strings(tree):
                m = _WORD_RE.search(text) or _UMLAUT_RE.search(text)
                if m:
                    hits.append(
                        (path, lineno, m.group(0), " ".join(text.split())[:120])
                    )
    return hits


#: Files whose German is the SUBJECT MATTER, not translation debt. Same rule as
#: ALLOWED above: a reason each, because an allowlist without one is just a way
#: to make a test stop working.
ALLOWED_PROSE: Dict[str, str] = {}


def _is_allowed_prose(path: str) -> bool:
    norm = path.replace(os.sep, "/")
    return any(norm.endswith(suffix) for suffix in ALLOWED_PROSE)


def prose_blocks(path: str) -> List[Tuple[int, str]]:
    """Every comment and docstring in ``path``.

    Comments are not in the AST at all, so they need the tokenizer; docstrings
    are, so they do not. Both are read: a sweep covering only one of them is
    how the remnant survived in the first place.
    """
    out: List[Tuple[int, str]] = []
    try:
        src = open(path, encoding="utf-8").read()
    except (UnicodeDecodeError, OSError):
        return out
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            if tok.type == tokenize.COMMENT:
                out.append((tok.start[0], tok.string))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        pass
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return out
    for node in ast.walk(tree):
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
        ):
            doc = ast.get_docstring(node)
            if doc:
                out.append((getattr(node, "lineno", 1), doc))
    return out


#: a backticked span in prose (``x`` or `x`)
_TICKED_RE = re.compile(r"``[^`]+``|`[^`\n]+`")


def _german_words(text: str) -> List[str]:
    """The scanner's German hits of ``text``: listed words, and whole words that carry an umlaut."""
    return _WORD_RE.findall(text) + re.findall(r"\w*[äöüÄÖÜß]\w*", text)


def code_value_words(root: str) -> set:
    """German words the CODE under ``root`` itself uses inside string constants (status values such as
    ``"nicht gemessen"``, ``"geschätzt"``, ``"läuft"`` that a dashboard, a parser or a persisted file reads)."""
    words = set()
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            try:
                tree = ast.parse(open(os.path.join(dirpath, fn), encoding="utf-8").read())
            except (SyntaxError, UnicodeDecodeError, OSError, ValueError):
                continue
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) < 200:
                    words.update(_german_words(node.value))
    return words


def strip_quoted_code_values(text: str, values: set) -> str:
    """Prose may NAME a German code value -- in backticks, exactly as the code spells it. Such a span is not
    translation debt (translating the comment alone would make it lie about the code); it changes with the value.
    A backticked span counts only when EVERY German word in it is such a value."""
    def keep_or_drop(m):
        found = _german_words(m.group(0))
        return "" if found and all(w in values for w in found) else m.group(0)
    return _TICKED_RE.sub(keep_or_drop, text)


def scan_tree_prose(root: str, values: set = None) -> List[Tuple[str, int, str, str]]:
    """(path, line, matched word, text) for every German comment or docstring."""
    if values is None:
        values = code_value_words(root)
    hits: List[Tuple[str, int, str, str]] = []
    for dirpath, _dirs, files in os.walk(root):
        for fn in files:
            if not fn.endswith(".py"):
                continue
            path = os.path.join(dirpath, fn)
            if _is_allowed(path) or _is_allowed_prose(path):
                continue
            for lineno, text in prose_blocks(path):
                text = strip_quoted_code_values(text, values)
                m = _WORD_RE.search(text) or _UMLAUT_RE.search(text)
                if m:
                    hits.append(
                        (path, lineno, m.group(0), " ".join(text.split())[:120])
                    )
    return hits


#: THE STOCK OF 24.12.2026: comments and docstrings that still hold German, per
#: file. They get translated in one go once the lines of work that change the
#: same files have come together; doing it file by file before that would cost a
#: conflict in each of them. Until then a file may hold as many as it held that
#: day, and one more is new -- red. The numbers only ever go down: whoever
#: translates in a file lowers its number or drops the line. This is the one
#: guard with a stock; a finding of any other gets repaired.
PROSE_STOCK: Dict[str, int] = {
    "configs/mistral_large_5.py": 1,
    "distributed/device_communicators/barlink_user_region.py": 1,
    "entrypoints/http_server.py": 2,
    "environ.py": 37,
    "expfmt/__init__.py": 1,
    "expfmt/descriptor.py": 1,
    "expfmt/formats/exl3.py": 1,
    "expfmt/formats/gguf.py": 1,
    "expfmt/formats/grouped.py": 1,
    "expfmt/kernel_impl/marlin_grouped_batch.py": 1,
    "expfmt/loaders/ct_nvfp4.py": 1,
    "expfmt/loaders/grouped_common.py": 1,
    "feature_effect.py": 1,
    "feature_effect_lines.py": 3,
    "formhp_anlauf.py": 1,
    "formhp_arena_regrow.py": 1,
    "formhp_bg_cpp.py": 1,
    "formhp_boot_measure.py": 1,
    "formhp_chunk_auto.py": 2,
    "formhp_chunk_fit.py": 10,
    "formhp_class_cost.py": 1,
    "formhp_construct.py": 15,
    "formhp_cpu_lib_cache.py": 1,
    "formhp_cxxrec.py": 1,
    "formhp_cxxwarm.py": 1,
    "formhp_dense_quant.py": 1,
    "formhp_dense_spill.py": 1,
    "formhp_gilclock.py": 1,
    "formhp_graph_window.py": 1,
    "formhp_handback_side.py": 1,
    "formhp_image_exec.py": 1,
    "formhp_image_hands.py": 1,
    "formhp_image_phase.py": 1,
    "formhp_image_route.py": 2,
    "formhp_image_sched.py": 1,
    "formhp_kv_down.py": 1,
    "formhp_kv_elastic.py": 20,
    "formhp_kv_index_vmm.py": 2,
    "formhp_kvfree.py": 1,
    "formhp_kvint8.py": 2,
    "formhp_kvstream.py": 3,
    "formhp_l3d.py": 5,
    "formhp_l3d_kernels.py": 1,
    "formhp_lend_rows.py": 2,
    "formhp_lend_vmm.py": 1,
    "formhp_load_mix.py": 1,
    "formhp_model_geometry.py": 1,
    "formhp_mtp_basalt.py": 1,
    "formhp_pdconc.py": 5,
    "formhp_pdconc_tsafe.py": 1,
    "formhp_pdv100_adopt.py": 8,
    "formhp_pdv100_block.py": 5,
    "formhp_pdv100_densestore.py": 1,
    "formhp_pdv100_handoff.py": 1,
    "formhp_pdv100_kvshm.py": 1,
    "formhp_pdv100_load.py": 1,
    "formhp_pdv100_moe.py": 2,
    "formhp_pdv100_plan.py": 6,
    "formhp_pdv100_proc.py": 5,
    "formhp_pdv100_store.py": 1,
    "formhp_pdv100_waechter.py": 1,
    "formhp_pdv100_worker.py": 3,
    "formhp_peer_graph.py": 1,
    "formhp_peer_turn.py": 1,
    "formhp_peer_vram.py": 1,
    "formhp_pf2b_book.py": 1,
    "formhp_pf2b_boot.py": 2,
    "formhp_pf2b_bootspec.py": 3,
    "formhp_pf2b_compute_1cat.py": 2,
    "formhp_pf2b_effect.py": 3,
    "formhp_pf2b_end2.py": 1,
    "formhp_pf2b_epbuf.py": 1,
    "formhp_pf2b_epreg.py": 1,
    "formhp_pf2b_exec.py": 3,
    "formhp_pf2b_gate.py": 5,
    "formhp_pf2b_hostroom.py": 2,
    "formhp_pf2b_layerbound.py": 1,
    "formhp_pf2b_lbpool.py": 3,
    "formhp_pf2b_lbprice.py": 1,
    "formhp_pf2b_lbswap.py": 4,
    "formhp_pf2b_lease.py": 1,
    "formhp_pf2b_pool.py": 1,
    "formhp_pf2b_prefilter.py": 1,
    "formhp_pf2b_program.py": 1,
    "formhp_pf2b_sender.py": 1,
    "formhp_pf2b_stages.py": 3,
    "formhp_pf2b_stagesvc.py": 2,
    "formhp_pf2b_switches.py": 1,
    "formhp_pf2b_v100fixed.py": 1,
    "formhp_pf2b_v100yield.py": 1,
    "formhp_pf_layermem.py": 1,
    "formhp_pf_overlap.py": 3,
    "formhp_pfpool.py": 2,
    "formhp_pfpy.py": 1,
    "formhp_plan.py": 3,
    "formhp_pool_rebuild.py": 1,
    "formhp_prefill_first.py": 1,
    "formhp_reprefill.py": 1,
    "formhp_room_alias.py": 1,
    "formhp_room_copy.py": 2,
    "formhp_room_floor.py": 1,
    "formhp_room_va.py": 1,
    "formhp_round_side.py": 1,
    "formhp_roundgap.py": 1,
    "formhp_runwake.py": 1,
    "formhp_scheduler_hooks.py": 6,
    "formhp_seats.py": 3,
    "formhp_selftest_report.py": 1,
    "formhp_short_first.py": 1,
    "formhp_side_mem.py": 1,
    "formhp_statecache.py": 2,
    "formhp_statuspage.py": 1,
    "formhp_statuspage_reader.py": 1,
    "formhp_swallowed.py": 1,
    "formhp_tier_cost.py": 4,
    "formhp_topology.py": 1,
    "formhp_v100_room.py": 2,
    "formhp_vram_haus.py": 41,
    "formhp_vram_ledger.py": 8,
    "formhp_vram_yield.py": 1,
    "formhp_worker_forward.py": 2,
    "layers/attention/qsa/phase_kernels.py": 1,
    "layers/attention/qsa/prefill_tiling.py": 1,
    "layers/attention/qsa/sparse_attn.py": 2,
    "layers/formhp_tolerance.py": 1,
    "layers/moe/formhp_ahead_copies.py": 1,
    "layers/moe/formhp_arena_1cat.py": 1,
    "layers/moe/formhp_buffer_swap.py": 1,
    "layers/moe/formhp_bufswap_exec.py": 16,
    "layers/moe/formhp_bufswap_peer.py": 2,
    "layers/moe/formhp_card_paths.py": 1,
    "layers/moe/formhp_cold_waves.py": 1,
    "layers/moe/formhp_collect_window.py": 1,
    "layers/moe/formhp_control.py": 3,
    "layers/moe/formhp_copy_ahead.py": 1,
    "layers/moe/formhp_cpu_nvfp4_avx2.py": 1,
    "layers/moe/formhp_csrc/formhp_round_tail.py": 1,
    "layers/moe/formhp_exp_measure.py": 1,
    "layers/moe/formhp_formstore.py": 1,
    "layers/moe/formhp_formstore_build.py": 1,
    "layers/moe/formhp_move_first.py": 1,
    "layers/moe/formhp_onecat_tier.py": 1,
    "layers/moe/formhp_peer_cardclock.py": 1,
    "layers/moe/formhp_peer_memop.py": 1,
    "layers/moe/formhp_pf_relief.py": 1,
    "layers/moe/formhp_pfcpp.py": 1,
    "layers/moe/formhp_pfhyb.py": 1,
    "layers/moe/formhp_place_cost.py": 1,
    "layers/moe/formhp_placer.py": 3,
    "layers/moe/formhp_promo.py": 5,
    "layers/moe/formhp_swap_cascade.py": 26,
    "layers/moe/formhp_swap_direct.py": 4,
    "layers/moe/formhp_swap_engine.py": 2,
    "layers/moe/formhp_swap_tune.py": 2,
    "layers/moe/formhp_v100_container/v100_rank.py": 1,
    "layers/moe/formhp_v100_exl3.py": 1,
    "layers/moe/formhp_v100_experts_exl3.py": 1,
    "layers/moe/formhp_v100_experts_gguf.py": 1,
    "layers/moe/formhp_v100_experts_int4.py": 1,
    "layers/moe/formhp_v100_experts_tm.py": 1,
    "layers/moe/formhp_v100_forms.py": 1,
    "layers/moe/formhp_v100_gguf.py": 1,
    "layers/moe/formhp_v100_peer.py": 6,
    "layers/moe/formhp_v100_vramask.py": 1,
    "layers/moe/formhp_xchg_batch.py": 1,
    "layers/moe/formhp_zc.py": 2,
    "layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_mxfp4_moe.py": 2,
    "layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a16_nvfp4_moe.py": 1,
    "layers/quantization/compressed_tensors/schemes/compressed_tensors_wNa16.py": 1,
    "layers/quantization/compressed_tensors/schemes/wna16_marlin_fit.py": 1,
    "layers/quantization/compressed_tensors/schemes/wna16_nbit_native.py": 1,
    "layers/quantization/exl3.py": 1,
    "layers/quantization/formhp_dense_fp8.py": 1,
    "layers/quantization/formhp_dense_int8g32.py": 1,
    "layers/quantization/wna16_nbit_triton.py": 1,
    "layers/rotary_embedding/window_rows.py": 1,
    "managers/io_struct.py": 1,
    "managers/schedule_batch.py": 1,
    "managers/scheduler.py": 4,
    "managers/scheduler_components/request_receiver.py": 1,
    "mem_cache/lock_owner_census.py": 2,
    "mem_cache/mamba_ckpt_utils.py": 1,
    "mem_cache/storage/file/lru_file_evictor.py": 1,
    "mem_cache/storage/file/native_addr.py": 1,
    "mem_cache/unified_radix_cache.py": 8,
    "model_executor/vram_family_census.py": 1,
    "model_loader/exl3_dense.py": 2,
    "models/mistral_large_5.py": 11,
    "models/ml5_mxfp8.py": 5,
    "models/qwen4_exp_ple_ahead.py": 1,
    "models/qwen4_exp_ple_exl3.py": 1,
    "pdflip/formhp_launch.py": 2,
    "pdflip/gc_instrument.py": 1,
    "pdflip/kv_int8_switch.py": 1,
    "pdflip/turn_anchor.py": 1,
    "server_args.py": 2,
    "speculative/dflash_worker_v2.py": 1,
    "speculative/formhp_adaptive_k.py": 1,
    "speculative/formhp_cxx_tail.py": 2,
    "speculative/formhp_decodeown.py": 1,
    "speculative/formhp_df_run.py": 3,
    "speculative/formhp_lbw.py": 2,
    "speculative/formhp_mtp_draft_vocab.py": 4,
    "speculative/formhp_mtp_ring.py": 1,
    "speculative/formhp_round_loop.py": 1,
    "speculative/formhp_round_run.py": 1,
    "utils/common.py": 1,
}


def over_stock(
    hits: List[Tuple[str, int, str, str]], root: str, stock: Dict[str, int]
) -> Dict[str, Tuple[int, int]]:
    """``{file: (found, allowed)}`` for every file that holds more than its stock."""
    found: Dict[str, int] = {}
    for path, _line, _word, _text in hits:
        rel = os.path.relpath(path, root).replace(os.sep, "/")
        found[rel] = found.get(rel, 0) + 1
    return {f: (n, stock.get(f, 0)) for f, n in found.items() if n > stock.get(f, 0)}


class TestNoGermanInCommentsOrDocstrings(CustomTestCase):
    """The widened scope: all code is English, comments included."""

    def test_the_srt_tree_prose_holds_no_new_german(self):
        hits = scan_tree_prose(SRT_ROOT)
        more = over_stock(hits, SRT_ROOT, PROSE_STOCK)
        if more:
            lines = "\n".join(
                f"  {p}:{ln}  [{w}]  {t}"
                for p, ln, w, t in sorted(hits)
                if os.path.relpath(p, SRT_ROOT).replace(os.sep, "/") in more
            )
            self.fail(
                "new German in comments / docstrings (file: found, stock of "
                f"24.12.2026): {more}\nAll of these files' places, old and new:\n"
                f"{lines}\nTranslate the new ones; the stock is no place to add "
                "to. If the German IS the subject matter (a quoted recording, a "
                "linguistic example), add the file to ALLOWED_PROSE with the reason."
            )

    def test_the_stock_lets_nothing_new_through(self):
        """The falsifier of the stock: one more in a listed file, and one in a
        file the list does not know, are both named; fewer is no failure."""
        root = "/r"
        hit = lambda f: (f"/r/{f}", 1, "Runde", "eine Runde")  # noqa: E731
        stock = {"a.py": 2, "b.py": 1}
        self.assertEqual(over_stock([hit("a.py")], root, stock), {})
        self.assertEqual(
            over_stock([hit("a.py")] * 3 + [hit("sub/c.py")], root, stock),
            {"a.py": (3, 2), "sub/c.py": (1, 0)},
        )

    def test_the_prose_scanner_finds_a_planted_island(self):
        """The falsifier. A widened scan that cannot fail widens nothing."""
        import tempfile

        src = (
            '"""Modul-Docstring ueber die Gruppe."""\n'  # codespell:ignore
            "# ein deutscher Kommentar ueber Raenge\n"
            "X = 1\n"
        )
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "planted.py"), "w") as fh:
                fh.write(src)
            hits = scan_tree_prose(d)
        self.assertEqual(len(hits), 2, hits)
        self.assertEqual({h[2] for h in hits}, {"Gruppe", "Raenge"})

    def test_a_quoted_code_value_is_exempt_and_quoted_prose_is_not(self):
        """The backtick exemption is narrow: a German word in backticks passes only when the code itself uses it as a
        string value; German prose that merely sits in backticks is still found."""
        import tempfile

        src = (
            'STATUS = "nicht gemessen"\n'
            "# a node without a value is ``nicht gemessen``\n"
            "# the formula ``Puffer x Zeile``\n"
        )
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "planted.py"), "w") as fh:
                fh.write(src)
            hits = scan_tree_prose(d)
        self.assertEqual([h[2] for h in hits], ["Puffer"], hits)

    def test_the_planted_island_is_invisible_to_the_string_scanner(self):
        """Proof the two scopes really differ, so neither can later be deleted
        on the grounds that the other covers it."""
        import tempfile

        src = "# ein deutscher Kommentar ueber Raenge\nX = 1\n"
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "planted.py"), "w") as fh:
                fh.write(src)
            self.assertEqual(scan_tree(d), [])
            self.assertEqual(len(scan_tree_prose(d)), 1)

    def test_every_prose_allowlist_entry_carries_a_reason(self):
        for path, reason in sorted(ALLOWED_PROSE.items()):
            with self.subTest(path=path):
                self.assertGreater(
                    len(reason), 20, f"{path}: allowlisted without a real reason"
                )

    def test_the_prose_allowlist_files_still_exist(self):
        """An allowlist entry outliving its file silently widens the exemption
        the next time that path is recreated."""
        root = os.path.dirname(SRT_ROOT)
        for path in sorted(ALLOWED_PROSE):
            with self.subTest(path=path):
                self.assertTrue(os.path.isfile(os.path.join(root, path)), path)


class TestNoGermanInUserFacingStrings(CustomTestCase):
    def test_the_srt_tree_is_clean(self):
        hits = scan_tree(SRT_ROOT)
        if hits:
            lines = "\n".join(
                f"  {p}:{ln}  [{w}]  {t}" for p, ln, w, t in sorted(hits)
            )
            self.fail(
                f"{len(hits)} user-facing string(s) still contain German:\n{lines}\n"
                "Translate them, or -- if the German is deliberate, as in a "
                "multilingual benchmark prompt -- add the file to ALLOWED with "
                "the reason."
            )

    def test_the_scanner_finds_a_planted_remnant(self):
        """The falsifier. A scan that cannot fail is worse than no scan.

        A strand-by-strand translation missed a file; a
        test that silently matched nothing would repeat that at one remove.
        """
        import tempfile

        src = (
            "import logging\n"
            "logger = logging.getLogger(__name__)\n"
            "def f():\n"
            '    """Ein deutscher Docstring, der nicht zaehlt."""\n'
            '    raise ValueError("the PD lane cannot share the Verband\'s bytes")\n'
        )
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "planted.py"), "w") as fh:
                fh.write(src)
            hits = scan_tree(d)
        self.assertEqual(len(hits), 1, hits)
        self.assertEqual(hits[0][2], "Verband")

    def test_the_scanner_ignores_comments_and_docstrings(self):
        """Out of scope by decision, not by accident -- pinned so a later
        widening is a deliberate act."""
        import tempfile

        src = (
            '"""Modul-Docstring: diese Gruppe ist nicht uebersetzt."""\n'  # codespell:ignore
            "# ein deutscher Kommentar ueber Raenge\n"
            "X = 1\n"
        )
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "prose.py"), "w") as fh:
                fh.write(src)
            self.assertEqual(scan_tree(d), [])

    def test_english_gross_is_not_a_false_positive(self):
        """"BAR1 gross size" is English and correct; a word list that fired on
        it would be ignored within a week."""
        import tempfile

        src = (
            "import logging\n"
            "logger = logging.getLogger(__name__)\n"
            'logger.warning("could not get BAR1 gross size from sysfs (%r)", 1)\n'
        )
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "ok.py"), "w") as fh:
                fh.write(src)
            self.assertEqual(scan_tree(d), [])


if __name__ == "__main__":
    unittest.main()
