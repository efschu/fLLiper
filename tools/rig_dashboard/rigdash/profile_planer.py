"""AP-H1 (plan Profil-Planer 06.10., row AP-H part 1): the DATA of the one page "Profil-Planer".

The dashboard computes nothing (R1): this file only holds what the page displays and does not come from the profile itself -- the four operating forms with
one explanatory sentence each, the sections A (split), B (KV), C (experts) with the names of their values (wireframe ``dash-wireframe-eine-seite-1005``
section 5), the dual ENV table (plan 4c addenda) with default values and the limits of the controllers.  ``ProfileEditor.list()``
returns this as ``planer``; ``static/profile_planer.js`` draws it.

Every sentence of the operating forms and of the dual table stands in a source (plan R2/R3, catalog text of ``--d-only`` and ``--dual-layout``,
``pdflip/dual_green.py``, ``pdflip/dual_share.py``); the default values of the dual table are checked by ``test_profile_planer_aph1_1006`` against the source text.
What is not evidenced does not stand here.
"""

from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional

SCHEMA = "flliper.planer-ui/1"

#: Operating mode of the page -> name of the form in ``ProfileEditor.propose`` (AP-D: ``flip``/``tp`` oracle, ``dual`` AP-E oracle + dual fit, ``single`` AP-F planer computation)
FORM_BACKEND = {"single": "single", "tp": "tp", "flip": "flip", "dual": "dual", "formhp": "formhp"}

#: the four forms (plan R2); ``n_min``/``n_max`` = allowed card count (R2: single card N=1, the rest N>=2; topology.py MIN_CARDS)
FORMS: List[Dict[str, Any]] = [
    {"id": "single", "name": "Single card", "n_min": 1, "n_max": 1,
     "satz": "One card, one rank: the normal server without the pdflip launcher, for example a laptop. The proposal there is a planner calculation, not a launcher run.",
     "quelle": "PLAN-PROFIL-PLANER-1006 R2 and R5b"},
    {"id": "tp", "name": "TP only", "n_min": 2, "n_max": None,
     "satz": "Only the decode group D: all cards work as one tensor-parallel group, without a prefill group, without switching and without a front (flag --d-only, from two cards).",
     "quelle": "Catalog text of --d-only"},
    {"id": "flip", "name": "Flip PP/TP", "n_min": 2, "n_max": None,
     "satz": "The standard form: the same cards work alternately as prefill group P (pipeline, reads the long input text) and as decode group D (tensor-parallel, computes the answer); the server switches between the two (from two cards).",
     "quelle": "PLAN-PROFIL-PLANER-1006 R2; glossary of the catalog (P, D, flip)"},
    {"id": "dual", "name": "Dual PP/TP", "n_min": 2, "n_max": None,
     "satz": "P (pipeline) and D (tensor-parallel) are awake at the same time, on the same cards; the front never switches (flag --dual-layout, from two cards, only in the 27B tree).",
     "quelle": "PLAN-PROFIL-PLANER-1006 R2 and R3; catalog text of --dual-layout"},
    # formhp-planer-1026: Form B -- the planner computation is pdflip/propose_formhp.propose_formhp (the boot plan every Form B rank
    # solves), served by the oracle worker as form "formhp" (propose_verdict.run_propose_formhp). BootInputs is a 3-card plan.
    {"id": "formhp", "name": "Form B (host + peers)", "n_min": 3, "n_max": 3,
     "satz": "One card is the attention host (all heads, dense weights, KV and GDN state), the other cards hold only experts and answer "
             "the host's exchange; the coldest experts live in host RAM. One group, no flip, no front (flag --formhp, three cards).",
     "quelle": "nf-formb-design-1025.md (E1, C2, WP10); pdflip/propose_formhp.py (formhp-planer-1026)"},
]

#: the sections of the page and the names of their values (Wireframe section 5; each name stands in the Catalog, ``test_profile_planer_aph1_1006``)
SECTIONS: List[Dict[str, Any]] = [
    {"id": "A", "title": "A  Split across the cards",
     "satz": "How the model is distributed across the cards: layers per card (prefill), weights per card (decode), memory budget and memory items (foreign context, non-torch, reserves, L15, extend trim) per card.",
     "namen": ["--pp-size", "--tp-size", "--pp-stage-ratio", "--pp-attn-stage-ratio", "--pp-layer-ratio", "--pp-layer-set", "--pp-solve-objective",
               "--pp-solve-pool-floor", "--pp-solve-cut", "--pp-cut-expert-device-fraction", "--pp-cut-expert-lru-rows", "--p-layer-split",
               "--p-attn-head-split", "--rank-gpu-id", "--rank-gpu-memory-mib", "--rank-role", "--rank-tp-ratio", "--rank-mlp-ratio",
               "--rank-moe-ratio", "--rank-vocab-ratio", "--rank-user-reserve-mib", "--rank-auto-reserve-mib", "--user-reserve-mib",
               "--d-tp-objective",
               # Positional per-card vectors of the launcher (POSITIONAL_VECTOR_FLAGS/-TOKENS, launcher.py): memory items per card, release profiles nf*/27b* set them
               "--d-foreign-context-mib", "--d-nontorch-mib", "--d-reserve-mib", "--pp-cut-reserve-mib",
               "FLLIPER_PDFLIP_L15_MIB", "FLLIPER_PDFLIP_EXTEND_TRIM_MIB"]},
    {"id": "B", "title": "B  KV: heads, token shares, DCP",
     "satz": "Where the KV cache lives: how many tokens per card, whether uneven DCP applies. The KV heads per rank are derived and only a display.",
     "namen": ["--dcp-size", "--uneven-dcp", "--uneven-dcp-weighted", "--rank-kv-ratio", "FLLIPER_UNEVEN_TOKEN_VECTOR", "--uneven-token-vector",
               "--d-uneven-token-vector", "--d-kv-token-cut", "--d-token-placement", "--kv-reshard-vectors"]},
    {"id": "C", "title": "C  Experts (MoE)",
     "satz": "How many experts per card are in VRAM and how the experts are distributed (effective only for MoE models).",
     "namen": ["--rank-moe-resident-fraction", "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION", "FLLIPER_UNEVEN_MOE_EXPERT_SHARD", "FLLIPER_UNEVEN_MOE_VECTOR",
               "FLLIPER_MOE_SCRATCH_SLOTS", "--expert-placement-override"]},
]

#: the dual-ENV table (plan 4c).  Names from ``pdflip/dual_green.py`` (``GreenConfig.from_env``: ``ENV_PREFIX + "GREEN_" + "TABLE"``), ``pdflip/dual_share.py``
#: (``STARVE_AGE_S``, ``STARVE_MAX_RUNG``) and ``environ.py`` (``FLLIPER_PDFLIP_DUAL_GRANT_RETRY_MS``).  Default values from the source text, evidence per row.
DUAL_ENV = {
    "table": "FLLIPER_PDFLIP_DUAL_SHARE_GREEN_TABLE",
    "starve_age": "FLLIPER_PDFLIP_DUAL_SHARE_STARVE_AGE_S",
    "starve_max": "FLLIPER_PDFLIP_DUAL_SHARE_STARVE_MAX_RUNG",
    "retry": "FLLIPER_PDFLIP_DUAL_GRANT_RETRY_MS",
    "rungs": "FLLIPER_PDFLIP_DUAL_SHARE_RUNGS",
}
DUAL = {
    "env": DUAL_ENV,
    #: ShareConfig.rungs (dual_share.py:139): stage k = Ps share rungs[k]
    "rungs_default": [1.0, 0.75, 0.5, 0.25],
    #: GreenConfig.table (dual_green.py:1071), as text in the format of ``from_env``: "bs<=:stage tau low:stage tau high;..."
    "table_default": "2:1:0;4:2:1;1000000000:3:2",
    #: a threshold from this size on shows the page as "all larger" (the code names a threshold from 10**8 on "inf", dual_green.py:1221; its default and the release profiles take 10**9)
    "table_unbegrenzt": 100000000,
    "starve_age_default": 60.0,         # dual_share.py:157
    "starve_max_default": 1,            # dual_share.py:158
    "retry_default": 0,                 # environ.py:684 (0 = aus)
    "quelle": {"table": "dual_green.py:1071 (default), :1097 (format), :1204-1224 (entry rung), :1255-1256 (D empty -> rung 0)",
               "starve": "dual_share.py:157-158 (default), :414-417 (clamp); dual_green.py:1319-1322",
               "retry": "environ.py:679-684; dual_p_kv_stage.py:668-681, :893 (dual layout only, 0 = off)"},
    "texte": {
        "stufen": "Rung 0, 1, 2, 3 = P's share of the compute units of the card: 100, 75, 50, 25 percent (default of the rungs, FLLIPER_PDFLIP_DUAL_SHARE_RUNGS).",
        "tabelle": "When D decodes again after idling and no minimum rate is set, the first row whose threshold the D seats reach or exceed selects the entry rung of P: the column \"tau low\" or \"tau high\" (tau = waiting P work in seconds; high = above the upper edge, default 10 s). If D is empty (0 seats), P always stands at 100 percent. Afterwards the front readjusts to the measured D round time.",
        "klemme": "Starvation clamp: if the oldest P request waits longer than the set seconds, P's rung is limited to at most the clamp rung, whatever the table says. The lowest rung of the ladder (3) switches the clamp off.",
        "retry": "Waiting P requests otherwise ask for KV space in every scheduler round (code default 0 = busy loop, ticket #1530). With N greater than 0 they ask at most every N milliseconds, immediately on a change in the card ledger.",
        "nur_dual": "All four values act only in the dual layout. The table acts only with --dual-priority dynamic, --dual-share-actuators green and --dual-green-ladder on.",
    },
}

GOALS = {"seats": [1, 256], "kv_tokens": [1024, 8 << 20], "context_presets": [32768, 65536, 131072, 262144]}


#: Positionale Vektoren des Launchers (launcher.py:5964-5973 POSITIONAL_VECTOR_FLAGS = Flag-dest-Namen, POSITIONAL_VECTOR_TOKENS = --extra-/--env-Tokens;
#: a test reads both tuples from the source and compares).  One rank per entry; the launcher refuses such a vector if the number does not fit the inventory.
#: This is the FULL list of the launcher; what is drawn is it minus LAUNCHER_NICHT_JE_KARTE (see below).
POSITIONAL_FLAGS_ALL = ["--d-foreign-context-mib", "--d-nontorch-mib", "--pp-stage-ratio", "--pp-attn-stage-ratio", "--pp-cut-expert-device-fraction",
                        "--pp-cut-expert-lru-rows", "--user-reserve-mib", "--d-reserve-mib", "--pp-cut-reserve-mib", "--d-reshard-presets", "--p-barlink-bar1-window-mib"]
POSITIONAL_TOKENS_ALL = ["--rank-role", "--rank-tp-ratio", "--rank-moe-ratio", "--rank-moe-resident-fraction", "--rank-user-reserve-mib", "--rank-gpu-memory-mib",
                         "--pp-stage-ratio", "--pp-attn-stage-ratio", "FLLIPER_MOE_SCRATCH_SLOTS", "FLLIPER_MOE_RESIDENT_EXPERT_FRACTION", "FLLIPER_PDFLIP_L15_MIB",
                         "FLLIPER_PDFLIP_EXTEND_TRIM_MIB"]
#: From the launcher's POSITIONAL list, which its topology probe does NOT count as a vector per card (launcher.py:6319-6328 _TOPOLOGY_VECTOR_FLAGS/-TOKENS):
#: the BAR1 window ("24,PP_0=96", code BAR1-WINDOW), the d_reshard presets (not per card) and L1.5 (own probe).  They remain text fields with catalog text.
#: A test reproduces _TOPOLOGY_VECTOR_FLAGS/-TOKENS from the launcher source and pins vector_names()/POSITIONAL_* against it.
LAUNCHER_NOT_PER_CARD = ["--p-barlink-bar1-window-mib", "--d-reshard-presets", "FLLIPER_PDFLIP_L15_MIB"]
POSITIONAL_FLAGS = [f for f in POSITIONAL_FLAGS_ALL if f not in LAUNCHER_NOT_PER_CARD]
POSITIONAL_TOKENS = [t for t in POSITIONAL_TOKENS_ALL if t not in LAUNCHER_NOT_PER_CARD]
#: Per-card vectors from sections A-C that the launcher does not carry positionally (per entry one rank or one stage per catalog text).
#: Deliberately NOT included: comma lists that are not rank vectors (--pp-layer-set, --p-layer-split, --p-attn-head-split, --kv-reshard-vectors,
#: --expert-placement-override, --d-kv-token-cut, --d-token-placement) and the dual/planner lists (--dual-share-actuators, --cuda-graph-bs ...): they stay a text field.
SECTION_VECTORS = ["--pp-layer-ratio", "--rank-gpu-id", "--rank-mlp-ratio", "--rank-vocab-ratio", "--rank-auto-reserve-mib", "--rank-kv-ratio",
                   "FLLIPER_UNEVEN_TOKEN_VECTOR", "--uneven-token-vector", "--d-uneven-token-vector", "FLLIPER_UNEVEN_MOE_VECTOR"]


#: Per RANK (not per card): ``--rank-gpu-id`` names the physical card for each tensor-parallel rank; duplicates place multiple ranks on one card
#: (catalog.json), the entry number is therefore the rank number and may differ from the card number.  The page only labels "Rang i", without card name, without sum.
RANK_VECTORS = ["--rank-gpu-id"]


def vector_names() -> List[str]:
    """The names drawn as one field per rank (each exactly once, order stable)."""
    out: List[str] = []
    for n in POSITIONAL_FLAGS + [t.rstrip("=") for t in POSITIONAL_TOKENS] + SECTION_VECTORS:
        if n not in out:
            out.append(n)
    return out


def ui_info(proposal_forms: Any = (), entries: Optional[Mapping[str, Mapping[str, Any]]] = None, oracle: bool = False, dual: bool = True) -> Dict[str, Any]:
    """The ``planer`` object of the ``list`` response.

    ``proposal_forms``: the forms that ``ProfileEditor.propose`` can do (``ProfileEditor.FORMS``); a page form with a different name gets
    ``proposal: False`` and a hint (today ``propose`` serves all four forms: ``flip``, ``tp``, ``dual``, ``single``).  ``entries``: the catalog (for text and edges of the
    dual ENV values, even if the profile does not set them).  ``oracle``: whether the oracle is configured (without it there is no proposal).
    ``dual``: whether the planner tree carries the dual form (``profil.dual_line_probe``); without it (NF line) dual appears neither in ``forms`` nor
    as a dual ENV table (no key ``dual``) in the response, ``dual_available`` states it."""
    can = set(proposal_forms or ())
    forms = []
    for f in FORMS:
        if f["id"] == "dual" and not dual:
            continue
        if f["id"] == "formhp" and "formhp" not in can:
            # formhp-planer-1026: Form B appears once the editor's propose takes it (ProfileEditor.FORMS); until then the oracle
            # worker computes it (propose_verdict.run_propose_formhp) and the page shows no form it cannot fill
            continue
        back = FORM_BACKEND[f["id"]]
        d = dict(f, backend=back, proposal=bool(oracle and back in can))
        if not d["proposal"]:
            if not oracle:
                d["note"] = "The proposal needs the oracle (launcher dry run), which is not set up in this dashboard; the values can be set by hand."
            else:
                d["note"] = "There is no proposal for this form in this version; the values can be set by hand."
        forms.append(d)
    ents = entries or {}
    out = {"schema": SCHEMA, "forms": forms, "sections": [dict(a) for a in SECTIONS], "vectors": vector_names(),
           "positional": POSITIONAL_FLAGS + [t.rstrip("=") for t in POSITIONAL_TOKENS], "per_rank": list(RANK_VECTORS), "goals": dict(GOALS), "oracle": bool(oracle),
           "dual_available": bool(dual)}
    if dual:
        tab = dict(DUAL)
        tab["values"] = {}
        for key, name in DUAL_ENV.items():
            e = ents.get(name) or {}
            tab["values"][name] = {"name": name, "rolle": key, "text": e.get("text") or "", "help": e.get("help") or "", "depends": [dict(d) for d in e.get("depends") or []],
                                  "level": e.get("level"), "gain": e.get("gain") or "", "cost": e.get("cost") or ""}
        out["dual"] = tab
    return out


def all_section_names() -> List[str]:
    """All names of sections A-C (each exactly once)."""
    return [n for a in SECTIONS for n in a["namen"]]
