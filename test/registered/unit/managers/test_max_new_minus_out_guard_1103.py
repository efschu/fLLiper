"""Byte-identical admission arithmetic insurance for an unset max_new_tokens.

On the API path ``max_new_tokens=None`` does NOT reach the scheduler: every
entry of ``handle_generate_request`` runs ``init_req_max_new_tokens`` before
the queue (scheduler.py: None -> a bounded number), so on that path the guard
is byte-identical insurance and has no reachable case. It speaks up only for
direct construction of a Req (tests, tools). These tests pin the helper's
arithmetic AND that both admission sites actually call it -- so the second
normalisation site can never drift back to the bare subtraction unnoticed."""
import inspect
import os
import types

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

from flliper.srt.managers import schedule_policy as sp  # noqa: E402


def _req(mx, out):
    return types.SimpleNamespace(
        sampling_params=types.SimpleNamespace(max_new_tokens=mx), output_ids=out
    )


def test_helper_priced_and_byte_identical_for_normalised():
    assert sp._max_new_minus_out(_req(None, [])) == sp._MAX_NEW_UNSET
    assert sp._max_new_minus_out(_req(120, None)) == 120
    assert sp._max_new_minus_out(_req(120, [1, 2, 3])) == 117


def test_both_admission_sites_go_through_the_guard():
    src = inspect.getsource(sp)
    n_helper = src.count("_max_new_minus_out(")
    # one definition + the running-offset site + the admission max_new site
    assert n_helper >= 3
    bare = src.count(
        "req.sampling_params.max_new_tokens - len(req.output_ids)"
    )
    assert bare == 0
