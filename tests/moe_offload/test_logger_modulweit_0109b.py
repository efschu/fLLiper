"""#109b: der #109-Pfad requires einen MODUL-weiten logger.

fnFL2w61 starb mit `NameError: name 'logger' is not defined` in
`presplit_expert_offload_after_repack` -- nachdem #112/4 den Rang
ueberhaupt erst bis dorthin gebracht hatte. `logger` war nur LOKAL in
einer anderen Funktion gebunden.
"""
import logging

from flliper.srt.layers.moe import expert_offload as eo


def test_logger_ist_modulweit():
    assert isinstance(getattr(eo, "logger", None), logging.Logger)


def test_109_path_finds_it():
    """The call stands in a function WITHOUT its own logger binding --
    it resolves against the module, or it throws at the metal."""
    import inspect

    src = inspect.getsource(eo.presplit_expert_offload_after_repack)
    assert "logger." in src, "the path no longer logs -- test outdated?"
    # no local binding in this function: then the module MUST have it
    if "logger = " not in src:
        assert isinstance(eo.logger, logging.Logger)
