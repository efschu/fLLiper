"""formhp-capturediag-1107: the WHOLE exception chain as one log text.

230v6a: a failed decode-graph capture logged only "capturing stream has unjoined work" -- the real error ("Cannot copy between CPU and CUDA tensors
during CUDA graph capture") sat in ``exc.__context__``. FORMHP-CAPTURE-UNWIND and FORMHP-GRAPH FALLBACK print this instead of the head alone."""

from __future__ import annotations

from typing import List, Optional

MAX_DEPTH = 6
MAX_TEXT = 300


def _one(e: BaseException, limit: int) -> str:
    s = str(e).strip()
    first = s.splitlines()[0] if s else ""
    return f"{type(e).__name__}: {first[:limit]}"


def chain_text(exc: Optional[BaseException], limit: int = MAX_TEXT, depth: int = MAX_DEPTH) -> str:
    """``Type: text`` of ``exc``, then ``[cause] ...`` for each ``__cause__`` and ``[context] ...`` for each ``__context__`` (the explicit cause
    first), cycles cut, at most ``depth`` links, each text cut to ``limit`` characters."""
    if exc is None:
        return "-"
    out: List[str] = [_one(exc, limit)]
    seen = {id(exc)}
    cur: Optional[BaseException] = exc
    while cur is not None and len(out) < depth:
        nxt, tag = (cur.__cause__, "cause") if cur.__cause__ is not None else (cur.__context__, "context")
        if nxt is None or id(nxt) in seen:
            break
        seen.add(id(nxt))
        out.append(f"[{tag}] {_one(nxt, limit)}")
        cur = nxt
    return " <- ".join(out)
