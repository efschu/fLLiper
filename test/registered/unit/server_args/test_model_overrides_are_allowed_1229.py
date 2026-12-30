# SPDX-License-Identifier: Apache-2.0
"""What a model sets in the server's arguments has to be a field a model may set (``Arg(resolvable=True)``). The check stands only in front of real ServerArgs: with a stand-in the model's word is
taken as it is, and a start whose setting asks for one more field ends after some seconds with "not model-overridable", as DeepSeek-V4.1's with several places did."""
import ast
import inspect
import textwrap
import types

import pytest

from flliper.srt.arg_groups import overrides as O
from flliper.srt.arg_groups.arg_utils import resolvable_fields
from flliper.srt.server_args import ServerArgs
from flliper.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")
MAY = resolvable_fields(ServerArgs)


def declared(f):
    """The fields a function may answer with: the keys of the dicts it returns, in a literal, one by one or by update."""
    t, out = ast.parse(textwrap.dedent(inspect.getsource(f))), set()
    literal = lambda d: {k.value for k in d.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)}
    names = {n.value.id for n in ast.walk(t) if isinstance(n, ast.Return) and isinstance(n.value, ast.Name)}
    for n in ast.walk(t):
        if isinstance(n, ast.Return) and isinstance(n.value, ast.Dict):
            out |= literal(n.value)
            names |= {v.id for k, v in zip(n.value.keys, n.value.values) if k is None and isinstance(v, ast.Name)}
    for n in ast.walk(t):
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            for x in n.targets if isinstance(n, ast.Assign) else [n.target]:
                if isinstance(x, ast.Name) and x.id in names and isinstance(n.value, ast.Dict):
                    out |= literal(n.value)
                if isinstance(x, ast.Subscript) and isinstance(x.value, ast.Name) and x.value.id in names and isinstance(x.slice, ast.Constant):
                    out.add(x.slice.value)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "update" and isinstance(n.func.value, ast.Name) and n.func.value.id in names:
            out |= {k.arg for k in n.keywords if k.arg} | {w for a in n.args if isinstance(a, ast.Dict) for w in literal(a)}
    return out


#: every function of the module that answers for a model
MODELS = {n: f for n, f in vars(O).items() if inspect.isfunction(f) and f.__module__ == O.__name__ and n.startswith("_") and list(inspect.signature(f).parameters)[:2] == ["server_args", "hf_config"]}


def test_the_reading_finds_what_is_declared():
    assert declared(O._deepseek_v41_overrides) == {"page_size", "prefill_max_requests"}
    assert len(MODELS) > 10 and "_deepseek_v41_overrides" in MODELS


#: known, and on hardware nobody here has: {function: its field}
NOT_YET = {"_minimax_m3_overrides": {"enable_aiter_allreduce_fusion", "disable_custom_all_reduce"}}


@pytest.mark.parametrize("name", sorted(MODELS))
def test_every_field_a_model_sets_may_be_set(name):
    assert not declared(MODELS[name]) - MAY - NOT_YET.get(name, set()), "a start with this setting ends with 'not model-overridable'"


CFG = types.SimpleNamespace(text_config=dict(compress_ratios=[2, 2, 2, 2], kv_source_layer_ids=[0, 1, 2, 3]), vision_config=None)


@pytest.mark.parametrize("seats, whole", [(1, False), (4, False), (4, True)])
def test_deepseek_v41_starts_with_several_places(seats, whole):
    """MUTANT (the field not resolvable): the start with one place goes on, the one with four ends here."""
    a = ServerArgs(model_path="dummy", max_running_requests=seats, disable_radix_cache=whole)
    said = O._deepseek_v41_overrides(a, CFG)
    O.validate_declarations(a, [("DeepseekV41ForCausalLM", said)])
    assert said.get("prefill_max_requests") == (1 if seats > 1 else None) and said.get("page_size") == (None if whole else 2)
    with pytest.raises(ValueError, match="not model-overridable"):
        O.validate_declarations(a, [("x", {"no_such_field": 1})])
