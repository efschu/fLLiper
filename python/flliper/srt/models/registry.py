# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/v0.6.4.post1/vllm/model_executor/models/registry.py

import importlib
import logging
import os
import pkgutil
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import AbstractSet, Dict, List, Optional, Tuple, Type, Union

import torch.nn as nn

from flliper.srt.environ import envs

logger = logging.getLogger(__name__)


#: 0 = every rank imports every model of the package at once, as it was (235 modules, 65 MiB of private memory and 3.4 s a process)
ENV_LAZY = "FLLIPER_LAZY_MODEL_REGISTRY"
_ENTRY = re.compile(r"^EntryClass\s*(?::[^=\n]+)?=\s*(\[[^\]]*\]|\w+)", re.M)


class _Models(dict):
    """``{architecture: class}``. An architecture that is only indexed (:func:`index_model_classes`) gets its module imported when somebody asks for it by name;
    a module that cannot be imported is named in the log and gone, as in :func:`import_model_classes`."""

    def __init__(self):
        super().__init__()
        self.indexed: Dict[str, str] = {}

    def __contains__(self, arch) -> bool:
        if not super().__contains__(arch) and arch in self.indexed:
            name = self.indexed[arch]
            for a in [a for a, n in self.indexed.items() if n == name]:
                del self.indexed[a]
            try:
                self.update({a: c for a, c in _entries(importlib.import_module(name)) if not super(_Models, self).__contains__(a)})
            except Exception as e:
                logger.warning(f"Ignore import error when loading {name}: {e}")
        return super().__contains__(arch)

    def __missing__(self, arch):
        if arch in self:
            return super().__getitem__(arch)
        raise KeyError(arch)

    def get(self, arch, default=None):
        return super().__getitem__(arch) if arch in self else default

    def names(self) -> AbstractSet[str]:
        return super().keys() | self.indexed.keys()


@dataclass
class _ModelRegistry:
    # Keyed by model_arch
    models: Dict[str, Union[Type[nn.Module], str]] = field(default_factory=_Models)

    def index(self, package_name: str):
        """Register what the package has without importing it."""
        self.models.indexed.update(index_model_classes(package_name))

    def register(
        self, package_name: str, overwrite: bool = False, strict: bool = False
    ):
        new_models = import_model_classes(package_name, strict=strict)
        if overwrite:
            self.models.update(new_models)
        else:
            for arch, cls in new_models.items():
                if arch in self.models:
                    raise ValueError(
                        f"Model architecture {arch} already registered. Set overwrite=True to replace."
                    )
                self.models[arch] = cls

    def get_supported_archs(self) -> AbstractSet[str]:
        return self.models.names()

    def _raise_for_unsupported(self, architectures: List[str]):
        all_supported_archs = self.get_supported_archs()

        if any(arch in all_supported_archs for arch in architectures):
            raise ValueError(
                f"Model architectures {architectures} failed "
                "to be inspected. Please check the logs for more details."
            )

        raise ValueError(
            f"Model architectures {architectures} are not supported for now. "
            f"Supported architectures: {all_supported_archs}"
        )

    def _try_load_model_cls(self, model_arch: str) -> Optional[Type[nn.Module]]:
        if model_arch not in self.models:
            return None

        return self.models[model_arch]

    def _normalize_archs(
        self,
        architectures: Union[str, List[str]],
    ) -> List[str]:
        if isinstance(architectures, str):
            architectures = [architectures]
        if not architectures:
            logger.warning("No model architectures are specified")

        # filter out support architectures
        normalized_arch = list(
            filter(lambda model: model in self.models, architectures)
        )

        # make sure Transformers backend is put at the last as a fallback
        if len(normalized_arch) != len(architectures):
            normalized_arch.append("TransformersForCausalLM")
        return normalized_arch

    def resolve_model_cls(
        self,
        architectures: Union[str, List[str]],
    ) -> Tuple[Type[nn.Module], str]:
        architectures = self._normalize_archs(architectures)

        for arch in architectures:
            model_cls = self._try_load_model_cls(arch)
            if model_cls is not None:
                return (model_cls, arch)

        return self._raise_for_unsupported(architectures)


def _entries(module) -> List[Tuple[str, Type[nn.Module]]]:
    entry = getattr(module, "EntryClass", None)
    return [] if entry is None else [(c.__name__, c) for c in (entry if isinstance(entry, list) else [entry])]


@lru_cache()
def index_model_classes(package_name: str) -> Dict[str, str]:
    """``{architecture: module name}``, read from the ``EntryClass = ...`` line of every source file of the package; imports none of them."""
    out: Dict[str, str] = {}
    package = importlib.import_module(package_name)
    for finder, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        short = name.split(".")[-1]
        if ispkg or short in envs.FLLIPER_DISABLED_MODEL_ARCHS.get():
            continue
        with open(os.path.join(finder.path, short + ".py"), encoding="utf-8") as f:
            m = _ENTRY.search(f.read())
        for arch in re.findall(r"\w+", re.sub(r"#.*", "", m.group(1))) if m else ():
            assert arch not in out, f"Duplicated model implementation for {arch}"
            out[arch] = name
    return out


@lru_cache()
def import_model_classes(package_name: str, strict: bool = False):
    model_arch_name_to_cls = {}
    package = importlib.import_module(package_name)
    for _, name, ispkg in pkgutil.iter_modules(package.__path__, package_name + "."):
        if not ispkg:
            if name.split(".")[-1] in envs.FLLIPER_DISABLED_MODEL_ARCHS.get():
                logger.debug(f"Skip loading {name} due to FLLIPER_DISABLED_MODEL_ARCHS")
                continue

            try:
                module = importlib.import_module(name)
            except Exception as e:
                if strict:
                    raise
                logger.warning(f"Ignore import error when loading {name}: {e}")
                continue
            for arch, cls in _entries(module):  # one class or a list of them
                assert arch not in model_arch_name_to_cls, f"Duplicated model implementation for {arch}"
                model_arch_name_to_cls[arch] = cls

    return model_arch_name_to_cls


ModelRegistry = _ModelRegistry()
if os.environ.get(ENV_LAZY, "1").strip().lower() in ("0", "false", "off", "no"):
    ModelRegistry.register("flliper.srt.models")
else:
    ModelRegistry.index("flliper.srt.models")

if external_pkg := envs.FLLIPER_EXTERNAL_MODEL_PACKAGE.get():
    ModelRegistry.register(external_pkg, overwrite=True)
