"""Direction 1 research workflows."""

import sys
from types import ModuleType

from .dictionary import gates

# Older torch and joblib files store dictionary_v2.gates.Encoder by name.
# Keep that import resolvable without shipping another dictionary package.
_legacy_name = f"{__name__}.dictionary_v2"
dictionary_v2 = ModuleType(_legacy_name)
dictionary_v2.__path__ = []
dictionary_v2.gates = gates
sys.modules[_legacy_name] = dictionary_v2
sys.modules[f"{_legacy_name}.gates"] = gates
