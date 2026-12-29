"""Every module can be imported without a GPU."""
import importlib
from pathlib import Path

import pytest

import olmo

DEMOS = ("test_molmoact",)  # scripts that load a checkpoint when imported


def modules():
    # olmo/hf_model, olmo/vllm and a few others have no __init__.py, so walk the folders instead of the packages
    root = Path(olmo.__file__).parent
    for path in sorted(root.rglob("*.py")):
        if path.stem in DEMOS:
            continue
        parts = path.relative_to(root.parent).with_suffix("").parts
        yield ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


@pytest.mark.parametrize("name", list(modules()))
def test_import(name):
    if name.startswith("olmo.vllm"):
        pytest.importorskip("vllm")
    importlib.import_module(name)
