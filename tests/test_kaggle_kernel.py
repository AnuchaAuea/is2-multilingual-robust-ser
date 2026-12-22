"""The notebook pushed to Kaggle by CI must run only what the chosen mode needs."""

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load():
    path = ROOT / "scripts" / "prepare_kaggle_kernel.py"
    spec = importlib.util.spec_from_file_location("prepare_kaggle_kernel", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _code(notebook: dict) -> str:
    return "\n".join("".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code")


def test_modes_never_run_clean_and_pin_the_commit():
    module = _load()
    notebook = json.loads((ROOT / module.NOTEBOOK).read_text(encoding="utf-8"))

    robust = _code(module.build_notebook(notebook, "robust", "abc123"))
    smoke = _code(module.build_notebook(notebook, "smoke", "abc123"))

    for code in (robust, smoke):
        assert '"checkout", "-q", "abc123"' in code
        assert "outputs/model1_clean" not in code.split("upload_file")[0]
        assert "--max-samples 16" in code
    assert "RUN_ROBUST = True" in robust and "upload_file" in robust
    assert "RUN_ROBUST" not in smoke and "upload_file" not in smoke


def test_hf_token_is_injected_only_when_given():
    module = _load()
    notebook = json.loads((ROOT / module.NOTEBOOK).read_text(encoding="utf-8"))

    without = _code(module.build_notebook(notebook, "smoke", "abc123"))
    injected = _code(module.build_notebook(notebook, "smoke", "abc123", "hf_dummy"))

    assert module.TOKEN_LOOKUP in without
    assert 'hf_token = "hf_dummy"' in injected and module.TOKEN_LOOKUP not in injected
