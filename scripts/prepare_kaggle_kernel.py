#!/usr/bin/env python3
"""Build the folder that `kaggle kernels push` uploads, from the Kaggle training notebook."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

NOTEBOOK = Path("notebooks/kaggle_train_model1.ipynb")
MODES = ("smoke", "robust")
TOKEN_LOOKUP = 'UserSecretsClient().get_secret("HF_TOKEN")'


def _source(cell: dict) -> str:
    return "".join(cell["source"])


def _is_clean_run(source: str) -> bool:
    return "/kaggle/working/outputs/model1_clean" in source and "upload_file" not in source


def _find_one(cells: list[dict], marker: str) -> dict:
    found = [c for c in cells if c["cell_type"] == "code" and marker in _source(c)]
    if len(found) != 1:
        raise SystemExit(f"Expected one notebook cell containing {marker!r}, found {len(found)}")
    return found[0]


def build_notebook(notebook: dict, mode: str, commit: str, hf_token: str = "") -> dict:
    """Return a copy of the notebook pinned to `commit` that runs only what `mode` needs.

    A non-empty `hf_token` replaces the Kaggle Secrets lookup, which the API cannot set up.
    It ends up in the source of the pushed notebook, so that notebook must stay private.
    """
    nb = json.loads(json.dumps(notebook))
    cells = nb["cells"]

    setup = _find_one(cells, "git clone")
    pinned = _source(setup).replace(
        "os.chdir(repo_dir)\n",
        "os.chdir(repo_dir)\n"
        "import subprocess\n"
        f'subprocess.run(["git", "checkout", "-q", "{commit}"], check=True)\n',
    )
    if pinned == _source(setup):
        raise SystemExit("Setup cell no longer has 'os.chdir(repo_dir)'; cannot pin the commit")
    if hf_token:
        if TOKEN_LOOKUP not in pinned:
            raise SystemExit("Setup cell no longer reads HF_TOKEN from Kaggle Secrets")
        pinned = pinned.replace(TOKEN_LOOKUP, json.dumps(hf_token))
    setup["source"] = pinned

    robust = _find_one(cells, "RUN_ROBUST = False")
    upload = _find_one(cells, "upload_file")

    # The clean cells are dropped in every mode, so an API run never replaces the clean checkpoint.
    clean = [c for c in cells if c["cell_type"] == "code" and _is_clean_run(_source(c))]
    if len(clean) != 2:
        raise SystemExit(f"Expected the clean train and evaluate cells, found {len(clean)}")
    drop = list(clean)

    if mode == "robust":
        robust["source"] = _source(robust).replace("RUN_ROBUST = False", "RUN_ROBUST = True")
    else:
        drop += [robust, upload]
    nb["cells"] = [c for c in cells if all(c is not d for d in drop)]

    # Kaggle keeps everything under /kaggle/working as output; leave only reports and checkpoints.
    nb["cells"].append(
        {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": 'import shutil\nos.chdir("/kaggle/working")\nshutil.rmtree(repo_dir)\n',
        }
    )
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return nb


def kernel_metadata(owner: str, slug: str) -> dict:
    return {
        "id": f"{owner}/{slug}",
        "title": slug,
        "code_file": "notebook.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--owner", required=True, help="Kaggle username")
    parser.add_argument("--slug", default="is2-train-model1", help="Kaggle notebook slug")
    parser.add_argument("--commit", required=True, help="Pushed commit the run checks out")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "notebook.ipynb").write_text(
        json.dumps(
            build_notebook(notebook, args.mode, args.commit, os.environ.get("HF_TOKEN", "")),
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (args.output_dir / "kernel-metadata.json").write_text(
        json.dumps(kernel_metadata(args.owner, args.slug), indent=2), encoding="utf-8"
    )
    print(f"Prepared {args.mode} run for {args.owner}/{args.slug} in {args.output_dir}")


if __name__ == "__main__":
    main()
