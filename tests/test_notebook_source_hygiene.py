"""Regression checks for executing notebooks before committing them."""

import importlib.util
import json
from pathlib import Path
import subprocess

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "notebook_preparation", ROOT / "scripts/prepare_analysis_notebooks.py"
)
PREPARATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PREPARATION)


def notebook():
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {"custom": "keep"},
        "cells": [
            {"cell_type": "markdown", "source": ["Verified result table"], "metadata": {}},
            {
                "cell_type": "code",
                "source": ["raise RuntimeError('must still fail when executed')"],
                "metadata": {"tags": ["analysis"]},
                "execution_count": None,
                "outputs": [],
            },
        ],
    }


def write_pair(root, value):
    for relative in PREPARATION.NOTEBOOKS:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")


@pytest.mark.parametrize("artifact", ["outputs", "count", "timing", "widgets"])
def test_check_rejects_execution_artifacts_without_rewriting(tmp_path, capsys, artifact):
    value = notebook()
    cell = value["cells"][1]
    if artifact == "outputs":
        cell["outputs"] = [{"output_type": "error", "ename": "RuntimeError"}]
    elif artifact == "count":
        cell["execution_count"] = 1
    elif artifact == "timing":
        cell["metadata"]["execution"] = {"started": "example"}
    else:
        value["metadata"]["widgets"] = {"state": "example"}
    write_pair(tmp_path, value)
    before = [(tmp_path / p).read_bytes() for p in PREPARATION.NOTEBOOKS]
    assert not PREPARATION.prepare(tmp_path)
    assert "--write" in capsys.readouterr().out
    assert before == [(tmp_path / p).read_bytes() for p in PREPARATION.NOTEBOOKS]


def test_cleanup_backs_up_exact_bytes_preserves_source_and_is_idempotent(tmp_path):
    value = notebook()
    value["cells"][1].update(execution_count=4, outputs=[{"output_type": "stream", "text": "x"}])
    value["cells"][1]["metadata"]["execution"] = {"started": "example"}
    value["metadata"]["widgets"] = {"state": "example"}
    write_pair(tmp_path, value)
    original = (tmp_path / PREPARATION.NOTEBOOKS[0]).read_bytes()
    assert PREPARATION.prepare(tmp_path, write=True)
    assert PREPARATION.prepare(tmp_path)
    for relative in PREPARATION.NOTEBOOKS:
        clean = json.loads((tmp_path / relative).read_bytes())
        assert [c["source"] for c in clean["cells"]] == [c["source"] for c in value["cells"]]
        assert clean["cells"][1]["metadata"] == {"tags": ["analysis"]}
        assert clean["metadata"] == {"custom": "keep"}
        with pytest.raises(RuntimeError, match="must still fail"):
            exec("".join(clean["cells"][1]["source"]))
    backups = list((tmp_path / "data").rglob("*.ipynb"))
    assert len(backups) == 2 and all(p.read_bytes() == original for p in backups)
    assert PREPARATION.prepare(tmp_path, write=True)
    assert len(list((tmp_path / "data").rglob("*.ipynb"))) == 2


def test_staged_check_reads_index_not_unstaged_worktree(tmp_path):
    def git(*args):
        return subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init")
    dirty = notebook()
    dirty["cells"][1]["execution_count"] = 2
    write_pair(tmp_path, dirty)
    git("add", "notebooks")
    write_pair(tmp_path, notebook())
    assert PREPARATION.prepare(tmp_path)
    assert not PREPARATION.prepare(tmp_path, staged=True)
    git("add", "notebooks")
    write_pair(tmp_path, dirty)
    assert PREPARATION.prepare(tmp_path, staged=True)
    assert not PREPARATION.prepare(tmp_path)


def test_staged_cleanup_is_not_allowed(tmp_path):
    with pytest.raises(ValueError, match="Cannot rewrite the Git index"):
        PREPARATION.prepare(tmp_path, write=True, staged=True)
