"""Check source notebooks, or explicitly archive and clear execution artifacts.

Uses only the standard library so the staged-file hook works before installing
the modeling dependencies. Never rebuilds cells or changes scientific results.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "notebooks/03_classical_models_analysis.ipynb",
    "notebooks/04_weather_mlp_analysis.ipynb",
)


def execution_issues(notebook):
    issues = []
    for index, cell in enumerate(notebook["cells"], 1):
        if cell["cell_type"] == "code":
            if cell.get("outputs"):
                issues.append(f"cell {index}: saved execution outputs")
            if cell.get("execution_count") is not None:
                issues.append(f"cell {index}: saved execution count")
            if "execution" in cell.get("metadata", {}):
                issues.append(f"cell {index}: execution timing metadata")
    if "widgets" in notebook.get("metadata", {}):
        issues.append("saved widget execution state")
    return issues


def clear_execution(notebook):
    clean = copy.deepcopy(notebook)
    clean.get("metadata", {}).pop("widgets", None)
    for cell in clean["cells"]:
        if cell["cell_type"] == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
            cell.get("metadata", {}).pop("execution", None)
    return clean


def prepare(root=ROOT, *, write=False, staged=False):
    if write and staged:
        raise ValueError("Cannot rewrite the Git index; use --write, then git add")
    root = Path(root)
    failed = False
    for relative in NOTEBOOKS:
        path = root / relative
        raw = (
            subprocess.check_output(
                ["git", "show", f":{relative}"], cwd=root
            )
            if staged else path.read_bytes()
        )
        notebook = json.loads(raw)
        issues = execution_issues(notebook)
        if not issues:
            continue
        if not write:
            failed = True
            print(f"{relative}: {'; '.join(issues)}")
            continue
        # Preserve the exact executed bytes before changing a source notebook.
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        backup = root / "data/model_outputs/analysis_notebook_checks" / (
            f"{path.stem}.before-clean-{stamp}.ipynb"
        )
        backup.parent.mkdir(parents=True, exist_ok=True)
        backup.write_bytes(raw)
        clean = clear_execution(notebook)
        path.write_bytes((json.dumps(clean, indent=1, ensure_ascii=False) + "\n").encode())
        print(f"Cleared {relative}; executed backup: {backup.relative_to(root)}")
    if failed:
        print(
            "Source notebooks must have cleared execution artifacts. Run "
            "python scripts/prepare_analysis_notebooks.py --write, inspect the "
            "changes, then git add the notebooks. Cell source and saved Markdown "
            "results are preserved. CI will still execute both notebooks afresh."
        )
    return not failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--write", action="store_true", help="Archive and clear outputs")
    mode.add_argument("--staged", action="store_true", help="Check exact Git index blobs")
    args = parser.parse_args()
    raise SystemExit(0 if prepare(write=args.write, staged=args.staged) else 1)


if __name__ == "__main__":
    main()
