"""Check publishable notebooks, or optionally archive and clear execution artifacts.

Uses only the standard library so the staged-file hook works before installing
the modeling dependencies. Never rebuilds cells or changes scientific results.
"""

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import subprocess


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = (
    "notebooks/03_classical_models_analysis.ipynb",
    "notebooks/04_weather_mlp_analysis.ipynb",
)


def execution_issues(notebook):
    issues = []
    code = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    executed = any(cell.get("outputs") or cell.get("execution_count") is not None for cell in code)
    for index, cell in enumerate(notebook["cells"], 1):
        if cell["cell_type"] == "code":
            count = cell.get("execution_count")
            if executed and (type(count) is not int or count < 1):
                issues.append(f"cell {index}: incomplete saved execution")
            for output in cell.get("outputs", []):
                if output.get("output_type") == "error":
                    issues.append(f"cell {index}: saved execution error")
    if "widgets" in notebook.get("metadata", {}):
        issues.append("widget state requires a separate publication review")
    # Aggregate schemas may mention target_record_id; actual per-flight records
    # remain prohibited. Static checks complement the aggregate-only CI replay.
    text = json.dumps(notebook, ensure_ascii=False)
    for name, pattern in [
        ("absolute local path", r"\b[A-Za-z]:[\\/]|/(?:Users|home)/"),
        ("credential", r"\b(?:ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b|-----BEGIN (?:RSA |OPENSSH )?PRIVATE KEY-----"),
    ]:
        if re.search(pattern, text):
            issues.append(f"potential {name}; inspect and remove before publication")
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
        has_execution = any(
            cell.get("outputs") or cell.get("execution_count") is not None
            or "execution" in cell.get("metadata", {})
            for cell in notebook["cells"] if cell["cell_type"] == "code"
        ) or "widgets" in notebook.get("metadata", {})
        if not issues and not (write and has_execution):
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
            "Saved public aggregate outputs are allowed. Fix execution errors, "
            "finish all cells, or remove private content, then stage the notebook "
            "again. Optional --write archives and clears execution artifacts; "
            "it does not repair code or remove private content from sources. "
            "CI still executes both notebooks afresh."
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
