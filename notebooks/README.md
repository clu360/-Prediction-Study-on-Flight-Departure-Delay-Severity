# Analysis notebooks

Executed notebooks with public aggregate tables and figures may be committed.
After running all cells in VS Code, check them before staging:

```sh
python scripts/prepare_analysis_notebooks.py
```

The command preserves outputs and rejects saved errors, incomplete executions,
obvious absolute local paths and credential patterns, and unreviewed widget state.
The notebooks must contain aggregates only; private flight records and prediction
rows remain excluded. Static checks supplement review and the independent
aggregate-only notebook execution in CI; they are not a general secret scanner.
For an optional clean source copy, `--write` archives the exact executed bytes
under ignored `data/model_outputs/analysis_notebook_checks/` before clearing
execution artifacts. Cleanup is not required for publishing successful results.

To enable the supplied local commit guard once per clone:

```sh
git config core.hooksPath .githooks
```

The hook checks the actual staged notebook blobs and never automatically stages
files. After fixing a rejected notebook, run `git add` again. Saved outputs do not
replace validation: CI executes a cleared in-memory copy of both notebooks and
fails on execution errors. It does not overwrite the published notebook files.

| Notebook | Completed study coverage |
|---|---|
| [03 classical models](03_classical_models_analysis.ipynb) | All Phase III classical configurations, screening and selected development results, monthly/pooled holdouts, class/airport/calibration/importance results, the CDF baseline revision and verification scope |
| [04 weather and MLP](04_weather_mlp_analysis.ipynb) | Original Phase IV weather/weighting comparisons and the completed source-input MLP follow-up, including fixed and tuned regimes, all seeds/months, three-class metrics and development locks |

The saved Markdown tables contain every final fit/seed/month comparison and class result for these studies, so they remain readable without running a kernel. The code cells expose the complete public aggregate CSVs, subgroup results, curves and verification evidence. Numerical precision is rounded for saved display; report CSV/JSON files retain their original precision. Source-input subgroup analyses that were not run are not claimed.

Rebuild and validate the two source notebooks from the repository root:

```sh
python scripts/build_phase3_notebook.py
python scripts/phase4_build_notebook.py
python scripts/validate_analysis_notebooks.py
```

Confusion matrices have their own code cell in each notebook. Calibration and
observed/mean-probability/hard-class distributions are together in the following
section. Weather/MLP matrices include every original and fixed/tuned source-input
fit, with seeds and holdout periods shown separately. To save newly executed
aggregate outputs after rebuilding, use
`python scripts/validate_analysis_notebooks.py --publish`; without `--publish`,
validation leaves the tracked notebook bytes unchanged.

The weather notebook starts its diagnostic sections with a matched November 2025,
seed-6740 comparison of XGBoost-weather, original one-hot MLP-C and tuned
source-input MLP-C. All three use the 25 G1–G4 source predictors. Their confusion
matrices are together in one figure; each model has a separate paired
calibration/class-distribution figure in the following cell. The two MLPs use
ordinary training loss; their training settings differ as documented.

Validation runs from an isolated checkout containing public aggregates only. Fresh rendered verification copies are saved under ignored `data/model_outputs/analysis_notebook_checks/`; tracked notebooks may retain reviewed aggregate outputs and contain no private data. [Coverage and execution evidence](../reports/analysis_notebook_coverage.json) records published-file and verification-output hashes and completed-run counts.

The source-input detail aggregate can be regenerated from existing private frozen predictions using `python scripts/export_source_mlp_details.py`. It checks the existing 24 fits and 72 per-seed metric records, without training or changing headline results. Weather, weighting, representation and the CDF baseline amendments retain their documented exploratory/post-holdout scope.
