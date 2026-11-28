# Notebook and CI validation

## Current policy: publish executed aggregate results

The user subsequently requested committing the executed analysis notebooks.
Reviewed public aggregate outputs and execution counters are now permitted.
`prepare_analysis_notebooks.py` and the staged-file hook preserve these outputs
while rejecting saved errors, incomplete execution, obvious private paths and
credential patterns, and unreviewed widget state. Clearing outputs is optional.
The former cleared-source requirement below describes the historical failure,
not the current publication policy.

CI still runs the entire test suite and independently executes both notebooks
against public aggregates using cleared in-memory copies. It never trusts saved
outputs as proof of execution or rewrites tracked files to pass a check. Coverage
reports hash the published notebook and separate fresh verification copy.

## November 28 notebook failure

The [failed run for `0263627`](https://github.com/clu360/-Prediction-Study-on-Flight-Departure-Delay-Severity/actions/runs/46189355343)
passed all 151 tests and Ruff on Python 3.11. It failed afterward in
`validate_analysis_notebooks.py`: the Phase IV source notebook had saved outputs
and execution counters after an interactive run. The Phase III notebook executed
successfully. Python 3.12 was cancelled by the matrix's default fail-fast behavior.
This was a notebook publication-contract failure, not a failed model experiment.
Neither notebook's cell source changed in that commit.

Tracked notebooks retain Markdown result tables, but execution artifacts belong
in ignored local copies. `scripts/prepare_analysis_notebooks.py --write` preserves
the exact executed bytes locally before clearing outputs, execution counters,
timing and widget state. It does not rebuild cells, change code or edit result
tables. Without `--write`, it rejects dirty sources and prints the repair command.

The supplied `.githooks/pre-commit` checks the exact staged notebook blobs. Enable
it with `git config core.hooksPath .githooks`. After cleanup, inspect and stage the
notebooks again. The guard does not silently rewrite or stage any file.

CI performs the same read-only check before dependency installation, followed by
the full tests, lint and fresh execution of both notebooks from public aggregates.
Both Python versions now finish independently rather than cancelling one another.
No tests are removed, marked expected-failure or bypassed by the correction.

## Earlier lint failures

The [source-input results run](https://github.com/clu360/-Prediction-Study-on-Flight-Departure-Delay-Severity/actions/runs/45155169199)
and [fixed-results summary run](https://github.com/clu360/-Prediction-Study-on-Flight-Departure-Delay-Severity/actions/runs/45120793554)
passed 147 tests with two skips, then failed Ruff E731 on three assigned lambdas
in `phase4_final.py`. The subsequent workflow exempted that file from E731.

The three callbacks now use equivalent local `def` functions, and the exemption
has been removed. Lint runs directly on the corrected code. No estimator,
hyperparameter, training population, inference argument or metric changed.

### Preserve scientific checkpoint identity

The runner's source bytes are part of its experiment signature. A style change
must not silently cause a new final fit or erase original scientific provenance.
The existing exact-content checkpoint compatibility mechanism therefore includes
one additional explicit alias:

- Corrected runner normalized SHA-256:
  `9e6654673364fac92d3da5ec6e4eb95f6f48626535f1495795607093f049b296`.
- Previous adapter runner SHA-256:
  `d6f44b986ac9c93efb36f69ceaecb02c99ed8435f55691aa3cee13166fead695`.
- Original frozen-fit context code SHA-256:
  `0d7350ecaa6d581bbd3a49ae77b49014847eb7ae7dafc502a543e0365b48634a`.
- Windows CRLF form of the previous adapter runner:
  `681307dd68229ff87b495ac026a3a61506ad3a905a75a8ac5845499a8a1147e3`.

A regression check reverses only the three callback edits and requires the
previous source hash exactly. Another check verifies reuse of the original signed
checkpoint across the exact historical LF/CRLF source forms, continued rejection
of corrupted artifacts, and rejection of the
alias after a further source edit. Other context fields and all artifact checksum
checks remain enforced. Original experiment manifests and performance aggregates
retain their historical signatures; they are not rewritten to claim the models
were fitted with the newer source. The alias requires every other context field
to match; multiple historical matches fail explicitly instead of selecting one.

## Local validation

```sh
python scripts/prepare_analysis_notebooks.py
python -m pytest -q
python -m ruff check src/flight_delay/models src/flight_delay/experiments
python scripts/validate_analysis_notebooks.py
```

See [the notebook guide](../notebooks/README.md) for cleanup and rendered-copy
locations. The notebook validator refreshes execution hashes in the coverage and
notebook validation reports; it does not fit models or change performance scores.
