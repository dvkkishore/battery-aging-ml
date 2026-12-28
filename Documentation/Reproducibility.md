# Reproducibility

Use Python 3.11 and the exact package versions in [requirements.txt](../requirements.txt). The shell entry points use POSIX `sh` and the verification runner uses `sha256sum`. The [data guide](../Data/README.md) lists the exact archive versions, sample selection and expected input locations.

## Run the regression checks

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh Data/Validation/run_checks.sh
```

The check reads the included evidence and tests grouping, timing, eligibility, arithmetic and consistency of saved outputs. One regression test repeats grouped model selection on a single archived fit split. The two checks on raw KIT records need `Data/Acquisition/raw/kit-results.bagit`, or an explicit path in `KIT_POC_ARCHIVE`. The test runner reports a skip for each when the original file is unavailable.

The [historical Debian 12/Python 3.11.2 verification](../Data/Validation/Submission_Linux_Check.txt) covers all eight suites and recorded 52 passing checks with the original KIT archive. See [validation and provenance](../Data/Validation/README.md) for what each historical receipt establishes.

The GitHub release candidate was checked on Windows with Git Bash, Python 3.11.9 and the seven pinned dependencies. With the original KIT archive, all 52 tests passed. Without it, 50 passed and the two source-dependent checks skipped. These were regression checks rather than full benchmark replays.

## Reproduce an existing benchmark

The runner reads the frozen upstream inputs and places new outputs in `.replay/<workflow>/`. Pass a second argument to put the new outputs in a different directory.

| Workflow | Scope | Additional local input |
|---|---|---|
| `early-forecasting` | KIT preprocessing, specimen and whole-condition holdouts, forecasts, errors and intervals | KIT processed BagIt release |
| `experimental-design` | Separate condition-selection and specimen-allocation comparisons | Included KIT outcomes and screened Klick references |
| `limited-data` | Matched development budgets, sodium-ion comparison, measurement perturbations and shadow shortening | Included prepared data and baseline results |
| `knowledge-reuse` | Protocol alignment, directional KIT transfer and nonlinear comparisons | Extracted KIT `cell_eocv2.zip` at the location in the data guide |
| `joint-shortening` | Matched budgets, combined measurement-error scenarios and shadow decisions | Included limited-data and measurement results |
| `external-validation` | Study-specific forecasting contracts, Track A and Track B | Included prepared data, or publisher pilot files for `--from-raw` |
| `advanced-comparisons` | Temperature adaptation, waveform methods and calendar time-law comparisons | Included waveform features, or publisher pilot files for `--from-raw` |
| `campaign-feasibility` | Total-test budgets, chronological gates and both experimental design policies | Included forecasts and design pools |

```sh
sh Implementation/run_workflow.sh external-validation
sh Implementation/run_workflow.sh external-validation .replay/external-from-source --from-raw
sh Implementation/run_workflow.sh advanced-comparisons .replay/waveforms-from-source --from-raw
```

Check regenerated manifests, scores and policy actions against the relevant [saved tables](../Results/Tables/). Some regenerated filenames differ from the naming used in the results folders. Floating-point results and runtime can vary by platform. The [historical run receipts](../Data/Validation/Linux_Receipts/) record numerical tolerances and exceptions. Preserve the split, publication version and preparation steps when interpreting any difference.
