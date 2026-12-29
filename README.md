# Battery Aging & Experimental Optimisation

I investigated what a battery test team could learn in its first 30–50 scheduled tests while the prototype chemistry, test rig and sensor list were still open. I used measured battery data to forecast near-term capacity retention and compared ways to choose test conditions and allocate repeat specimens. I then put those ideas through a first-year budget replay that charged for calibration, independent assessment and repeat measurements, and respected when outcomes would become available.

![Project workflow linking measured battery references, forecasting, test planning and physical validation](Documentation/Figures/forecast-and-design-workflow.png)

## Project highlights

- **Forecasting and validation.** I built a Python benchmark that keeps inputs available at prediction time and separates model fitting, interval calibration and assessment. An extended Gaussian process lowered KIT mean absolute error from 1.995 to 1.195 retention percentage points against reference-only linear regression for held specimens. The errors were 2.131 and 2.126 points when entire conditions were held out. That change in the result mattered more to the test plan than the best score by itself.
- **Learning with few specimens.** On KIT, reference-only linear regression improved from 3.944 to 2.383 points as the development budget grew from 12 to 50 specimens. The budget covered fitting and calibration, with assessment reserved separately. In these splits, 30 specimens was the first budget with a finite nominal 90% interval.
- **Reuse and external validation.** Reusing a warm-condition fit helped the cold target within KIT, while the reverse direction worsened error at 18 development specimens. I also compared predefined configurations fitted locally (Track A) with model selection using only target fitting data (Track B). The paired median difference between Track B and predefined linear regression was zero to three decimal places in seven of nine panels at their largest feasible budgets.
- **Experiment design.** I replayed space-filling and Gaussian-process condition selection on matched test budgets. I also compared balanced specimen allocation with allocation informed by separate historical measurements. Fixed coverage and balanced repeats remained the practical starting points under the tested conditions and costs.
- **Measurement and first-year planning.** I tested how reference errors and missing measurements affected forecasts and intervals. The campaign simulations showed why test count, independent specimens and available labels need separate budgets. My recommendation was to protect a physical assessment reserve and use forecasts in shadow mode before changing any test.

![KIT learning curves across 12 to 50 development specimens, showing forecast error and prediction interval behaviour on separate held-out conditions](Documentation/Figures/kit-learning-curves.png)

The completed work covers fixed-horizon forecasts, measurement stress tests, test-design and campaign replays, and experiments with same-study transfer, waveform representations and calendar-time priors. For published pretrained models, I checked whether the available measurements and outcomes met the requirements for evaluation. Lifetime prediction and physical shortening or omission remain future validation tasks.

[Read the engineering journey](Documentation/Engineering_Journey.md) for the battery research, model choices, failed comparisons and reasoning behind that recommendation.

## Repository map

- [Implementation](Implementation/) contains the Python workflows for forecasting, measurement sensitivity, experimental design, external validation and campaign replay. [Requirements](requirements.txt) pins the Python dependencies.
- [Data](Data/README.md) contains prepared inputs, provenance records, acquisition and preprocessing tools, and validation checks. The data guide gives the archive names, checks and staging paths for workflows that need original publisher files.
- [Results](Results/README.md) contains the archived figures, scores and split records. The [methodology register](Documentation/Methodology_Register.md) and [benchmark protocols](Documentation/Benchmarks/) explain configurations, limits and implementation choices.

I used five dataset releases across lithium-ion and sodium-ion studies. KIT provided the initial forecast and test-planning benchmarks. Klick provided a sodium-ion chamber comparison. Stroebl, ISU–ILCC and Bahrke extended validation to other protocols and follow-up windows. Klick and Bahrke may use the same commercial sodium-ion cell type, so the two studies add protocol evidence while the extent of product diversity remains uncertain.

The five source releases are CC BY 4.0. I kept measured reference capacities and timings, processed waveform features and other evidence from those sources. The publisher credits, versions and transformations are documented in [dataset attribution](Data/Attribution.md). The project's original code awaits a separate licence decision.

## Run a workflow

From the repository root, use Python 3.11 in a POSIX shell with `sha256sum` available, such as a Linux shell.

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh Data/Validation/run_checks.sh
```

The check verifies the archived source and result hashes and runs eight regression suites. Two raw-record checks skip when the original KIT archive is unavailable. The [reproduction guide](Documentation/Reproducibility.md) lists the available inputs and the prior test receipts.

To reproduce the archived external-validation comparison using the included prepared measurements, run the following command.

```sh
sh Implementation/run_workflow.sh external-validation
```

This refits the predefined and locally selected models under the recorded study-specific protocols, writes results to `.replay/external-validation/results/` and runs the corresponding regression suite. Compare `comparison.csv`, `paired_deltas.csv` and the split manifest in that directory with the [archived external-validation outputs](Results/Tables/External_Validation/). Other workflows and optional preparation from original publisher files are covered in the [reproduction guide](Documentation/Reproducibility.md).

## My contribution and AI assistance

I formulated the problem, chose the methods and datasets, defined the experiments, reviewed the implementation, interpreted the results and refined the engineering recommendations. I used ChatGPT for research and technical discussion, and OpenAI Codex for Python implementation, experimental execution, debugging, verification and repository preparation. AI also assisted with the academic report and its formatting.
