# Battery Aging & Experimental Optimisation

I investigated how machine learning could reduce the effort of battery aging experiments when the first-year programme has 30–50 scheduled tests and the prototype chemistry, rig and sensor list are still open. I built a near-term capacity-retention benchmark and compared two ways to plan physical tests. One chooses the next operating conditions to test. The other allocates specimens to conditions where a reliable comparison is needed.

The experiments changed what I would ask the test manager to commit to. A Gaussian process reduced mean absolute error from 1.995 to 1.195 percentage points compared with reference-only linear regression when holding out KIT specimens. With entire conditions withheld the errors were 2.131 and 2.126 points, respectively. When I included calibration, independent assessment, measurement repeats and the time it took for labels to arrive, the evidence supported a focused first-year programme with physical follow-up during shadow evaluation.

## Read the project

- [Engineering journey](Documentation/Engineering_Journey.md) follows the decisions from battery research and model selection through measurement requirements, experiment planning and the first-year budget.
- [Methodology register](Documentation/Methodology_Register.md) records why I retained, set aside or deferred particular configurations.
- [Results and figures](Results/README.md) link the benchmark outputs, split records and protocols.
- [Reproducibility](Documentation/Reproducibility.md) explains the environment, regression checks and optional replays.
- [Data and attribution](Data/Attribution.md) identifies source releases, licences and changes to the data. The [data guide](Data/README.md) covers acquisition and preparation.

## Check the archived experiments

On Linux with Python 3.11, from the repository root:

```sh
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
sh Data/Validation/run_checks.sh
```

The check verifies hashes and runs eight suites against the saved evidence. The two tests that inspect the original KIT archive run when it is available locally. The commands for reproducing individual workflows are in the [reproduction guide](Documentation/Reproducibility.md).

## My contribution and AI assistance

I formulated the problem, chose the methods and datasets, defined the experiments, reviewed the implementation, interpreted the results and refined the engineering recommendations. I used ChatGPT for research and technical discussion, and OpenAI Codex for Python implementation, experimental execution, debugging, verification and preparation of this repository. AI also assisted with the academic report and its formatting.
