"""Run C05A–D using the C02–C04 receipts as read-only inputs."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

from Implementation.Limited_Data_Evaluation.common import WORKSPACE, load_kit, source_hashes
from Implementation.Test_Shortening import shadow_decisions as decisions
import learning
from Implementation.Measurement_Robustness import measurement_errors as measurements
import plots
from Implementation.External_Validation import sodium_forecasting as sodium


def run(workspace, out):
    out.mkdir(parents=True, exist_ok=True)
    source_hashes(workspace, out)
    kit, outer, tuned = load_kit(workspace)
    with threadpool_limits(limits=1):
        learning.run(kit, outer, out)
        print("C05A matched development caps complete", flush=True)
        sodium.run(workspace, out)
        print("C05B protocol-specific Klick evidence complete", flush=True)
        locked = measurements.run(kit, outer, tuned, workspace, out)
        print("C05C perturbations, ablations and C03 reconciliation complete", flush=True)
        decisions.run(locked, out)
        plots.run(out)
    print(f"C05D shadow rules and figures complete at {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=WORKSPACE)
    parser.add_argument("--out", type=Path, default=WORKSPACE / ".replay/Limited_Data_Evaluation")
    args = parser.parse_args()
    run(args.workspace, args.out)
