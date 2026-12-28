"""Run C04A and C04B independently on the local audited receipts."""

import argparse
from pathlib import Path

from threadpoolctl import threadpool_limits

import evaluate_design as evaluate
import condition_design as f3
from Implementation.Specimen_Allocation import allocation as f4
from Implementation.Condition_Selection.replicate_pools import ROOT, build


def run(workspace, output):
    output.mkdir(parents=True, exist_ok=True)
    kit, klick = build(workspace, output)
    with threadpool_limits(limits=1):
        f3.run(kit, output)
        print("C04A finite-pool replay complete", flush=True)
        f4.run(kit, klick, output)
        print("C04B replay and Klick feasibility screen complete", flush=True)
    evaluate.run(output)
    print(f"Reports and figures written to {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=ROOT / ".replay/Experimental_Design")
    args = parser.parse_args()
    run(args.workspace, args.out)
