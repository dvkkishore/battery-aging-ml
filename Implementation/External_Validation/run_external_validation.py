"""Run C06C from the audited prediction tables and retained KIT receipts."""

import argparse
from pathlib import Path
import time

from threadpoolctl import threadpool_limits

from design import run as design
from evaluate import evaluate
from experiment import run
from plots import plot
from Data.Preprocessing.prepare_external import ROOT


def main(workspace,prepared,out):
    start = time.perf_counter()
    out.mkdir(parents=True,exist_ok=True)
    with threadpool_limits(limits=1):
        forecasts = run(workspace,prepared,out)
        forecasts.to_csv(out/"predictions.csv.gz", compression={"method":"gzip","mtime":0}, index=False)
        print(f"Forecasting and predictions: {time.perf_counter()-start:.1f} s",flush=True)
        metrics,risk = evaluate(forecasts,out)
        print(f"Forecast scoring and shadow analysis: {time.perf_counter()-start:.1f} s cumulative",flush=True)
        f3,f4 = design(prepared,out)
        plot(metrics,risk,f3,f4,out)
    print(f"C06C completed in {time.perf_counter()-start:.2f} s",flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--workspace", type=Path, default=ROOT)
    cli.add_argument("--prepared", type=Path, default=ROOT / "Data/Preprocessing/External_Validation")
    cli.add_argument("--out", type=Path, default=ROOT / ".replay/External_Validation/results")
    args=cli.parse_args()
    main(args.workspace,args.prepared,args.out)
