"""C05E feasibility audit and matched comparisons on the approved receipts."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from threadpoolctl import threadpool_limits

import protocol_alignment as audit
import nonlinear
import reuse


NAMES = {
    "persistence": "Persistence", "source_only": "Source only", "target_linear": "Target LR",
    "target_shrunk": "Zero-prior target", "source_assisted": "Source prior + target",
    "target_gpr": "Target GP", "linear_regression": "Reference LR", "gaussian_process": "Augmented GP",
    "random_forest": "Random Forest", "gradient_boosting": "Gradient boosting", "tiny_mlp": "Tiny MLP",
}


def charts(out):
    learning = pd.read_csv(out / "reuse_learning.csv")
    delta = pd.read_csv(out / "reuse_deltas.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.6), layout="constrained")
    for row, direction in enumerate(("warm_to_cold", "cold_to_warm")):
        selected = learning.loc[learning.direction.eq(direction)]
        for method, group in selected.groupby("method", sort=True):
            means = group.groupby("budget").mae_pp.mean()
            axes[row, 0].plot(means.index, means, "o-", label=NAMES[method], ms=4)
        subset = delta.loc[delta.direction.eq(direction)]
        paired = subset.groupby("budget").assist_minus_target_shrunk_mae_pp
        x = paired.mean().index
        axes[row, 1].plot(x, paired.mean(), "o-", color="#226a8c")
        axes[row, 1].fill_between(x, paired.quantile(.1), paired.quantile(.9), color="#226a8c", alpha=.15)
        axes[row, 1].axhline(0, color="#666", ls=":", lw=1)
        prefix = direction.replace("_", " ").capitalize()
        axes[row, 0].set_title(prefix + " · held conditions")
        axes[row, 1].set_title(prefix + " · effect of the source prior")
        axes[row, 0].set_ylabel("MAE (retention pp)")
        axes[row, 1].set_ylabel("Assisted − zero-prior MAE (pp)")
        for ax in axes[row]:
            ax.set_xlabel("Target budget including calibration")
            ax.set_xticks([6, 10, 14, 18])
            ax.grid(alpha=.22)
    axes[0, 0].legend(frameon=False, fontsize=8, ncol=2)
    fig.savefig(out / "thermal_transfer.png", dpi=180)
    plt.close(fig)

    data = pd.read_csv(out / "nonlinear_learning.csv")
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for method, group in data.groupby("method"):
        means = group.groupby("budget").mae_pp.mean()
        ax.plot(means.index, means, "o-", label=NAMES[method], ms=4)
    ax.set_xlabel("Development specimens including calibration")
    ax.set_ylabel("Held-condition MAE (retention pp)")
    ax.set_xticks([12, 20, 30, 40, 50])
    ax.grid(alpha=.22)
    ax.legend(frameon=False, fontsize=9, ncol=2)
    fig.savefig(out / "nonlinear_comparison.png", dpi=180)
    plt.close(fig)


def run(workspace, out, kit_eoc):
    out.mkdir(parents=True, exist_ok=True)
    eoc = audit.find_eoc(workspace) if kit_eoc is None else kit_eoc
    names = ("Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv", "Data/Preprocessing/Early_Aging_Forecasting/preparation.json",
             "Data/Validation/klick_reference.csv", "Data/Validation/load_datasets.py",
             "Results/Tables/Limited_Data_Evaluation/learning_split_manifest.csv", "Results/Tables/Limited_Data_Evaluation/learning_curves.csv",
             "Results/Tables/External_Validation/Sodium_Ion_Forecasting/sodium_ion_eligibility.csv")
    fingerprints = {name: audit.digest(workspace / name) for name in names}
    fingerprints["KIT_processed/cell_eocv2.zip"] = audit.digest(eoc)
    (out / "source_hashes.json").write_text(json.dumps(fingerprints, indent=2) + "\n", encoding="utf-8")
    kit = pd.read_csv(workspace / "Data/Preprocessing/Early_Aging_Forecasting/eligibility.csv").set_index("specimen")
    if len(kit) != 228 or kit.index.has_duplicates or kit[reuse.Y].notna().sum() != 225:
        raise ValueError("Unexpected C03 endpoint inventory")
    audit.run(workspace, eoc, kit, out)
    print("C05E cross-chemistry availability and support gate complete", flush=True)
    with threadpool_limits(limits=1):
        reuse.run(kit, out)
        print("C05E matched within-KIT source reuse complete", flush=True)
        nonlinear.run(workspace, kit, out)
        print("C05E nonlinear comparison on original C05A roles complete", flush=True)
        charts(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=audit.ROOT)
    parser.add_argument("--out", type=Path, default=audit.ROOT / ".replay/Knowledge_Reuse")
    parser.add_argument("--kit-eoc", type=Path, help="override path to the exact extracted EOC ZIP")
    args = parser.parse_args()
    run(args.workspace, args.out, args.kit_eoc)
