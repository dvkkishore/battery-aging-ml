"""Screen matched elapsed horizons and treatment support before any fitting."""

import hashlib
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


DAY = 86400
ROOT = Path(__file__).resolve().parents[2]
SPECS = (("early_21", 28, 10, 21, 3), ("early_42", 28, 10, 42, 3),
         ("late_42", 119, 15, 42, 3))
MIN_TARGET_CELLS = 20
MIN_TARGET_GROUPS = 6
MIN_FIT_CELLS = 15
MIN_FIT_GROUPS = 5


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def find_eoc(workspace):
    files = sorted((workspace / "Data/Acquisition/raw/10.35097-1969").rglob("cell_eocv2.zip"))
    if len(files) != 1:
        raise ValueError("Locate the extracted KIT cell_eocv2.zip or pass --kit-eoc")
    return files[0]


def kit_visits(workspace, path, roster):
    # Same reference screen C02 used for the published KIT EOC columns.
    from Data.Validation.load_datasets import KIT_MEMBER, kit_reference

    fields = ("timestamp_s", "cyc_condition", "cyc_charged", "v_max_target_V", "v_min_target_V", "i_dischg_min_A",
              "i_dischg_cutoff_A", "num_cycles_checkup", "delta_q_dischg_Ah")
    groups = []
    with ZipFile(path) as archive:
        for member in sorted(archive.namelist()):
            match = KIT_MEMBER.fullmatch(Path(member).name)
            if not match:
                continue
            specimen = f"P{match[2]}_{match[3]}"
            if specimen not in roster.index:
                continue
            with archive.open(member) as file:
                frame = pd.read_csv(file, sep=";", encoding="utf-8-sig", usecols=fields)
            ref = kit_reference(frame)
            ref = ref.loc[np.isfinite(ref.timestamp_s) & ref.delta_q_dischg_Ah.lt(0)
                          & ref.num_cycles_checkup.lt(28)].copy()
            base = ref.loc[ref.num_cycles_checkup.eq(0), "timestamp_s"]
            if len(base) != 1:
                raise ValueError(f"{specimen}: invalid KIT baseline")
            ref["age"] = (ref.timestamp_s - base.iloc[0]) / DAY
            ref["capacity_ah"] = -ref.delta_q_dischg_Ah
            ref["specimen"] = specimen
            ref["reference"] = ref.num_cycles_checkup
            ref["member"] = member
            groups.append(ref[["specimen", "age", "capacity_ah", "reference", "member"]])
    out = pd.concat(groups, ignore_index=True)
    if set(out.specimen) != set(roster.index):
        raise ValueError("KIT reference inventory differs from the declared warm cycling roster")
    return out


def klick_visits(path):
    frame = pd.read_csv(path)
    frame = frame.loc[frame["mode"].eq("cycling") & frame.status.eq("usable")].copy()
    pattern = r"^DOD(?P<dod>\d+)_(?P<charge>[\d.]+)C(?P<discharge>[\d.]+)C_(?P<temperature>-?\d+)degC$"
    factors = frame.condition.str.extract(pattern).astype(float)
    frame = frame.join(factors).loc[lambda t: t.temperature.isin([25, 40])].copy()
    frame["end"] = pd.to_datetime(frame.discharge_end_local, format="mixed")
    base = frame.loc[frame.visit_code.eq(0)].set_index("specimen")["end"]
    if base.index.has_duplicates or set(base.index) != set(frame.specimen):
        raise ValueError("Invalid Klick warm-chamber baseline roster")
    frame["age"] = (frame["end"] - frame.specimen.map(base)).dt.total_seconds() / DAY
    frame["reference"] = frame.visit_code
    frame["capacity_ah"] = frame.discharge_Ah
    return frame


def select(visits, roster, mode, domain):
    outputs = []
    for cell, frame in visits.groupby("specimen"):
        settings = roster.loc[cell]
        frame = frame.sort_values(["age", "member"])
        baseline = frame.loc[frame.reference.eq(0)].iloc[0]
        for name, land, window, horizon, tol in SPECS:
            row = {
                "dataset": domain, "scope": mode, "specimen": cell, "condition": settings.condition,
                "nominal_temp_c": settings.nominal_temp_c, "charge_rate_c": settings.charge_rate_c,
                "discharge_rate_c": settings.discharge_rate_c, "contract": name, "landmark_days": land,
                "landmark_tolerance_days": window, "horizon_days": horizon, "horizon_tolerance_days": tol,
                "origin_age_days": np.nan, "actual_horizon_days": np.nan, "status": "no_origin",
                "origin_retention_pp": np.nan, "followup_retention_pp": np.nan,
                "origin_member": "", "followup_member": "", "origin_reference": np.nan, "followup_reference": np.nan,
            }
            choice = frame.loc[frame.age.gt(0) & frame.age.between(land - window, land + window)]
            if not choice.empty:
                origin = choice.iloc[0]
                row.update(origin_age_days=origin.age, origin_member=origin.member, origin_reference=origin.reference,
                           origin_retention_pp=100 * origin.capacity_ah / baseline.capacity_ah,
                           status="unobserved_followup")
                delta = frame.age - origin.age
                gap = (delta - horizon).abs()
                candidates = frame.loc[delta.gt(0) & gap.le(tol)]
                if not candidates.empty:
                    future = candidates.loc[gap.loc[candidates.index].idxmin()]
                    row.update(actual_horizon_days=future.age - origin.age, followup_member=future.member,
                               followup_reference=future.reference,
                               followup_retention_pp=100 * future.capacity_ah / baseline.capacity_ah, status="observed")
            outputs.append(row)
    return pd.DataFrame(outputs)


def summarize(rows):
    rows = rows.copy()
    data = []
    for key, group in rows.groupby(["dataset", "scope", "contract"]):
        observed = group.loc[group.status.eq("observed")]
        groups = observed.groupby("condition").size()
        data.append({
            "dataset": key[0], "scope": key[1], "contract": key[2], "roster": len(group),
            "origin_eligible": group.status.ne("no_origin").sum(), "matched": len(observed),
            "groups_with_matches": len(groups),
            "fewest_fit_cells_after_group_holdout": len(observed) - groups.max() if len(groups) else 0,
            "fewest_fit_groups_after_group_holdout": max(0, len(groups) - 1),
            "origin_min_days": observed.origin_age_days.min(), "origin_max_days": observed.origin_age_days.max(),
            "delay_min_days": observed.actual_horizon_days.min(), "delay_max_days": observed.actual_horizon_days.max(),
            "condition_ids": " ".join(groups.index),
        })
    summary = pd.DataFrame(data)
    gates = []
    for name, group in summary.loc[summary.scope.eq("shared_1C_full_window")].groupby("contract"):
        source, target = (group.loc[group.dataset.eq(d)].iloc[0] for d in ("kit", "klick"))
        eligible = (source.matched > 0 and target.matched >= MIN_TARGET_CELLS
                    and target.groups_with_matches >= MIN_TARGET_GROUPS
                    and target.fewest_fit_cells_after_group_holdout >= MIN_FIT_CELLS
                    and target.fewest_fit_groups_after_group_holdout >= MIN_FIT_GROUPS)
        gates.append({"contract": name, "source_matched": source.matched, "target_matched": target.matched,
                      "target_groups": target.groups_with_matches, "passes_inventory_floor": eligible,
                      "comparison": "defer" if not eligible else "requires_protocol_review"})
    return summary, pd.DataFrame(gates)


def run(workspace, kit_eoc, kit, out):
    warm = kit.loc[kit.age_mode.eq("cycle") & kit.nominal_temp_c.isin([25, 40])]
    short = warm.loc[warm.charge_rate_c.eq(1) & warm.discharge_rate_c.eq(1)
                     & warm.aging_v_min.eq(2.5) & warm.aging_v_max.eq(4.2)]
    source = kit_visits(workspace, kit_eoc, warm)
    target = klick_visits(workspace / "Data/Validation/klick_reference.csv")
    target_index = target.drop_duplicates("specimen").set_index("specimen").rename(
        columns={"temperature": "nominal_temp_c", "charge": "charge_rate_c", "discharge": "discharge_rate_c"})
    target_short = target_index.loc[target_index.dod.eq(100) & target_index.charge_rate_c.eq(1)
                                    & target_index.discharge_rate_c.eq(1)]
    scopes = []
    for modes in (("warm_screen", warm, target_index), ("shared_1C_full_window", short, target_short)):
        scope, kit_set, klick_set = modes
        scopes.extend([select(source.loc[source.specimen.isin(kit_set.index)], kit_set, scope, "kit"),
                       select(target.loc[target.specimen.isin(klick_set.index)], klick_set, scope, "klick")])
    rows = pd.concat(scopes, ignore_index=True)
    summary, gates = summarize(rows)
    rows.to_csv(out / "cross_chemistry_eligibility.csv", index=False)
    summary.to_csv(out / "cross_chemistry_support.csv", index=False)
    gates.to_csv(out / "cross_chemistry_gates.csv", index=False)
