"""Audit the two approved releases and save reproducible JSON receipts."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path, PurePosixPath

import pandas as pd

from Data.Validation.load_datasets import (
    KLICK_CONDITION, iter_kit, kit_payload, kit_reference, kit_stops,
    klick_archive, klick_ird_header, klick_members, read_klick_member,
)


KIT_MD5 = "aa60c8fd08755a253ac7479dde41c93d"
MODE = {1: "calendar", 2: "cycle", 3: "profile"}
HORIZONS = ((0, 7, 2), (0, 28, 3), (0, 49, 3), (7, 21, 3), (28, 21, 3), (28, 42, 3))


def fingerprint(path, algorithm="sha256"):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def stats(values):
    if not values:
        return None
    series = pd.Series(values, dtype="float64")
    return {key: round(float(value), 4) for key, value in {
        "min": series.min(), "median": series.median(), "max": series.max()
    }.items()}


def require(table, fields, source):
    missing = set(fields).difference(table.columns)
    if missing:
        raise ValueError(f"{source}: missing required columns {sorted(missing)}")


def kit_receipt(path):
    configurations = {}
    channels = {}
    conditions = defaultdict(list)
    store = {}
    references = {}
    exposures = {}
    required = {
        "cfg": ("slave_id", "cell_id", "parameter_id", "parameter_nr", "age_type", "age_temp", "age_soc"),
        "eoc": ("timestamp_s", "cyc_condition", "cyc_charged", "num_cycles_checkup",
                "v_max_target_V", "v_min_target_V", "i_dischg_min_A", "i_dischg_cutoff_A",
                "delta_q_dischg_Ah", "delta_e_dischg_Wh", "cap_aged_est_Ah", "num_cycles_op",
                "total_q_chg_sum_Ah", "total_q_dischg_sum_Ah", "total_q_dischg_cyc_OT_Ah"),
        "eis": ("timestamp_s", "valid", "is_rt", "soc_nom", "seq_nr", "freq_Hz", "z_amp_comp_mOhm"),
        "pulse": ("timestamp_s", "is_rt", "soc_nom", "seq_nr", "r_ref_10ms_mOhm",
                  "r_ref_1s_mOhm", "v_raw_V", "i_raw_A"),
    }
    with kit_payload(path) as payload:
        stops = kit_stops(payload)
        for family in required:
            ids = set()
            counts = Counter()
            missing = Counter()
            diagnostic = Counter()
            excursions = []
            columns = []
            for meta, table in iter_kit(payload, family):
                name, cell, condition, replicate, board, channel = meta
                require(table, required[family], name)
                if columns and columns != list(table.columns):
                    raise ValueError(f"{name}: inconsistent {family} columns")
                columns = list(table.columns)
                counts["files"] += 1
                if cell is None:
                    excursions.append({"member": name, "rows": len(table)})
                    continue
                if cell in ids:
                    raise ValueError(f"{name}: duplicate primary {family} specimen {cell}")
                ids.add(cell)
                counts["rows"] += len(table)
                missing.update({key: int(value) for key, value in table.isna().sum().items() if value})
                if family == "cfg":
                    if len(table) != 1:
                        raise ValueError(f"{name}: expected one configuration row")
                    row = table.iloc[0]
                    if tuple(row[key] for key in ("parameter_id", "parameter_nr", "slave_id", "cell_id")) != (
                        condition, replicate, board, channel
                    ):
                        raise ValueError(f"{name}: configuration ID disagrees with member name")
                    configurations[cell] = row.to_dict()
                    channels[cell] = (board, channel)
                    conditions[condition].append(cell)
                    continue
                if channels.get(cell) != (board, channel):
                    raise ValueError(f"{name}: primary configuration and measurement channels disagree")
                counts["empty_primary_files"] += int(table.empty)
                counts["timestamp_rows_missing"] += int(table.timestamp_s.isna().sum())
                counts["files_with_backwards_timestamp"] += int(table.timestamp_s.diff().lt(0).any())
                if family == "eoc":
                    counts["duplicate_timestamp_rows"] += int(table.timestamp_s.duplicated().sum())
                    ref = kit_reference(table)
                    counts["candidate_reference_rows"] += len(ref)
                    usable = ref[ref.timestamp_s.notna() & ref.delta_q_dischg_Ah.lt(0)]
                    counts["nonusable_reference_rows"] += len(ref) - len(usable)
                    counts["reference_duplicate_indices"] += int(usable.num_cycles_checkup.duplicated().sum())
                    references[cell] = usable.sort_values("timestamp_s")
                    if not table.empty:
                        last = table.loc[table.timestamp_s.idxmax()]
                        exposures[cell] = {
                            "last_unix_s": float(last.timestamp_s),
                            "operation_cycles": int(last.num_cycles_op),
                            "operating_discharge_Ah": float(last.total_q_dischg_cyc_OT_Ah),
                            "all_mode_efc": float((last.total_q_chg_sum_Ah + last.total_q_dischg_sum_Ah) / 6),
                        }
                else:
                    starts = table.seq_nr.eq(0)
                    for (rt, soc), n in table.loc[starts].groupby(["is_rt", "soc_nom"]).size().items():
                        diagnostic[f"RT={rt},SOC={soc}"] += int(n)
                    if family == "eis":
                        counts["invalid_spectra"] += int((starts & table.valid.eq(0)).sum())
                        counts["invalid_flag_rows"] += int(table.valid.eq(0).sum())
            expected = {f"P{condition:03}_{replicate}" for condition in range(1, 77) for replicate in (1, 2, 3)}
            if ids != expected:
                raise ValueError(f"KIT {family}: missing {sorted(expected - ids)}, extra {sorted(ids - expected)}")
            store[family] = dict(counts, primary_specimens=len(ids), missing=missing, columns=columns,
                                 nonprimary=excursions, diagnostic_starts=diagnostic)
    condition_info = {}
    mode_counts = Counter()
    static = ("age_type", "age_temp", "age_soc", "age_chg_rate", "age_dischg_rate", "age_profile",
              "V_min_cyc_V", "V_max_cyc_V", "I_chg_max_cyc_A", "I_dischg_max_cyc_A")
    for condition, cells in sorted(conditions.items()):
        tuples = {tuple(configurations[cell][key] for key in static) for cell in cells}
        if len(tuples) != 1:
            raise ValueError(f"KIT condition {condition}: disagreeing nominal settings")
        settings = dict(zip(static, next(iter(tuples))))
        mode = MODE[int(settings["age_type"])]
        mode_counts[mode] += 1
        condition_info[f"P{condition:03}"] = {"mode": mode, "settings": settings, "specimens": cells}
    gaps = defaultdict(list)
    counts_by_mode = {}
    primary = {}
    for cell, ref in references.items():
        mode = MODE[int(configurations[cell]["age_type"])]
        counters = counts_by_mode.setdefault(mode, Counter())
        counters["specimens"] += 1
        counters["reference_rows"] += len(ref)
        if ref.empty:
            counters["no_reference"] += 1
            continue
        days = (ref.timestamp_s - ref.timestamp_s.iloc[0]) / 86400
        gaps[mode].extend(days.diff().dropna().tolist())
        counters["last_index_28"] += int(ref.num_cycles_checkup.eq(28).any())
        counters["first_index_zero"] += int(ref.num_cycles_checkup.iloc[0] == 0)
        stop = stops.get(channels[cell])
        if stop is None:
            raise ValueError(f"KIT {cell}: no matching board/channel in stop workbook")
        counters[f"stop_status_{stop['status'] or 'blank'}"] += 1
        capacity = -ref.delta_q_dischg_Ah
        for fraction in (0.8, 0.7, 0.5):
            unique_key = str(fraction)
            counters[f"ever_below_{unique_key}_of_first_measured"] += int(capacity.lt(capacity.iloc[0] * fraction).any())
        for cutoff, horizon, tolerance in HORIZONS:
            past = days[(days - cutoff).abs().le(tolerance)]
            past = past[past.index.isin(ref[ref.num_cycles_checkup.lt(28)].index)]
            if not past.empty:
                origin = float(past.loc[(past - cutoff).abs().idxmin()])
                later = days[(days.sub(origin + horizon)).abs().le(tolerance) & days.gt(origin)]
                eligible = ref.loc[later.index, "num_cycles_checkup"].lt(28).any()
                counters[f"eligible_day{cutoff}_plus{horizon}_tol{tolerance}"] += int(eligible)
        primary[cell] = {
            "mode": mode, "reference_rows": len(ref), "first_index": int(ref.num_cycles_checkup.iloc[0]),
            "last_index": int(ref.num_cycles_checkup.iloc[-1]), "last_day_from_first_reference": round(float(days.iloc[-1]), 4),
            "first_discharge_Ah": float(capacity.iloc[0]), "last_discharge_Ah": float(capacity.iloc[-1]),
            "publisher_stop": stop,
            "missing_checkup_indices_before_last": sorted(set(range(int(ref.num_cycles_checkup.iloc[-1]) + 1))
                                                        - set(ref.num_cycles_checkup)),
            **exposures.get(cell, {}),
        }
    return {
        "archive_sha256": fingerprint(path) if path.is_file() else None,
        "conditions_per_mode": mode_counts, "conditions": condition_info, "file_families": store,
        "reference_gap_days": {mode: stats(values) for mode, values in gaps.items()},
        "reference_counts_by_mode": counts_by_mode, "specimens": primary,
    }


def klick_receipt(path, scan):
    files = []
    counts = Counter()
    parsed = {}
    groups = defaultdict(set)
    identities = defaultdict(list)
    checkups = defaultdict(list)
    sensor_files = Counter()
    schema_counts = Counter()
    with klick_archive(path) as archive:
        for member, serial in klick_members(archive):
            suffix = PurePosixPath(member.filename).suffix.lower()
            counts[suffix] += 1
            evidence = {"path": member.filename, "bytes": member.file_size, "serial_hint": serial}
            files.append(evidence)
            if suffix != ".ird":
                continue
            parts = PurePosixPath(member.filename).parts
            condition = next((p for p in parts if KLICK_CONDITION.fullmatch(p)), None)
            phase = parts[-2] if len(parts) > 2 else "embedded_RT"
            evidence.update(condition=condition, phase=phase)
            try:
                _, header = klick_ird_header(archive, member)
            except (ValueError, UnicodeError) as error:
                evidence["header_error"] = str(error)
                continue
            for key in ("Cellname", "Starttime", "Testname", "columns", "units"):
                evidence[key] = header.get(key)
            schema_counts[",".join(header["columns"]) or "(no table)"] += 1
            if "Temperature" in header["columns"]:
                sensor_files[phase] += 1
            if serial:
                identities[(serial, header.get("Starttime"))].append(member.filename)
                if condition:
                    groups[condition].add(serial)
                if phase == "CU_at_25degC" and header["columns"]:
                    try:
                        checkups[serial].append(datetime.fromisoformat(header["Starttime"]))
                    except (ValueError, TypeError, KeyError):
                        evidence["start_time_unparsed"] = True
            if not scan or not header["columns"]:
                continue
            rows = 0
            missing = Counter()
            ends = {}
            temperature_range = None
            try:
                for table in read_klick_member(archive, member):
                    if table.empty:
                        continue
                    missing.update({str(k): int(n) for k, n in table.isna().sum().items() if n})
                    if not rows:
                        ends["first_time"] = str(table.Time.iloc[0])
                        ends["first_Ah_counter"] = str(table.Ah_counter.iloc[0])
                    rows += len(table)
                    ends["last_time"] = str(table.Time.iloc[-1])
                    ends["last_Ah_counter"] = str(table.Ah_counter.iloc[-1])
                    if "Temperature" in table:
                        temperature = pd.to_numeric(table.Temperature, errors="coerce").dropna()
                        if not temperature.empty:
                            lo, hi = float(temperature.min()), float(temperature.max())
                            if temperature_range is not None:
                                lo, hi = min(lo, temperature_range[0]), max(hi, temperature_range[1])
                            temperature_range = [lo, hi]
            except (ValueError, UnicodeError, pd.errors.ParserError) as error:
                parsed[member.filename] = {"error": str(error), "rows_before_error": rows}
            else:
                parsed[member.filename] = {"rows": rows, "missing": missing, **ends,
                                           "temperature_range_degC": temperature_range}
    gaps = defaultdict(list)
    for condition, cells in groups.items():
        family = "calendar" if condition.startswith("SOC") else "cycling"
        for cell in cells:
            dates = sorted(set(checkups[cell]))
            gaps[family].extend((right - left).total_seconds() / 86400 for left, right in zip(dates, dates[1:]))
    return {
        "archive_sha256": fingerprint(path), "extensions": counts, "files": files,
        "schema_counts": schema_counts, "temperature_column_files_by_phase": sensor_files,
        "distinct_serial_hints": sorted({row["serial_hint"] for row in files if row["serial_hint"]}),
        "condition_specimens_from_ird": {key: sorted(cells) for key, cells in sorted(groups.items())},
        "checkup_file_start_gaps_days": {key: stats(values) for key, values in gaps.items()},
        "checkup_file_starts_by_serial": {key: sorted({d.isoformat() for d in dates})
                                          for key, dates in checkups.items() if dates},
        "repeated_cell_and_starttime": [members for members in identities.values() if len(members) > 1],
        "tables": parsed,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=("kit", "klick"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inventory-only", action="store_true", help="Klick: list ZIP entries without scanning tables")
    args = parser.parse_args()
    if args.dataset == "kit":
        if args.source.is_file() and fingerprint(args.source, "md5") != KIT_MD5:
            parser.error("KIT BagIt archive differs from the published release MD5")
        receipt = kit_receipt(args.source)
    else:
        receipt = klick_receipt(args.source, scan=not args.inventory_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    pending = args.out.with_suffix(args.out.suffix + ".tmp")
    pending.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(args.out)
    print(args.out)


if __name__ == "__main__":
    main()
