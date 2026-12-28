"""Reconstruct the native 25 °C capacity check in Bahrke BaSyTec exports."""

import re

import numpy as np
import pandas as pd

from Data.Acquisition.acquire_bahrke_pilot import BASE, VISITS, serial
from Data.Preprocessing.prepare_external import make_example


def bahrke_reference(path):
    head = {}
    with path.open(encoding="latin1") as file:
        for i, line in enumerate(file):
            if line.startswith("~Time[h]\t"):
                break
            if ": " in line:
                key, value = line[1:].split(": ",1)
                head[key] = value.strip()
        else:
            raise ValueError(f"No BaSyTec measurements in {path}")
    columns = ["~Time[h]", "Line", "Command", "U[V]", "I[A]", "Ah-Discharge", "T1[°C]"]
    data = pd.read_csv(path, encoding="latin1", sep="\t", skiprows=i, usecols=columns)
    if head["Battery serial"].removeprefix("MJBRe") != serial(path.name).removeprefix("MJBRe") or head["Battery type"] != "Na-Ion":
        raise ValueError(f"Unexpected Bahrke serial or chemistry: {path}")
    blocks = list(part for _,part in data.groupby(data.Line.ne(data.Line.shift()).cumsum(), sort=False))
    cycles = []
    charged = False
    for j in range(len(blocks)-1):
        first, second = blocks[j:j+2]
        command = first.Command.iat[0]
        if command not in ("Charge","Discharge") or command != second.Command.iat[0]:
            continue
        sign = 1 if command == "Charge" else -1
        end_voltage = 3.8 if sign == 1 else 1.5
        if not (len(first)>=100 and len(second)>=8
                and abs(first["I[A]"].median()-sign*.625)<.033
                and abs(first["U[V]"].iat[-1]-end_voltage)<.025
                and abs(second["U[V]"].iat[-1]-end_voltage)<.025
                and .045 <= sign*second["I[A]"].iat[-1] <= .080):
            continue
        if sign == 1:
            charged = True
        elif charged:
            charged = False
            if first["U[V]"].iat[0] < 3.65:
                continue
            run = pd.concat([first,second])
            time = run["~Time[h]"].to_numpy()
            ah = run["Ah-Discharge"].iat[-1]-run["Ah-Discharge"].iat[0]
            integrated = np.trapezoid(-run["I[A]"].to_numpy(), time)
            if (np.isfinite(time).all() and (np.diff(time)>0).all() and max(np.diff(time))<=.02
                    and .5 <= ah <= 1.35 and abs(ah-integrated)<=.002
                    and 20 <= run["T1[°C]"].median() <= 32):
                cycles.append((ah, time[-1], int(first.Line.iat[0]), int(second.Line.iat[0]),
                               run["T1[°C]"].mean(), integrated))
            else:
                cycles.append((np.nan,time[-1],int(first.Line.iat[0]),int(second.Line.iat[0]),np.nan,integrated))
            if len(cycles) == 2:
                break
    start = pd.to_datetime(head["Start of Test"], format="%d.%m.%Y %H:%M:%S")
    end = pd.to_datetime(head["End of Test"], format="%d.%m.%Y %H:%M:%S")
    ah, hour, cc, cv, temperature, integrated = cycles[1] if len(cycles)==2 else (
        np.nan,np.nan,np.nan,np.nan,np.nan,np.nan)
    return dict(capacity_ah=ah, ready=start+pd.to_timedelta(hour,unit="h"), test_start=start, test_end=end,
                cc_line=cc, cv_line=cv, surface_c=temperature, capacity_integrated_ah=integrated,
                channel=head["Testchannel"], paired_cycles=len(cycles))


def prepare_bahrke(data):
    root = data/"bahrke"
    visits, examples = [], []
    for visit, name in enumerate(VISITS):
        for file in sorted((root/BASE/name).glob("*.txt")):
            stem = file.stem
            temp = re.search(r"Calendar(\d+)Cel",stem)
            soc = re.search(r"Initial_CU_(\d+)$",stem)
            visits.append(dict(specimen=serial(stem), visit=visit, member=file.relative_to(root).as_posix(),
                               nominal_temp_c=int(temp[1]) if temp else np.nan,
                               storage_soc_pct=int(soc[1]) if soc else np.nan, **bahrke_reference(file)))
    for specimen, by_spec in pd.DataFrame(visits).groupby("specimen"):
        by_spec = by_spec.sort_values("visit")
        if tuple(by_spec.visit) != (0,1,2) or by_spec.nominal_temp_c.dropna().nunique() != 1:
            raise ValueError(f"Ambiguous Bahrke baseline or calendar history: {specimen}")
        temp, soc = by_spec.nominal_temp_c.dropna().iloc[0], by_spec.storage_soc_pct.dropna().iloc[0]
        a,b,c = by_spec.to_dict("records")
        detail = dict(dataset="bahrke_calendar", specimen=specimen, condition=f"{temp:g}/{soc:g}",
                      block=f"storage_{temp:g}C", nominal_temp_c=temp, storage_soc_pct=soc)
        first_ready = a["ready"]
        for row in (a,b,c):
            row["age"] = (row["ready"]-first_ready).total_seconds()/86400
        base = a if np.isfinite(a["capacity_ah"]) else None
        origin = b if np.isfinite(b["capacity_ah"]) and 35 <= b["age"] <= 95 else None
        future = c if origin and np.isfinite(c["capacity_ah"]) and 35 <= c["age"]-b["age"] <= 95 else None
        examples.append(make_example(detail,base,origin,future))
    return examples, visits
