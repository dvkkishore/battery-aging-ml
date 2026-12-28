"""Read approved battery archives in place. Python 3.11+ and pandas."""

import re
import tarfile
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

import pandas as pd


KIT_ARCHIVES = {"cfg": "cfg", "eoc": "cell_eocv2", "eis": "cell_eisv2", "pulse": "cell_plsv2"}
KIT_MEMBER = re.compile(r"cell_(cfg|eocv2|eisv2|plsv2)_P(\d{3})_(\d+)_S(\d{2})_C(\d{2})\.csv")
KLICK_SERIAL = re.compile(r"S20[A-Z0-9]{6,7}", re.I)
KLICK_CONDITION = re.compile(r"(?:DOD\d+_[\d.]+C[\d.]+C_(?:-?\d+degC|RT)|SOC\d+_-?\d+degC)", re.I)
KLICK_COLUMNS = {"Time", "Voltage", "Current", "Ah_counter", "StepID"}


@contextmanager
def kit_payload(path):
    """Accept the published BagIt tar or its extracted dataset directory."""
    path = Path(path)
    if path.is_dir():
        candidates = sorted(path.rglob("cell_eocv2.zip"))
        if len(candidates) != 1:
            raise ValueError(f"{path}: expected one KIT processed payload, found {len(candidates)}")
        yield candidates[0].parent
        return
    with tempfile.TemporaryDirectory(prefix="kit-results-") as directory, tarfile.open(path) as archive:
        target = Path(directory)
        wanted = {name + ".zip" for name in KIT_ARCHIVES.values()}
        found = set()
        for item in archive:
            name = PurePosixPath(item.name).name
            if item.isfile() and (name in wanted or kit_overview_name(name)):
                if name in found:
                    raise ValueError(f"duplicate archive member: {name}")
                with archive.extractfile(item) as source, (target / name).open("wb") as out:
                    while block := source.read(1024 * 1024):
                        out.write(block)
                found.add(name)
        if not wanted <= found:
            raise ValueError(f"KIT processed archive missing {sorted(wanted - found)}")
        yield target


def kit_overview_name(name):
    return name.startswith("Cycling Experiment Cell Overview (") and name.endswith(".xlsx")


def kit_stops(payload):
    """Return publisher stop annotations keyed by the primary board/channel."""
    overviews = [path for path in Path(payload).iterdir() if kit_overview_name(path.name)]
    if len(overviews) != 1:
        raise ValueError("expected one KIT Cycling Experiment Cell Overview workbook")
    overview = pd.read_excel(overviews[0], sheet_name="Parameters", header=None, engine="openpyxl")
    results = {}
    for row in overview.itertuples(index=False, name=None):
        for id_col, date_col, reason_col, cu_col in [(0, 1, 2, 4), (7, 8, 10, 12), (15, 17, 19, 21)]:
            identity = re.fullmatch(r"(\d{2}) - (\d{2})", str(row[id_col]))
            if identity is None:
                continue
            key = tuple(map(int, identity.groups()))
            if key in results:
                raise ValueError(f"KIT stop workbook repeats board/channel {key}")
            date = row[date_col]
            reason = row[reason_col]
            cu = row[cu_col]
            results[key] = {
                "status": None if pd.isna(reason) else str(reason).strip(),
                "date": date.date().isoformat() if hasattr(date, "date") else None,
                "last_cu_reported": int(cu) if pd.notna(cu) else None,
            }
    return results


def kit_members(payload, family):
    """Yield source member, physical study key, assigned condition, board and channel."""
    with zipfile.ZipFile(Path(payload) / (KIT_ARCHIVES[family] + ".zip")) as archive:
        for name in sorted(archive.namelist()):
            match = KIT_MEMBER.fullmatch(PurePosixPath(name).name)
            if match:
                _, condition, replicate, board, channel = match.groups()
                specimen = f"P{condition}_{replicate}" if int(condition) else None
                yield name, specimen, int(condition), int(replicate), int(board), int(channel)


def iter_kit(payload, family, specimen=None):
    """Yield one source DataFrame at a time, retaining provenance and original values."""
    with zipfile.ZipFile(Path(payload) / (KIT_ARCHIVES[family] + ".zip")) as archive:
        for name, cell, condition, replicate, board, channel in kit_members(payload, family):
            if specimen is not None and specimen != cell:
                continue
            with archive.open(name) as stream:
                table = pd.read_csv(stream, sep=";", encoding="utf-8-sig")
            yield (name, cell, condition, replicate, board, channel), table


def kit_reference(eoc):
    """Select published room-temperature full discharges; retain invalid values for audit."""
    return eoc.loc[
        eoc["cyc_condition"].eq(2)
        & eoc["cyc_charged"].eq(0)
        & eoc["v_max_target_V"].eq(4.2)
        & eoc["v_min_target_V"].eq(2.5)
        & eoc["i_dischg_min_A"].eq(-1)
        & eoc["i_dischg_cutoff_A"].eq(-0.15)
    ].copy()


@contextmanager
def klick_archive(path):
    """Open the original RWTH ZIP without extracting or running the publisher's reader."""
    with zipfile.ZipFile(path) as archive:
        yield archive


def klick_members(archive):
    """Yield original paths and a serial hint. Identity requires campaign reconciliation."""
    for member in sorted(archive.infolist(), key=lambda info: info.filename):
        path = PurePosixPath(member.filename)
        if not member.is_dir() and "__MACOSX" not in path.parts:
            token = path.stem.split("_")[0].upper()
            yield member, token if KLICK_SERIAL.fullmatch(token) else None


def klick_ird_header(archive, member):
    """Read the preamble and header offset specified by the publisher."""
    with archive.open(member) as stream:
        header = []
        for index in range(256):
            line = stream.readline()
            if not line:
                break
            if line.startswith(b"###"):
                metadata = {
                    key.strip(): value.strip().strip("'").strip()
                    for item in header if ":" in item
                    for key, value in [item.split(":", 1)]
                }
                names, units = (row.split(",") for row in header[-2:])
                metadata["units"] = dict(zip(names, units))
                metadata["columns"] = stream.readline().decode("utf-8-sig").strip().split(",")
                if metadata["columns"] == [""]:
                    metadata["columns"] = []
                return index + 1, metadata
            header.append(line.decode("cp1252").strip())
    raise ValueError(f"missing IRD metadata delimiter: {member.filename}")


def read_klick_member(archive, member, *, chunksize=250_000, usecols=None):
    """Yield native measurement chunks. Preserve cycler column names and units."""
    if PurePosixPath(member.filename).suffix.lower() != ".ird":
        raise ValueError(f"unsupported table: {member.filename}")
    skip, header = klick_ird_header(archive, member)
    if not header["columns"]:
        return
    columns = set(header["columns"])
    if columns not in (KLICK_COLUMNS, KLICK_COLUMNS | {"Temperature"}):
        raise ValueError(f"{member.filename}: unexpected IRD schema {sorted(columns)}")
    with archive.open(member) as stream:
        yield from pd.read_csv(stream, skiprows=skip, encoding="cp1252", chunksize=chunksize, usecols=usecols)
