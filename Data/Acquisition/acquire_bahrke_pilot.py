"""Download only the three published calendar checkpoints, using public FTP."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from ftplib import FTP
import hashlib
import json
from pathlib import Path
import re
import time


HOST = "dataserv.ub.tum.de"
PUBLIC_SHARE = "m1840745"
BASE = "Sib_Aging_Data/ii_Checkups/calendar_ageing"
LIMIT = 2_000_000_000
VISITS = ("00_Init_CUs", "01_CheckUp", "02_CheckUp")


def connect():
    handle = FTP(HOST, timeout=40)
    handle.login(PUBLIC_SHARE, PUBLIC_SHARE)
    return handle


def listing(directory):
    with connect() as handle:
        rows = []
        handle.retrlines(f"LIST {directory}", rows.append)
    files = []
    for row in rows:
        fields = row.split(maxsplit=8)
        if fields[0].startswith("-") and fields[8].endswith((".mat", ".txt")):
            files.append((fields[8], int(fields[4])))
    return files


def serial(name):
    return re.search(r"MJBRe\d+", name).group()


def source_checksums():
    lines = []
    with connect() as handle:
        handle.retrlines("RETR checksums.sha3-512", lines.append)
    checksums = {}
    for line in lines:
        entry = re.search(r"([a-fA-F0-9]{128})\s+[ *]*(.+)$", line)
        if entry:
            checksums[entry[2].replace("\\", "/").lstrip("./")] = entry[1].lower()
    return checksums


def download(root, entry):
    target = root / entry["path"]
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        with target.open("rb") as stream:
            if target.stat().st_size != entry["size"] or hashlib.file_digest(stream, "sha3_512").hexdigest() != entry["sha3_512"]:
                raise ValueError(f"Existing Bahrke file did not verify: {target}")
        return
    temp = target.with_name(target.name + ".part")
    for attempt in range(3):
        digest, count = hashlib.sha3_512(), 0
        try:
            with connect() as handle, temp.open("wb") as stream:
                def write(chunk):
                    nonlocal count
                    count += len(chunk)
                    if count > entry["size"]:
                        raise ValueError(f"Size exceeded for {entry['path']}")
                    digest.update(chunk)
                    stream.write(chunk)
                handle.retrbinary("RETR " + entry["path"], write, blocksize=256*1024)
            if count != entry["size"] or digest.hexdigest() != entry["sha3_512"]:
                raise ValueError(f"Publisher size/checksum mismatch: {entry['path']}")
            temp.replace(target)
            return
        except (OSError, EOFError, ValueError):
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def discover():
    with ThreadPoolExecutor(max_workers=4) as pool:
        listings = dict(zip(VISITS, pool.map(listing, (f"{BASE}/{v}" for v in VISITS))))
    exposed = {serial(name) for visit in VISITS[1:] for name, _ in listings[visit]}
    hashes = source_checksums()
    entries = []
    for visit, files in listings.items():
        for name, size in files:
            if serial(name) in exposed:
                path = f"{BASE}/{visit}/{name}"
                entries.append({"path": path, "size": size, "sha3_512": hashes[path]})
    total = sum(e["size"] for e in entries)
    if total > LIMIT or not entries:
        raise ValueError(f"Bahrke selection not supported under the cap: {total}")
    return {"limit_bytes": LIMIT, "selected_bytes": total,
            "candidate_serials": sorted(exposed), "files": entries}


def run(root, selection):
    root.mkdir(parents=True, exist_ok=True)
    staged = discover() if selection is None else json.loads(selection.read_text(encoding="utf-8"))
    entries = staged["files"]
    total = sum(entry["size"] for entry in entries)
    exposed = staged["candidate_serials"]
    if not entries or total != staged["selected_bytes"] or total > LIMIT:
        raise ValueError(f"Bahrke selection not supported under the cap: {total}")
    print(f"Bahrke {len(entries)} MAT/text files, {len(exposed)} exposed serials, {total} bytes", flush=True)
    (root / "selection.json").write_text(json.dumps(staged, indent=2), encoding="utf-8")
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda entry: download(root, entry), sorted(entries, key=lambda e: not e['path'].endswith('.txt'))))
    (root / "receipt.json").write_text(json.dumps(staged, indent=2), encoding="utf-8")
    print("Bahrke files verified against the publisher SHA3-512 list", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=Path(__file__).resolve().parent / "raw/bahrke")
    cli.add_argument("--selection", type=Path, default=Path(__file__).resolve().parent / "bahrke_selection.json")
    cli.add_argument("--refresh-selection", action="store_true", help="rediscover the publisher's documented pilot visits")
    args = cli.parse_args()
    run(args.data, None if args.refresh_selection else args.selection)
