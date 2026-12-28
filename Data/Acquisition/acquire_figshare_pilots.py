"""Acquire only approved, manifest-listed files and verify publisher sizes and MD5."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parent
LIMITS = {"stroebl": 1_500_000_000, "isu": 48_000_000, "bahrke": 2_000_000_000}
CATALOGS = {"stroebl": 25975315, "isu": 22582234}
ISU = {"capacity_fade.zip", "Q_interpolated.zip", "Valid_cells.csv", "process_data.py"}


def request(url):
    return urlopen(Request(url, headers={"User-Agent": "C06C research data audit/1.0"}), timeout=55)


def metadata(root):
    for name, article in CATALOGS.items():
        folder = root / name
        folder.mkdir(parents=True, exist_ok=True)
        with request(f"https://api.figshare.com/v2/articles/{article}") as response:
            data = json.load(response)
        (folder / "catalog.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def catalog_path(root, name):
    catalog = root / name / "catalog.json"
    return catalog if catalog.exists() else ROOT / "Publisher_Catalogs" / f"{name}.json"


def inventory(root, name):
    return json.loads((catalog_path(root, name)).read_text(encoding="utf-8"))["files"]


def file_path(root, name, item):
    return root / name / f"{item['id']}_{Path(item['name']).name}"


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def fetch(root, name, item):
    target = file_path(root, name, item)
    if target.exists():
        if target.stat().st_size != item["size"] or checksum(target) != item["computed_md5"]:
            raise ValueError(f"Existing file failed integrity check: {target}")
        return
    temp = target.with_suffix(target.suffix + ".part")
    for attempt in range(3):
        try:
            count = 0
            md5 = hashlib.md5()
            with request(item["download_url"]) as response, temp.open("wb") as stream:
                while block := response.read(1024 * 1024):
                    count += len(block)
                    if count > item["size"]:
                        raise ValueError(f"Publisher size exceeded: {item['name']}")
                    stream.write(block)
                    md5.update(block)
            if count != item["size"] or md5.hexdigest() != item["computed_md5"]:
                raise ValueError(f"Publisher verification failed: {item['name']}")
            temp.replace(target)
            print(f"{name} {target.name} {count}", flush=True)
            return
        except (OSError, ValueError):
            temp.unlink(missing_ok=True)
            if attempt == 2:
                raise
            time.sleep(attempt + 1)


def run(root, selection):
    ids = set(selection)
    for name in CATALOGS:
        (root / name).mkdir(parents=True, exist_ok=True)
        listing = inventory(root, name)
        wanted = [item for item in listing if item["id"] in ids
                  or (name == "isu" and item["name"] in ISU)
                  or (name == "stroebl" and item["name"] == "experiments_meta.csv")]
        existing = [item for item in listing if file_path(root, name, item).is_file()]
        admitted = {item["id"]: item for item in wanted + existing}
        total = sum(item["size"] for item in admitted.values())
        if total > LIMITS[name]:
            raise ValueError(f"{name} budget exceeded: {total}")
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda item: fetch(root, name, item), wanted))
        receipt = {"limit_bytes": LIMITS[name], "acquired_bytes": total,
                   "files": [dict(id=i["id"], name=i["name"], size=i["size"],
                                  md5=i["computed_md5"]) for i in admitted.values()]}
        (root / name / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "raw")
    cli.add_argument("--refresh-catalogs", action="store_true")
    cli.add_argument("--selection", type=Path, default=ROOT / "stroebl_selection.json")
    args = cli.parse_args()
    if args.refresh_catalogs:
        metadata(args.data)
    chosen = json.loads(args.selection.read_text(encoding="utf-8"))["file_ids"] if args.selection else []
    run(args.data, chosen)
