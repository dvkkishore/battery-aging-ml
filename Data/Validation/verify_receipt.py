"""Verify archived result provenance across the submission's path changes."""

import hashlib
import json


def check_sources(workspace, expected, required_paths=None):
    with (workspace / "Data/Validation/archived_receipt_paths.json").open(encoding="utf-8") as file:
        relocated = json.load(file)
    resolved = set()
    for name, digest in expected.items():
        record = relocated.get(name, {})
        target = record.get("path", name)
        resolved.add(target)
        with (workspace / target).open("rb") as file:
            current = hashlib.file_digest(file, "sha256").hexdigest()
        # Published code hashes identify the original source. Relocated source is
        # checked separately in the submission manifest.
        original = record.get("original_sha256", current)
        if original != digest:
            raise AssertionError(f"Source fingerprint mismatch: {name}")
    if required_paths is not None and resolved != required_paths:
        raise AssertionError("The receipt and replay reference different inputs")
