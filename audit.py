"""Audit saved split boundaries without running inference or reporting holdout labels."""

import csv
import json

from train import OUT, digest, read, tokens


def audit():
    rows, _ = read()
    with (OUT / "splits.csv").open() as f:
        manifest = {r["review_hash"]: r["split"] for r in csv.DictReader(f)}
    if len(manifest) != len(rows):
        raise ValueError("Incomplete or duplicate split assignments")
    groups = {k: [] for k in ["train", "validation", "locked", "quarantine"]}
    for r in rows:
        groups[manifest[digest(r["id"])]].append(r)
    result = {}
    previous = set()
    end = ""
    for name in ["train", "validation", "locked"]:
        group = groups[name]
        days = [r["day"] for r in group]
        if min(days) <= end:
            raise ValueError("Chronological overlap")
        current = {t for r in group for t in tokens(r)}
        if previous & current:
            raise ValueError("Shared identifier, text or six-word passage")
        previous.update(current)
        end = max(days)
        result[name] = dict(
            rows=len(group),
            products=len({r["product"] for r in group}),
            start=min(days),
            end=end,
        )
    return result


if __name__ == "__main__":
    result = json.dumps(audit(), indent=2)
    (OUT / "audit.json").write_text(result)
    print(result)
