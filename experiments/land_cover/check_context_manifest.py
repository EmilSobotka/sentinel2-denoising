import argparse
import csv
import gzip
import json
import re
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=HERE / "data/context_manifest.jsonl.gz")
    parser.add_argument("--cohort", type=Path, default=HERE / "data/test_patches.csv")
    args = parser.parse_args()
    with args.cohort.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    cohort = {row["patch_id"]: row for row in rows}
    if len(cohort) != len(rows):
        raise ValueError("The cohort has duplicate patch IDs")

    seen, keys = set(), set()
    statistics = Counter()
    with gzip.open(args.manifest, "rt", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            key, site = record["key"], record["site"]
            if record.get("version") != 1 or key in keys:
                raise ValueError(f"Invalid or duplicate block: {key}")
            keys.add(key)
            observations = record["observations"]
            itemIds = [item["item_id"] for item in observations]
            if not itemIds or len(itemIds) != len(set(itemIds)) or site["target_item"] not in itemIds:
                raise ValueError(f"Missing target or duplicate observations: {key}")
            statistics["observations"] += len(observations)
            for item in observations:
                if item.get("cache_precision") not in ("float16", "float32"):
                    raise ValueError(f"Unknown input precision: {item['item_id']}")
                checksum = item.get("cache_sha256")
                if checksum and not re.fullmatch(r"[0-9a-f]{64}", checksum):
                    raise ValueError(f"Invalid fingerprint: {item['item_id']}")
                statistics["hashed"] += bool(checksum)
                statistics[item["cache_precision"]] += 1
            for patch in site["patches"]:
                patchId = patch["patch_id"]
                if patchId in seen or patchId not in cohort:
                    raise ValueError(f"Duplicate or unknown patch: {patchId}")
                if any(int(patch[name]) != int(cohort[patchId][name]) for name in ("r0", "c0")):
                    raise ValueError(f"Patch geometry differs: {patchId}")
                if not isinstance(patch.get("model_applied"), bool) or "context_days" not in patch:
                    raise ValueError(f"Missing recorded CorrNet status: {patchId}")
                seen.add(patchId)
    missing = set(cohort) - seen
    if missing:
        raise ValueError(f"Manifest is missing {len(missing)} test patches: {sorted(missing)[:5]}")
    print(f"PASS: {len(seen)} test patches in {len(keys)} blocks")
    print(f"Recorded observations across blocks: {statistics['observations']}")
    print(f"Original input precision: {statistics['float16']} float16, {statistics['float32']} float32")
    print(f"Image fingerprints: {statistics['hashed']}/{statistics['observations']}")
    if statistics["hashed"] != statistics["observations"]:
        print("Some observations lack fingerprints; item IDs can be checked, but pixel identity cannot.")


if __name__ == "__main__":
    main()
