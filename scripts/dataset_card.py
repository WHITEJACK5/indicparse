"""Read MASSIVE facts from the parquet conversion: split sizes, schema, label names.

The Hub card has no dataset_info block, so label lists are read from the parquet
metadata HF writes with the data. Spec section 7 still applies: numbers come from
the data file, never from memory.
"""

from __future__ import annotations

import json
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem, hf_hub_download

REPO = "AmazonScience/massive"
REVISION = "refs/convert/parquet"
CONFIGS = ["en-US", "hi-IN", "te-IN"]
SPLITS = ["train", "validation", "test"]
BIO = ("B-", "I-")


def find_names(node):
    if isinstance(node, dict):
        names = node.get("names")
        if isinstance(names, list) and names and isinstance(names[0], str):
            return names
        for value in node.values():
            found = find_names(value)
            if found:
                return found
    elif isinstance(node, list):
        for value in node:
            found = find_names(value)
            if found:
                return found
    return None


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    fs = HfFileSystem()

    print("=== split sizes (parquet footer only, no full download) ===")
    for cfg in CONFIGS:
        parts = []
        for split in SPLITS:
            path = f"datasets/{REPO}@{REVISION}/{cfg}/{split}/0000.parquet"
            try:
                with fs.open(path, "rb") as handle:
                    n = pq.ParquetFile(handle).metadata.num_rows
                parts.append(f"{split}={n}")
            except Exception as exc:
                parts.append(f"{split}=ERR({type(exc).__name__}: {exc})")
        print(f"{cfg}: {'  '.join(parts)}")

    local = hf_hub_download(REPO, "en-US/train/0000.parquet", repo_type="dataset", revision=REVISION)
    pf = pq.ParquetFile(local)
    print("\n=== schema of en-US/train ===")
    print(f"rows: {pf.metadata.num_rows}")
    print(f"columns: {pf.schema_arrow.names}")

    meta = (pf.metadata.metadata or {}).get(b"huggingface")
    if not meta:
        print("no huggingface metadata block on this parquet; stopping")
        return

    features = json.loads(meta)["info"]["features"]
    for name, spec in features.items():
        print(f"\nfeature {name}")
        print(f"  raw: {json.dumps(spec)[:220]}")
        labels = find_names(spec)
        if labels:
            print(f"  labels={len(labels)}")
            if name in {"intent", "scenario"}:
                print(f"  {name.upper()}_COUNT={len(labels)}")
                print(f"  values={labels}")
            if name == "slots":
                types = sorted({l[2:] if l[:2] in BIO else l for l in labels})
                print(f"  SLOT_LABEL_COUNT={len(labels)}")
                print(f"  SLOT_TYPE_COUNT={len(types)}")
                print(f"  first_types={types[:12]}")

    print("\n=== two real rows from en-US/train ===")
    for row in pq.read_table(local).slice(0, 2).to_pylist():
        shown = {k: (v[:10] if isinstance(v, list) else v) for k, v in row.items()}
        print(shown)


if __name__ == "__main__":
    main()
