"""Download MASSIVE en-US / hi-IN / te-IN parquet shards and verify checksums.

Uses the Hub parquet conversion branch because the default branch holds a dataset
script, which datasets>=5 refuses to execute. Writes data/raw/massive (gitignored)
and a committed provenance manifest at docs/data_manifest.json.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

REPO = "AmazonScience/massive"
REVISION = "refs/convert/parquet"
CONFIGS = ("en-US", "hi-IN", "te-IN")
SPLITS = ("train", "validation", "test")
RAW = Path("data/raw/massive")
MANIFEST = Path("docs/data_manifest.json")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    api = HfApi()
    info = api.dataset_info(REPO, revision=REVISION, files_metadata=True)

    remote = {s.rfilename: (s.lfs.sha256 if s.lfs else None) for s in info.siblings}

    selected = [
        rel
        for rel in sorted(remote)
        if rel.endswith(".parquet")
        and len(rel.split("/")) > 2
        and rel.split("/")[0] in CONFIGS
        and rel.split("/")[1] in SPLITS
    ]

    print(f"revision commit: {info.sha}")
    print(f"selected {len(selected)} parquet files")

    records = []
    totals = {cfg: {split: 0 for split in SPLITS} for cfg in CONFIGS}

    for rel in selected:
        path = Path(hf_hub_download(REPO, rel, repo_type="dataset", revision=REVISION, local_dir=RAW))
        digest = sha256_of(path)
        expected = remote[rel]
        ok = expected is None or digest == expected
        rows = pq.ParquetFile(path).metadata.num_rows
        cfg, split = rel.split("/")[0], rel.split("/")[1]
        totals[cfg][split] += rows
        print(f"{rel:34s} rows={rows:6d} bytes={path.stat().st_size:8d} sha256_ok={ok}")
        if not ok:
            raise SystemExit(f"CHECKSUM MISMATCH: {rel}")
        records.append({"path": rel, "rows": rows, "bytes": path.stat().st_size, "sha256": digest})

    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(
        json.dumps(
            {
                "dataset": REPO,
                "revision": REVISION,
                "commit": info.sha,
                "license": "cc-by-4.0",
                "attribution": "FitzGerald et al., 2022, MASSIVE: A 1M-Example Multilingual NLU Dataset",
                "configs": list(CONFIGS),
                "totals": totals,
                "files": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    print("\ntotals per language/split:")
    for cfg, splits in totals.items():
        print(f"  {cfg}: " + "  ".join(f"{s}={n}" for s, n in splits.items()))
    print(f"manifest written: {MANIFEST}")


if __name__ == "__main__":
    main()
