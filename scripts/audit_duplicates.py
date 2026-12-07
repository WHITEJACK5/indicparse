
"""Print utterances whose slot pairs repeat, found by the D2 corpus test."""

from __future__ import annotations

import sys
from pathlib import Path

import pyarrow.parquet as pq

from indicparse.data.json_target import parse_annotation

RAW = Path("data/raw/massive")
CONFIGS = ("en-US", "hi-IN", "te-IN")


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    total = 0
    for cfg in CONFIGS:
        path = RAW / cfg / "train" / "0000.parquet"
        table = pq.read_table(path, columns=["id", "utt", "annot_utt"])
        for row in table.to_pylist():
            _, spans = parse_annotation(row["annot_utt"])
            pairs = [span.as_pair() for span in spans]
            if len(set(pairs)) == len(pairs):
                continue
            total += 1
            print(f"{cfg}  id={row['id']}")
            print(f"  utt  : {row['utt']}")
            print(f"  annot: {row['annot_utt']}")
            print(f"  pairs: {pairs}")
    print(f"\nduplicate-pair rows: {total}")


if __name__ == "__main__":
    main()