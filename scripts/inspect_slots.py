"""Inspect MASSIVE slot annotation format across the three languages.

Runs every structural check the D2 JSON converter will depend on, so the parser is
written against evidence instead of the two rows we happened to look at.
"""

from __future__ import annotations

import collections
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

RAW = Path("data/raw/massive")
CONFIGS = ("en-US", "hi-IN", "te-IN")
SPAN = re.compile(r"\[([^\[\]]+?)\]")
SEP = " : "


def main() -> None:
    sys.stdout.reconfigure(errors="replace")
    per_lang: dict[str, set[str]] = {}

    for cfg in CONFIGS:
        path = RAW / cfg / "train" / "0000.parquet"
        table = pq.read_table(path, columns=["utt", "annot_utt"])
        utts = table.column("utt").to_pylist()
        annots = table.column("annot_utt").to_pylist()

        spans = 0
        parse_fail = 0
        recon_ok = 0
        empty_val = 0
        unbalanced = 0
        counts: list[int] = []
        names: collections.Counter[str] = collections.Counter()

        for utt, annot in zip(utts, annots):
            if annot.count("[") != annot.count("]"):
                unbalanced += 1
            pieces = []
            last = 0
            found = 0
            for match in SPAN.finditer(annot):
                found += 1
                pieces.append(annot[last : match.start()])
                body = match.group(1)
                if SEP in body:
                    slot, value = body.split(SEP, 1)
                else:
                    parse_fail += 1
                    slot, value = body.strip(), ""
                names[slot] += 1
                if not value.strip():
                    empty_val += 1
                pieces.append(value)
                last = match.end()
            pieces.append(annot[last:])
            spans += found
            counts.append(found)
            if "".join(pieces) == utt:
                recon_ok += 1

        print(f"\n=== {cfg} train ===")
        print(f"  rows={len(utts)}  spans={spans}  recon_ok={recon_ok}/{len(utts)}")
        print(f"  parse_fail={parse_fail}  empty_values={empty_val}  unbalanced_brackets={unbalanced}")
        print(f"  distinct slot names={len(names)}")
        print(f"  slots per utt: min={min(counts)} max={max(counts)} zero_slot={counts.count(0)}")
        print(f"  top 10: {names.most_common(10)}")
        per_lang[cfg] = set(names)

    print("\n=== cross-language ===")
    identical = len({frozenset(v) for v in per_lang.values()}) == 1
    print(f"slot-name sets identical: {identical}")
    union = sorted(set().union(*per_lang.values()))
    print(f"SLOT_TYPE_COUNT (union) = {len(union)}")

    for cfg in ("hi-IN", "te-IN"):
        rows = pq.read_table(RAW / cfg / "train" / "0000.parquet", columns=["annot_utt"]).slice(0, 3)
        print(f"\nsamples {cfg}:")
        for value in rows.column("annot_utt").to_pylist():
            print(f"   {value}")


if __name__ == "__main__":
    main()
