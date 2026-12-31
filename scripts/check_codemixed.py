"""Validate the D6 code-mixed set and report independent-label agreement."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from indicparse.data.codemixed import (
    INDEPENDENT_RECORDS,
    LANGUAGES,
    agreement_report,
    blind_subset,
    check_composition,
    massive_ontology,
    read_jsonl,
    validate_labels,
    validate_records,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        type=Path,
        default=ROOT / "data" / "codemixed" / "codemixed.jsonl",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=ROOT / "data" / "codemixed" / "independent_labels.jsonl",
    )
    parser.add_argument(
        "--draft",
        action="store_true",
        help="validate content only; do not enforce final counts or labels",
    )
    parser.add_argument(
        "--write-blind",
        type=Path,
        help="write the blind 30-item sheet and exit",
    )
    args = parser.parse_args(argv)

    records, errors = read_jsonl(args.data)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    intents, slot_types = massive_ontology()
    errors = validate_records(records, intents, slot_types)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    if args.write_blind:
        composition_errors = check_composition(records)
        if composition_errors:
            print("\n".join(composition_errors), file=sys.stderr)
            return 1
        try:
            sheet = blind_subset(records)
        except ValueError as exc:
            print(str(exc), file=sys.stderr)
            return 1
        args.write_blind.parent.mkdir(parents=True, exist_ok=True)
        args.write_blind.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in sheet),
            encoding="utf-8",
        )
        print(f"wrote {len(sheet)} blind items to {args.write_blind}")
        return 0

    counts = {
        language: sum(1 for record in records if record["language"] == language)
        for language in LANGUAGES
    }
    if args.draft:
        report = {"draft": True, "records": len(records), "by_language": counts}
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    errors = check_composition(records)
    labels: list[dict] = []
    if not args.labels.exists():
        errors.append(f"{args.labels}: missing independent labels file")
    else:
        labels, label_errors = read_jsonl(args.labels)
        errors.extend(label_errors)
        errors.extend(validate_labels(labels, records, intents, slot_types))
        if len(labels) != INDEPENDENT_RECORDS:
            errors.append(
                f"expected {INDEPENDENT_RECORDS} independent labels, got {len(labels)}"
            )
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1

    report = {
        "records": len(records),
        "by_language": counts,
        "independent_labels": len(labels),
        "agreement": agreement_report(records, labels),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())