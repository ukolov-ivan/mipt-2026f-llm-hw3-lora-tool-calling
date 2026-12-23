#!/usr/bin/env python3
"""Metric: exact match of the tool-call list against the reference."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


REASON_MISSING_PREDICTION = "missing-prediction"
REASON_INVALID_CALLS = "invalid-calls"
REASON_UNEXPECTED_CALL = "unexpected-call"
REASON_MISSING_CALL = "missing-call"
REASON_WRONG_FUNCTION_OR_COUNT = "wrong-function-or-count"
REASON_WRONG_ARGUMENTS = "wrong-arguments"

GROUP_WITH_TOOL = "with-tool"
GROUP_WITHOUT_TOOL = "without-tool"


def normalize_value(value: Any):
    """Normalize an argument value (e.g. 1 == 1.0) and key order is irrelevant."""
    if isinstance(value, bool):
        return ("bool", value)
    if isinstance(value, (int, float)):
        try:
            return ("num", float(value))
        except OverflowError:
            return ("num", value)
    if isinstance(value, str):
        return ("str", value)
    if value is None:
        return ("null",)
    if isinstance(value, list):
        return ("list", tuple(normalize_value(item) for item in value))
    if isinstance(value, dict):
        return (
            "dict",
            tuple(sorted((str(key), normalize_value(val)) for key, val in value.items())),
        )
    raise ValueError(f"unexpected type: {type(value).__name__}")


def normalize_calls(calls: Any) -> tuple | None:
    """Call list -> sorted tuple. Returns None if the format is invalid."""
    if not isinstance(calls, list):
        return None
    normalized = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("name"), str):
            return None
        arguments = call.get("arguments", {})
        if not isinstance(arguments, dict):
            return None
        try:
            normalized.append((call["name"], normalize_value(arguments)))
        except ValueError:
            return None
    # Call order is irrelevant.
    return tuple(sorted(normalized, key=lambda pair: (pair[0], repr(pair[1]))))


def read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """Read a JSONL file, returning (rows, count of malformed lines)."""
    rows: list[dict[str, Any]] = []
    malformed_line_count = 0
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                malformed_line_count += 1
                continue
            if isinstance(row, dict):
                rows.append(row)
            else:
                malformed_line_count += 1
    return rows, malformed_line_count


def partition_reference_rows(
    rows: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split reference rows into (valid, invalid).

    A row is valid when it has both 'id' and 'answers'. 'query' is optional;
    it is only used when writing the --errors file.
    """
    valid: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    for row in rows:
        if "id" in row and "answers" in row:
            valid.append(row)
        else:
            invalid.append(row)
    return valid, invalid


def score(
    prediction_rows: list[dict[str, Any]],
    reference_rows: list[dict[str, Any]],
    progress: bool = False,
) -> tuple[dict[str, Any], dict[Any, dict[str, Any]], dict[Any, dict[str, Any]]]:
    """Compute the metrics.

    Returns (result, predictionByid, referenceById). The last two are reused
    when writing the errors file, so callers do not have to rebuild them.
    """
    prediction_by_id: dict[Any, dict[str, Any]] = {}
    duplicates_count = 0
    for row in prediction_rows:
        row_id = row.get("id")
        if row_id in prediction_by_id:
            duplicates_count += 1
            # keep the first line on a duplicate id
            continue
        prediction_by_id[row_id] = row

    reference_by_id = {row["id"]: row for row in reference_rows}
    reference_ids = set(reference_by_id)

    example_count = len(reference_rows)
    correct_count = 0
    name_match_count = 0
    valid_count = 0
    missing_prediction_count = 0
    group_stats = {
        GROUP_WITH_TOOL: {"correct": 0, "total": 0},
        GROUP_WITHOUT_TOOL: {"correct": 0, "total": 0},
    }
    details: list[dict[str, Any]] = []

    for index, reference in enumerate(reference_rows, 1):
        if progress and index % 1000 == 0:
            print(
                f"\rScoring {index}/{example_count}...",
                end="",
                file=sys.stderr,
                flush=True,
            )

        expected_calls = normalize_calls(reference["answers"])
        group = GROUP_WITH_TOOL if reference["answers"] else GROUP_WITHOUT_TOOL
        group_stats[group]["total"] += 1

        prediction = prediction_by_id.get(reference["id"])
        if prediction is None:
            missing_prediction_count += 1
            details.append({
                "id": reference["id"],
                "correct": False,
                "reason": REASON_MISSING_PREDICTION,
            })
            continue

        predicted_calls = normalize_calls(prediction.get("calls"))
        if predicted_calls is None:
            details.append({
                "id": reference["id"],
                "correct": False,
                "reason": REASON_INVALID_CALLS,
            })
            continue

        valid_count += 1
        function_names_match = (
            sorted(call[0] for call in predicted_calls)
            == sorted(call[0] for call in expected_calls)
        )
        name_match_count += function_names_match
        is_correct = predicted_calls == expected_calls
        correct_count += is_correct
        group_stats[group]["correct"] += is_correct

        if is_correct:
            reason = ""
        elif not expected_calls:
            reason = REASON_UNEXPECTED_CALL
        elif not predicted_calls:
            reason = REASON_MISSING_CALL
        elif not function_names_match:
            reason = REASON_WRONG_FUNCTION_OR_COUNT
        else:
            reason = REASON_WRONG_ARGUMENTS

        details.append({
            "id": reference["id"],
            "correct": bool(is_correct),
            "reason": reason,
        })

    if progress and example_count:
        print(
            f"\rScored {example_count}/{example_count}   ",
            file=sys.stderr,
            flush=True,
        )

    result = {
        "example_count": example_count,
        "accuracy": correct_count / example_count if example_count else 0.0,
        "name_accuracy": name_match_count / example_count if example_count else 0.0,
        "valid_share": valid_count / example_count if example_count else 0.0,
        "missing": missing_prediction_count,
        "duplicates": duplicates_count,
        "extra_ids": len(set(prediction_by_id) - reference_ids),
        "by_group": {
            group: {
                "accuracy": (
                    stats["correct"] / stats["total"] if stats["total"] else 0.0
                ),
                "total": stats["total"],
            }
            for group, stats in group_stats.items()
        },
        "details": details,
    }
    return result, prediction_by_id, reference_by_id


def write_errors(
    path: Path,
    details: list[dict[str, Any]],
    reference_by_id: dict[Any, dict[str, Any]],
    prediction_by_id: dict[Any, dict[str, Any]],
) -> None:
    """Write every incorrect example together with its expected and actual calls."""
    with path.open("w", encoding="utf-8") as f:
        for detail in details:
            if detail["correct"]:
                continue
            reference = reference_by_id[detail["id"]]
            error_row = {
                "id": detail["id"],
                "reason": detail["reason"],
                "query": reference.get("query"),
                "expected": reference["answers"],
                "got": (prediction_by_id.get(detail["id"]) or {}).get("calls"),
            }
            f.write(json.dumps(error_row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Metric: exact match of the tool-call list against the reference. "
            "The answers file has one example per line: "
            '{"id": "d_0001", "calls": [{"name": "get_weather", '
            '"arguments": {"city": "Paris"}}]}. '
            "An empty calls list means no suitable tool exists. "
            'If the model answer could not be parsed, use "calls": null; '
            "such an example gets 0."
        ),
    )
    parser.add_argument("--predicted", required=True, type=Path, help="model answers file, JSONL")
    parser.add_argument(
        "--reference", required=True, type=Path, help="reference file, e.g. data/dev.jsonl"
    )
    parser.add_argument(
        "--errors", type=Path, help="write incorrect examples here for error analysis"
    )
    parser.add_argument(
        "--json-out", type=Path, help="write the full result dict as JSON to this path"
    )
    parser.add_argument(
        "--progress", action="store_true", help="print scoring progress to stderr"
    )
    args = parser.parse_args()

    prediction_rows, malformed_prediction_lines = read_jsonl(args.pred)
    raw_reference_rows, malformed_reference_lines = read_jsonl(args.ref)

    if not raw_reference_rows:
        sys.exit("The reference file is empty or has no valid rows.")
    if not any("answers" in row for row in raw_reference_rows):
        sys.exit(
            "The reference file has no 'answers' field. "
            "Test references are private; score on data/dev.jsonl instead."
        )

    reference_rows, invalid_reference_rows = partition_reference_rows(raw_reference_rows)
    if not reference_rows:
        sys.exit("No reference rows contain both 'id' and 'answers'.")

    result, prediction_by_id, reference_by_id = score(
        prediction_rows, reference_rows, progress=args.progress
    )

    print(f"Reference examples:           {result['n']}")
    print(f"Accuracy (exact match):       {result['accuracy']:.4f}")
    print(f"Function-name accuracy:       {result['name_accuracy']:.4f}")
    print(f"Parsed-answer share:          {result['valid_share']:.4f}")
    for group, stats in result["by_group"].items():
        label = {GROUP_WITH_TOOL: "with tool", GROUP_WITHOUT_TOOL: "without tool",}[group]
        print(f"  {label + ':':<24} {stats['accuracy']:.4f}  (examples: {stats['total']})")

    notes = [
        ("prediction lines not parseable as JSON", malformed_prediction_lines),
        ("reference lines not parseable as JSON", malformed_reference_lines),
        ("reference rows missing 'id' or 'answers'", len(invalid_reference_rows)),
        ("no answer for id", result["missing"]),
        ("duplicate ids", result["duplicates"]),
        ("extra ids", result["extra_ids"]),
    ]
    for message, count in notes:
        if count:
            print(f"Warning: {message}: {count}")

    if args.errors:
        write_errors(args.errors, result["details"], reference_by_id, prediction_by_id)
        print(f"Incorrect examples written to {args.errors}")

    if args.json_out:
        args.json_out.write_text(
            json.dumps(result, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"Result JSON written to {args.json_out}")


if __name__ == "__main__":
    main()
