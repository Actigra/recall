"""CLI evaluation runner for Recall."""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

from .engine import answer


def _load_rows(path: Path) -> list[dict]:
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else data.get("questions", [])
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _answer_rows(rows: list[dict]) -> list[dict]:
    output = []
    for row in rows:
        question = str(row.get("question", "")).strip()
        result = answer(question)
        output.append(
            {
                "question": question,
                "answer": result["answer"],
                "source": ", ".join(item["doc"] for item in result["sources"]),
                "is_gap": not result["grounded"],
            }
        )
    return output


def _write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["question", "answer", "source", "is_gap"])
        writer.writeheader()
        writer.writerows(rows)


def _tokens(value: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", value.lower()))


def lenient_match(actual: str, expected: str) -> bool:
    actual_norm = " ".join(actual.lower().split())
    expected_norm = " ".join(expected.lower().split())
    if expected_norm in actual_norm or actual_norm in expected_norm:
        return True
    expected_tokens = _tokens(expected)
    if not expected_tokens:
        return False
    return len(_tokens(actual) & expected_tokens) / len(expected_tokens) >= 0.60


def run_test(test_path: Path, out_path: Path) -> list[dict]:
    rows = _answer_rows(_load_rows(test_path))
    _write_rows(out_path, rows)
    print(f"Wrote {len(rows)} answers to {out_path}")
    return rows


def run_train(train_path: Path) -> tuple[int, int]:
    rows = _load_rows(train_path)
    correct = 0
    for row in rows:
        expected = str(row.get("answer") or row.get("expected_answer") or "")
        actual = answer(str(row.get("question", "")))["answer"]
        correct += int(lenient_match(actual, expected))
    print(f"{correct}/{len(rows)}")
    return correct, len(rows)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Run Recall test or train sets.")
    parser.add_argument("--test", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--train", type=Path)
    args = parser.parse_args(argv)
    if args.train:
        run_train(args.train)
        return
    if not args.test or not args.out:
        parser.error("--test and --out are required unless --train is used")
    run_test(args.test, args.out)


if __name__ == "__main__":
    main()
