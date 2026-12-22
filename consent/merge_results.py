"""Merge results fetched from several machines into results/responses.jsonl.

Reads results/responses.jsonl and results/machines/*/responses.jsonl. Rows that
are identical are kept once. Two different answers for one sample_id mean a
sample was asked twice: nothing is written and the ids are listed.

Usage:
  python merge_results.py
"""

import json
import sys

import config
from common import read_jsonl


def read_complete(path) -> list[dict]:
    """Read a file that may have been copied in the middle of a write: drop a partial last line."""
    text = path.read_text(encoding="utf-8")
    if text and not text.endswith("\n"):
        text = text[:text.rfind("\n") + 1]
    return [json.loads(line) for line in text.split("\n") if line.strip()]


def merge() -> int:
    rows = {r["sample_id"]: r for r in read_jsonl(config.RESPONSES_FILE)}
    before = set(rows)
    conflicts = []
    for path in sorted((config.RESULTS_DIR / "machines").glob("*/responses.jsonl")):
        for r in read_complete(path):
            known = rows.setdefault(r["sample_id"], r)
            if known != r:
                conflicts.append(f"{r['sample_id']} ({path.parent.name})")
    if conflicts:
        sys.exit("Different answers for the same sample_id, nothing written:\n  " + "\n  ".join(conflicts))
    tmp = config.RESPONSES_FILE.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values()), encoding="utf-8")
    tmp.replace(config.RESPONSES_FILE)
    per_model: dict[str, int] = {}
    for r in rows.values():
        per_model[r["model_key"]] = per_model.get(r["model_key"], 0) + 1
    print(f"Merged: {len(rows)} samples ({len(rows) - len(before)} new). {per_model}")
    return len(rows)


if __name__ == "__main__":
    merge()
