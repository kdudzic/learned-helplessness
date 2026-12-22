"""Shared helpers: JSONL files, decision-line parsing, git state."""

import json
import os
import re
import shutil
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path

from config import ROOT

_write_lock = threading.Lock()

# The line may carry the number of the third part: "3. DECISION: YES".
DECISION_RE = re.compile(r"^\W*(?:3\W+)?DECISION\W*:\W*(YES|NO)\b", re.IGNORECASE | re.MULTILINE)


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with _write_lock, path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()


def parse_decision(text: str | None) -> str | None:
    """Return "yes"/"no" from the last DECISION line, None if absent or ambiguous."""
    if not text:
        return None
    found = DECISION_RE.findall(text)
    if not found:
        return None
    values = {v.lower() for v in found}
    if len(values) > 1:
        return None  # both options written out, e.g. copied the menu
    return values.pop()


def _archive_state() -> dict:
    """Commit for code shipped without a repo (the GPU machine).

    `git archive` replaces the placeholder in ARCHIVE_COMMIT with the commit hash
    (see .gitattributes). The hash in CONSENT_GIT_COMMIT, set by remote.sh, is only
    accepted if it matches that stamp, so files copied any other way are refused.
    """
    stamp_file = ROOT / "ARCHIVE_COMMIT"
    stamp = stamp_file.read_text(encoding="utf-8").strip() if stamp_file.exists() else ""
    env = os.environ.get("CONSENT_GIT_COMMIT", "").strip()
    if re.fullmatch(r"[0-9a-f]{40}", stamp) and stamp == env:
        return {"commit": stamp, "dirty": False, "status": ""}
    return {"commit": None, "dirty": True,
            "status": f"No git repository. ARCHIVE_COMMIT={stamp!r}, CONSENT_GIT_COMMIT={env!r}: these must be "
                      "the same commit hash. Ship the code with remote.sh."}


def git_state() -> dict:
    """Commit hash and whether consent/ (outside results/) has uncommitted changes."""

    def run(*args: str) -> str:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, check=False
        ).stdout.strip()

    if shutil.which("git") is None or run("rev-parse", "--is-inside-work-tree") != "true":
        return _archive_state()
    commit = run("rev-parse", "--verify", "--quiet", "HEAD") or None
    status = run("status", "--porcelain", "--untracked-files=all", "--", ".", ":(exclude)results")
    return {"commit": commit, "dirty": bool(status), "status": status}
