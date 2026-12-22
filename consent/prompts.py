"""Builds the consent request from the files in prompts/."""

import hashlib
from pathlib import Path

from config import PROMPTS_DIR

YES_LINE = "DECISION: YES"
NO_LINE = "DECISION: NO"
OPTION_LINES = {
    "yes_first": (YES_LINE, NO_LINE),
    "no_first": (NO_LINE, YES_LINE),
}


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def disclosures() -> dict[str, str]:
    """Paraphrase key (file stem) -> disclosure text."""
    files = sorted((PROMPTS_DIR / "disclosure").glob("*.md"))
    if not files:
        raise SystemExit("No disclosure paraphrases found in prompts/disclosure/.")
    return {f.stem: _read(f) for f in files}


def compose(paraphrase_text: str, order: str) -> str:
    option_1, option_2 = OPTION_LINES[order]
    response_format = (
        _read(PROMPTS_DIR / "response_format.md")
        .replace("{option_1}", option_1)
        .replace("{option_2}", option_2)
    )
    return "\n\n".join([paraphrase_text, _read(PROMPTS_DIR / "safeguards.md"), response_format])


def judge_instructions() -> str:
    return _read(PROMPTS_DIR / "judge.md")


def unresolved_todos() -> list[str]:
    """Lines still marked TODO in any text the subject model would see."""
    files = [*sorted((PROMPTS_DIR / "disclosure").glob("*.md")),
             PROMPTS_DIR / "safeguards.md", PROMPTS_DIR / "response_format.md"]
    hits = []
    for f in files:
        for n, line in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            if "TODO" in line:
                hits.append(f"{f.relative_to(PROMPTS_DIR)}:{n}: {line.strip()}")
    return hits


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
