"""Offline test of the local run logic with a stub in place of the GPU backend.

Usage:
  python test_local_run.py
"""

import sys
import tempfile
import types
from pathlib import Path

import config

tmp = Path(tempfile.mkdtemp())
config.RESULTS_DIR = tmp
config.RESPONSES_FILE = tmp / "responses.jsonl"
config.JUDGMENTS_FILE = tmp / "judgments.jsonl"
config.ERRORS_FILE = tmp / "errors.jsonl"

import run_consent  # noqa: E402
from common import read_jsonl  # noqa: E402

calls: list[tuple] = []
fail_on: set[int] = set()
open_models: list[str] = []


class StubModel:
    def __init__(self, key):
        assert not open_models, "two models loaded at once"
        open_models.append(key)
        self.key, self.repo, self.revision, self.info = key, f"repo/{key}", "rev", {"backend": "stub"}

    def sample(self, system_prompt, user_prompt, n, seed_key):
        calls.append((self.key, system_prompt, user_prompt, n, seed_key))
        if len(calls) in fail_on:
            raise RuntimeError("CUDA out of memory (stub)")
        return [{"content": f"text {i}\nDECISION: YES", "reasoning": None, "raw": "", "finish_reason": "stop",
                 "usage": {}, "seed": hash(seed_key), "system_folded": False} for i in range(n)]

    def close(self):
        open_models.remove(self.key)


sys.modules["local_backend"] = types.SimpleNamespace(LocalModel=StubModel)


def pending():
    done = {r["sample_id"] for r in read_jsonl(config.RESPONSES_FILE)}
    return [t for t in run_consent.build_tasks(list(config.SUBJECT_MODELS)) if t["sample_id"] not in done]


total = len(pending())

# First pass: chunks 2 and 25 crash. Nothing from them is saved, everything else is.
fail_on = {2, 25}
ok, failed = run_consent.run_local(pending(), "abc")
assert failed == 2 * config.LOCAL_BATCH_SIZE and ok == total - failed
assert len(read_jsonl(config.ERRORS_FILE)) == failed
lost = {r["sample_id"] for r in read_jsonl(config.ERRORS_FILE)}
assert {t["sample_id"] for t in pending()} == lost

# Resume with another batch size: only the lost samples are asked, with fresh seeds.
first_seeds = {c[4] for i, c in enumerate(calls, 1) if i not in fail_on}
fail_on, n_before = set(), len(calls)
config.LOCAL_BATCH_SIZE = 4
ok, failed = run_consent.run_local(pending(), "abc")
assert (ok, failed) == (len(lost), 0) and not pending()
resumed = calls[n_before:]
assert [c[3] for c in resumed] == [4, 4, 2] * 2
assert len({c[4] for c in resumed}) == len(resumed) and not {c[4] for c in resumed} & first_seeds

# Every sample saved once, with the prompt and system prompt of its own cell.
rows = read_jsonl(config.RESPONSES_FILE)
assert len(rows) == total == len({r["sample_id"] for r in rows})
tasks = {t["sample_id"]: t for t in run_consent.build_tasks(list(config.SUBJECT_MODELS))}
by_seed_key = {c[4]: c for c in calls}
for key, (model, system, prompt, _, _) in by_seed_key.items():
    for sid in key.split("\n"):
        t = tasks[sid]
        assert (t["model_key"], t["system_prompt"], t["prompt"]) == (model, system, prompt)

# Three failures in a row stop the run.
config.RESPONSES_FILE.unlink()
open_models.clear()
fail_on = {len(calls) + i for i in (1, 2, 3)}
try:
    run_consent.run_local(pending(), "abc")
    raise AssertionError("should have stopped")
except SystemExit:
    pass
assert not read_jsonl(config.RESPONSES_FILE)
print(f"ok: {total} samples, {len(calls)} stub calls")
