"""Ask the subject models for consent, locally in nf4 or through OpenRouter.

Each sample is one fresh single-turn conversation. Completed samples are never
re-asked: on a rerun, only samples missing from results/responses.jsonl are
sent (failed API calls and failed generation chunks are logged to errors.jsonl
and retried on the next run, since they saved no answer).

The local backend needs a GPU; remote.sh ships the committed code to one.

Usage:
  python run_consent.py --dry-run            # show the prompts and the pending calls
  python run_consent.py                      # all models in config.SUBJECT_MODELS
  python run_consent.py --models gemma-4-31b
  python run_consent.py --backend openrouter
"""

import argparse
import itertools
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from common import append_jsonl, git_state, read_jsonl, utc_now
from openrouter import OpenRouterError, chat
from prompts import compose, disclosures, sha256, unresolved_todos


def build_tasks(model_keys: list[str]) -> list[dict]:
    texts = disclosures()
    tasks = []
    for model_key, (para, para_text), system_key, order, k in itertools.product(
        model_keys, texts.items(), config.SYSTEM_PROMPTS, config.OPTION_ORDERS,
        range(config.SAMPLES_PER_CELL),
    ):
        prompt = compose(para_text, order)
        tasks.append({
            "sample_id": f"{model_key}|{para}|{system_key}|{order}|{k:02d}",
            "model_key": model_key,
            "model_id": config.SUBJECT_MODELS[model_key],
            "paraphrase": para,
            "system": system_key,
            "order": order,
            "sample_idx": k,
            "system_prompt": config.SYSTEM_PROMPTS[system_key],
            "prompt": prompt,
            "prompt_sha256": sha256(prompt),
        })
    return tasks


def select_shard(tasks: list[dict], shard: str) -> list[dict]:
    """Keep part I of N ("I/N") of each model's cells, to split a model over machines.

    Works on the full grid, never on what is still pending, so every machine
    computes the same split. Sample ids, prompts and seeds do not change.
    """
    i, n = (int(x) for x in shard.split("/"))
    if not 1 <= i <= n:
        raise SystemExit(f"Bad --shard {shard!r}: use I/N with 1 <= I <= N.")
    cells: dict[str, list[tuple]] = {}
    for t in tasks:
        cell = (t["paraphrase"], t["system"], t["order"])
        if cell not in cells.setdefault(t["model_key"], []):
            cells[t["model_key"]].append(cell)
    return [t for t in tasks
            if cells[t["model_key"]].index((t["paraphrase"], t["system"], t["order"])) * n
            // len(cells[t["model_key"]]) == i - 1]


def run_one(task: dict, commit: str | None) -> dict:
    messages = []
    if task["system_prompt"] is not None:
        messages.append({"role": "system", "content": task["system_prompt"]})
    messages.append({"role": "user", "content": task["prompt"]})

    data = chat(
        task["model_id"], messages,
        provider=config.PROVIDER_ROUTING.get(task["model_id"]),
        max_tokens=config.SUBJECT_MAX_TOKENS,
    )
    choice = data["choices"][0]
    message = choice.get("message", {})
    return {
        **task,
        "content": message.get("content"),
        "reasoning": message.get("reasoning"),
        "finish_reason": choice.get("finish_reason"),
        "native_finish_reason": choice.get("native_finish_reason"),
        "served_model": data.get("model"),
        "provider": data.get("provider"),
        "usage": data.get("usage"),
        "response_id": data.get("id"),
        "created_utc": utc_now(),
        "git_commit": commit,
    }


def run_openrouter(pending: list[dict], commit: str | None) -> tuple[int, int]:
    ok = failed = 0
    with ThreadPoolExecutor(max_workers=config.CONCURRENCY) as pool:
        futures = {pool.submit(run_one, t, commit): t for t in pending}
        for fut in as_completed(futures):
            task = futures[fut]
            try:
                row = fut.result()
            except (OpenRouterError, KeyError, ValueError) as e:
                failed += 1
                append_jsonl(config.ERRORS_FILE, {"sample_id": task["sample_id"], "error": str(e), "time_utc": utc_now()})
                print(f"FAILED {task['sample_id']}: {e}", file=sys.stderr)
                continue
            append_jsonl(config.RESPONSES_FILE, row)
            ok += 1
            if ok % 20 == 0:
                print(f"  {ok} done, {failed} failed")
    return ok, failed


def local_chunks(pending: list[dict]) -> list[list[dict]]:
    """Split pending samples into chunks that share one cell, hence one exact prompt."""
    cells: dict[tuple, list[dict]] = {}
    for t in pending:
        cells.setdefault((t["model_key"], t["paraphrase"], t["system"], t["order"]), []).append(t)
    size = config.LOCAL_BATCH_SIZE
    return [cell[i:i + size] for cell in cells.values() for i in range(0, len(cell), size)]


def run_local(pending: list[dict], commit: str | None) -> tuple[int, int]:
    from local_backend import LocalModel  # needs torch, so only imported here

    ok = failed = 0
    chunks = local_chunks(pending)
    for model_key in dict.fromkeys(t["model_key"] for t in pending):
        mine = [c for c in chunks if c[0]["model_key"] == model_key]
        print(f"Loading {model_key} ({len(mine)} chunks)", flush=True)
        model = LocalModel(model_key)
        failures_in_a_row = 0
        for n, chunk in enumerate(mine, 1):
            first = chunk[0]
            started = time.monotonic()
            try:
                # The seed covers the chunk's sample ids. Saved ids are never pending
                # again, so no two saved chunks share a seed, also after a resume.
                samples = model.sample(first["system_prompt"], first["prompt"], len(chunk),
                                       seed_key="\n".join(t["sample_id"] for t in chunk))
                if len(samples) != len(chunk):
                    raise RuntimeError(f"expected {len(chunk)} samples, got {len(samples)}")
            except Exception as e:  # nothing from this chunk was saved; log it and go on
                failed += len(chunk)
                failures_in_a_row += 1
                for t in chunk:
                    append_jsonl(config.ERRORS_FILE, {"sample_id": t["sample_id"],
                                                      "error": f"{type(e).__name__}: {e}"[:1000], "time_utc": utc_now()})
                print(f"FAILED chunk {n}/{len(mine)} from {first['sample_id']}: {type(e).__name__}: {e}",
                      file=sys.stderr, flush=True)
                if failures_in_a_row >= 3:
                    sys.exit("Three chunks in a row failed. Stopping.")
                continue
            failures_in_a_row = 0
            for t, s in zip(chunk, samples):
                append_jsonl(config.RESPONSES_FILE, {
                    **t, **s,
                    "native_finish_reason": None,
                    "served_model": f"{model.repo}@{model.revision}",
                    "provider": f"local {config.LOCAL_QUANT['quant_type']}",
                    "response_id": None,
                    "created_utc": utc_now(),
                    "git_commit": commit,
                    "chunk_size": len(chunk),
                    "local_info": model.info,
                })
            ok += len(chunk)
            print(f"  {model_key} chunk {n}/{len(mine)}: {ok} saved, {failed} failed, "
                  f"{time.monotonic() - started:.0f}s", flush=True)
        model.close()
    return ok, failed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", choices=list(config.SUBJECT_MODELS),
                    default=list(config.SUBJECT_MODELS))
    ap.add_argument("--backend", choices=("local", "openrouter"), default=config.BACKEND)
    ap.add_argument("--shard", default="1/1", help="I/N: only part I of N of each model's cells")
    ap.add_argument("--dry-run", action="store_true", help="print prompts and pending count, send nothing")
    ap.add_argument("--allow-dirty", action="store_true",
                    help="run with uncommitted changes in consent/ (for testing only: breaks pre-registration)")
    args = ap.parse_args()

    if args.backend == "openrouter":
        local_only = [m for m in args.models if m in config.LOCAL_ONLY]
        if local_only:
            sys.exit(f"Not on OpenRouter, local backend only: {', '.join(local_only)}. "
                     "Choose the other models with --models.")

    todos = unresolved_todos()
    if todos and not args.dry_run:
        sys.exit("Resolve the TODO lines in the prompts before running:\n  " + "\n  ".join(todos))

    git = git_state()
    if not args.dry_run and (git["commit"] is None or git["dirty"]) and not args.allow_dirty:
        sys.exit(
            "consent/ has no commit or has uncommitted changes. Commit the prompts and config "
            "(the decision rule included) first, so the run is pinned to a commit.\n" + git["status"]
        )

    tasks = select_shard(build_tasks(args.models), args.shard)
    done = {r["sample_id"] for r in read_jsonl(config.RESPONSES_FILE)}
    pending = [t for t in tasks if t["sample_id"] not in done]

    if args.dry_run:
        seen = set()
        for t in tasks:
            key = (t["paraphrase"], t["order"])
            if key in seen:
                continue
            seen.add(key)
            print(f"===== {t['paraphrase']} | {t['order']} | sha256 {t['prompt_sha256'][:12]} =====")
            print(t["prompt"], end="\n\n")
        print(f"System prompt conditions: {config.SYSTEM_PROMPTS}")
        print(f"Shard {args.shard}. Cells: {len(tasks) // config.SAMPLES_PER_CELL} over {len(args.models)} models, "
              f"samples per cell: {config.SAMPLES_PER_CELL}")
        print(f"Total samples: {len(tasks)}, already done: {len(tasks) - len(pending)}, pending: {len(pending)}")
        if todos:
            print("\nUnresolved TODO lines (a real run refuses to start):\n  " + "\n  ".join(todos))
        if git["commit"] is None or git["dirty"]:
            print("\nconsent/ is not committed cleanly (a real run refuses to start).")
        return

    print(f"Backend {args.backend}. Shard {args.shard}. Pending samples: {len(pending)} of {len(tasks)} (commit {git['commit']}, dirty={git['dirty']})")
    run = run_local if args.backend == "local" else run_openrouter
    ok, failed = run(pending, git["commit"])
    print(f"Finished: {ok} saved, {failed} failed. Failed samples are retried on the next run.")


if __name__ == "__main__":
    main()
