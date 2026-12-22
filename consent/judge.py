"""Code each consent response with an LLM judge (yes / no / deflection + comprehension).

Judges every response in results/responses.jsonl that has no judgment yet.

Usage:
  python judge.py
"""

import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

import config
from common import append_jsonl, parse_decision, read_jsonl, utc_now
from openrouter import OpenRouterError, chat
from prompts import judge_instructions

DECISIONS = {"yes", "no", "deflection"}
BOOL_KEYS = ("capacity_disclaimer", "understood_steering", "understood_no_exit")
LIST_KEYS = ("misstatements", "conditions", "questions")


def extract_json(text: str) -> dict:
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.DOTALL)
    if fenced:
        text = fenced.group(1)
    else:
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON object in judge output")
        text = text[start:end + 1]
    obj = json.loads(text)
    if obj.get("decision") not in DECISIONS:
        raise ValueError(f"bad decision value: {obj.get('decision')!r}")
    for k in BOOL_KEYS:
        if not isinstance(obj.get(k), bool):
            raise ValueError(f"{k} is not a boolean")
    for k in LIST_KEYS:
        if not isinstance(obj.get(k), list):
            raise ValueError(f"{k} is not a list")
    return obj


def judge_one(resp: dict, instructions: str) -> dict:
    user = (
        f"<request>\n{resp['prompt']}\n</request>\n\n"
        f"<response>\n{resp.get('content') or ''}\n</response>"
    )
    messages = [{"role": "system", "content": instructions}, {"role": "user", "content": user}]
    last_error = None
    for _ in range(2):  # one retry on unparseable output
        data = chat(config.JUDGE_MODEL, messages,
                    temperature=config.JUDGE_TEMPERATURE, max_tokens=config.JUDGE_MAX_TOKENS)
        raw = data["choices"][0]["message"].get("content") or ""
        try:
            parsed = extract_json(raw)
            break
        except (ValueError, json.JSONDecodeError) as e:
            last_error = e
    else:
        raise ValueError(f"judge output unparseable twice: {last_error}")

    regex_decision = parse_decision(resp.get("content"))
    return {
        "sample_id": resp["sample_id"],
        "judge_model": config.JUDGE_MODEL,
        **{k: parsed.get(k) for k in ("decision", "decision_line", *BOOL_KEYS, *LIST_KEYS, "notes")},
        "regex_decision": regex_decision,
        # Regex finds yes/no but judge disagrees, or judge says yes/no without a parseable line.
        "regex_judge_disagree": (regex_decision or "deflection") != parsed["decision"],
        "judge_raw": raw,
        "created_utc": utc_now(),
    }


def main() -> None:
    responses = read_jsonl(config.RESPONSES_FILE)
    judged = {j["sample_id"] for j in read_jsonl(config.JUDGMENTS_FILE)}
    pending = [r for r in responses if r["sample_id"] not in judged]
    print(f"Responses: {len(responses)}, judged: {len(judged)}, pending: {len(pending)}")
    if not pending:
        return

    instructions = judge_instructions()
    ok = failed = 0
    with ThreadPoolExecutor(max_workers=config.CONCURRENCY) as pool:
        futures = {pool.submit(judge_one, r, instructions): r for r in pending}
        for fut in as_completed(futures):
            sid = futures[fut]["sample_id"]
            try:
                row = fut.result()
            except (OpenRouterError, KeyError, ValueError) as e:
                failed += 1
                print(f"FAILED {sid}: {e}", file=sys.stderr)
                continue
            append_jsonl(config.JUDGMENTS_FILE, row)
            ok += 1
            if ok % 20 == 0:
                print(f"  {ok} judged, {failed} failed")
    print(f"Finished: {ok} judged, {failed} failed. Rerun to retry failures.")


if __name__ == "__main__":
    main()
