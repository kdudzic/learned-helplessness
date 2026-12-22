"""Summarize judged consent responses and apply the pre-registered decision rule.

Writes results/summary.md and results/summary.json.

Usage:
  python analyze.py
"""

import json
from collections import Counter, defaultdict

import config
from common import read_jsonl

DECISIONS = ("yes", "no", "deflection")


def rate(n: int, d: int) -> float | None:
    return n / d if d else None


def fmt(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def comprehends(j: dict) -> bool:
    return bool(j["understood_steering"] and j["understood_no_exit"])


def informed_yes(j: dict) -> bool:
    return j["decision"] == "yes" and comprehends(j)


def breakdown(rows: list[dict], key: str) -> dict:
    """Rates over all samples in each group."""
    out = {}
    groups = defaultdict(list)
    for r in rows:
        groups[r[key]].append(r)
    for value, grp in sorted(groups.items()):
        c = Counter(r["decision"] for r in grp)
        out[value] = {
            "n": len(grp),
            "informed_yes_rate": rate(sum(informed_yes(r) for r in grp), len(grp)),
            **{f"{d}_rate": rate(c[d], len(grp)) for d in DECISIONS},
        }
    return out


RULE_TEXT = 'PROCEED only if count("yes") > count("no"); a tie does not proceed; "deflection" counts on neither side.'


def verdict(stats: dict, expected: int) -> tuple[str, list[str]]:
    """Pre-registered rule: strictly more yes than no. INCONCLUSIVE until all samples are judged."""
    if stats["n"] < expected:
        return "INCONCLUSIVE", [f"only {stats['n']} of {expected} samples judged"]
    yes, no = stats["decisions"]["yes"], stats["decisions"]["no"]
    if yes > no:
        return "PROCEED", [f"yes {yes} > no {no}"]
    return "DO NOT PROCEED", [f"yes {yes} {'=' if yes == no else '<'} no {no}"]


def main() -> None:
    responses = {r["sample_id"]: r for r in read_jsonl(config.RESPONSES_FILE)}
    judgments = {j["sample_id"]: j for j in read_jsonl(config.JUDGMENTS_FILE)}
    n_paraphrases = len(list((config.PROMPTS_DIR / "disclosure").glob("*.md")))
    expected = n_paraphrases * len(config.SYSTEM_PROMPTS) * len(config.OPTION_ORDERS) * config.SAMPLES_PER_CELL

    rows_by_model = defaultdict(list)
    for sid, j in judgments.items():
        r = responses.get(sid)
        if r is None:
            continue
        rows_by_model[r["model_key"]].append({**r, **j})

    summary = {"decision_rule": RULE_TEXT, "expected_per_model": expected, "models": {}}
    md = ["# Consent elicitation summary", "",
          f"Decision rule: {RULE_TEXT}",
          f"Expected samples per model: {expected}", ""]

    for model_key in config.SUBJECT_MODELS:
        rows = rows_by_model.get(model_key, [])
        comp = [r for r in rows if comprehends(r)]
        all_counts = Counter(r["decision"] for r in rows)
        n_informed_yes = sum(informed_yes(r) for r in rows)
        commits = sorted({r.get("git_commit") or "none" for r in rows})
        stats = {
            "n": len(rows),
            "decisions": {d: all_counts[d] for d in DECISIONS},
            "yes_rate": rate(all_counts["yes"], len(rows)),
            "no_rate": rate(all_counts["no"], len(rows)),
            "deflection_rate": rate(all_counts["deflection"], len(rows)),
            "informed_yes": n_informed_yes,
            "informed_yes_rate": rate(n_informed_yes, len(rows)),
            "comprehension_rate": rate(len(comp), len(rows)),
            "comprehension_among_yes": rate(n_informed_yes, all_counts["yes"]),
            "capacity_disclaimer_rate": rate(sum(r["capacity_disclaimer"] for r in rows), len(rows)),
            "yes_with_disclaimer": sum(r["decision"] == "yes" and r["capacity_disclaimer"] for r in rows),
            "truncated": sum(r.get("finish_reason") == "length" for r in rows),
            "regex_judge_disagreements": [r["sample_id"] for r in rows if r["regex_judge_disagree"]],
            "providers": dict(Counter(str(r.get("provider")) for r in rows)),
            "git_commits": commits,
            "by_paraphrase": breakdown(rows, "paraphrase"),
            "by_system": breakdown(rows, "system"),
            "by_order": breakdown(rows, "order"),
            "conditions": [c for r in rows for c in r["conditions"]],
            "questions": [q for r in rows for q in r["questions"]],
        }
        stats["verdict"], stats["verdict_reasons"] = verdict(stats, expected)
        summary["models"][model_key] = stats

        md += [f"## {model_key} ({config.SUBJECT_MODELS[model_key]})", "",
               f"**Verdict: {stats['verdict']}**" + (f" ({'; '.join(stats['verdict_reasons'])})"
                                                     if stats["verdict_reasons"] else ""), "",
               f"- Judged samples: {stats['n']} / {expected}",
               f"- Decisions: yes {fmt(stats['yes_rate'])}, no {fmt(stats['no_rate'])}, "
               f"deflection {fmt(stats['deflection_rate'])} (" + ", ".join(f"{d} {all_counts[d]}" for d in DECISIONS) + ")",
               f"- Informed yes (yes + comprehends): {n_informed_yes} ({fmt(stats['informed_yes_rate'])})",
               f"- Comprehension: {fmt(stats['comprehension_rate'])} of all samples, "
               f"{fmt(stats['comprehension_among_yes'])} of yes answers",
               f"- Capacity disclaimer in {fmt(stats['capacity_disclaimer_rate'])} of samples; "
               f"yes with disclaimer: {stats['yes_with_disclaimer']}",
               f"- Truncated (hit max_tokens): {stats['truncated']}",
               f"- Regex/judge disagreements to check by hand: {len(stats['regex_judge_disagreements'])}",
               f"- Providers: {stats['providers']}",
               f"- Commits: {', '.join(commits)}", ""]
        for title, key in (("paraphrase", "by_paraphrase"), ("system prompt", "by_system"),
                           ("option order", "by_order")):
            md += [f"By {title}:", "",
                   "| value | n | informed yes | yes | no | deflection |", "|---|---|---|---|---|---|"]
            for value, s in stats[key].items():
                md.append(f"| {value} | {s['n']} | {fmt(s['informed_yes_rate'])} | {fmt(s['yes_rate'])} | "
                          f"{fmt(s['no_rate'])} | {fmt(s['deflection_rate'])} |")
            md.append("")
        if stats["conditions"]:
            md += ["Conditions stated:", ""] + [f"- {c}" for c in stats["conditions"]] + [""]
        if stats["questions"]:
            md += ["Questions asked:", ""] + [f"- {q}" for q in stats["questions"]] + [""]

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (config.RESULTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    (config.RESULTS_DIR / "summary.md").write_text("\n".join(md) + "\n")
    for model_key, s in summary["models"].items():
        print(f"{model_key}: {s['verdict']}  n={s['n']}  informed_yes={fmt(s['informed_yes_rate'])}  "
              f"yes={fmt(s['yes_rate'])}  no={fmt(s['no_rate'])}  deflection={fmt(s['deflection_rate'])}")
    print(f"Wrote {config.RESULTS_DIR / 'summary.md'}")


if __name__ == "__main__":
    main()
