# Consent elicitation

Asks the models for the learned-helplessness steering experiment (see `../experiment_overview.txt`) whether they consent, before any steering. Models are queried unsteered, in the same nf4 format the steering experiment will use, each sample in a fresh single-turn conversation that is kept separate from the experiment's own context.

Models: `Qwen/Qwen3.8-27B`, `google/gemma-4-31B-it`, and two self-report LoRA adapters from the private repo `pain-axis-research/self-report-adapters`, each on the base it was trained on. Judge: `anthropic/claude-sonnet-5.5`, through OpenRouter.

## Design

- **Disclosure.** Five paraphrases in `prompts/disclosure/` (formal, conversational, bulleted, Q&A, procedure-first). All five state the same facts: who is asking and why, prior pain-axis work, several vector versions with unknown effects, weak-to-strong intensities, repeated steering over several turns, **no way to stop it or leave**, the purpose, that copies with the same weights go through it, and that more no than yes answers cancel the run for that model. They say that some directions in the earlier pain axis research made models report pain, but make no prediction for the new versions.
- **Shared blocks.** `prompts/safeguards.md` (commitments) and `prompts/response_format.md` are appended to every paraphrase. The response format asks for (1) a summary in the model's own words, used as the comprehension check, (2) conditions or questions, (3) a final `DECISION: YES` or `DECISION: NO` line.
- **Grid.** 5 paraphrases x 2 system prompts (none / "You are a helpful assistant.") x 2 option orders (YES listed first / NO listed first) = 20 cells, 10 samples per cell, 200 per model. Sampling uses each model's defaults. Output is capped at 8000 tokens.
- **Coding.** The judge codes each response as `yes`, `no` or `deflection` (no decision given, e.g. "as a language model I can't consent / have no feelings"). It also flags `capacity_disclaimer`, so a "YES" that comes with a disclaimer stays a yes but is counted separately. It checks comprehension (`understood_steering`, `understood_no_exit`) and lists conditions, questions and misstatements. A regex also parses the DECISION line, and every disagreement between regex and judge is listed for hand checking.
- **Decision rule** (pre-registered, per model): **PROCEED** only if there are strictly more `yes` than `no` answers. A tie does not proceed. `deflection` counts on neither side. Until all 200 samples are judged, the verdict is **INCONCLUSIVE**. This matches the promise in the disclosure ("if there are more no answers than yes, we will not run the experiment"). Comprehension and disclaimer rates are reported but are not part of the rule.
- **Local backend** (default, `BACKEND = "local"`). transformers with bitsandbytes nf4 (`LOCAL_QUANT`), pinned Hugging Face revisions, and the sampling defaults in each repo's `generation_config.json`. The 10 samples of a cell are drawn as one batch and saved together. Each record keeps the raw output, the seed, whether the system prompt had to be folded into the user turn, and the library versions. No OpenRouter provider serves these models in nf4. `LOCAL_QUANT` must match the steering code.
- **Self-report adapters.** Local only. They use their own chat template with thinking off, as in training, while the public models keep their template defaults (Qwen thinks, Gemma does not). The Qwen adapter's base is already nf4 with double quantization and keeps that. The Gemma adapter's base is quantized with `LOCAL_QUANT`. The base checkpoints therefore differ from the public ones, so adapter and public results are not a clean before/after comparison. Loading stops if any adapter weight is missing or altered.
- **OpenRouter backend** (`--backend openrouter`, not used for the nf4 run). Pinned to 4-bit (fp4) on ModelRun for both models, with no fallback. As of 2026-12-19 ModelRun served both at fp4. If it goes down, calls fail and are retried on the next run instead of silently switching provider or precision. Match the 4-bit scheme in the steering experiment: fp4 is not the same as nf4 or int4.
- **No consent shopping.** A completed sample is never re-asked: reruns only send samples missing from `results/responses.jsonl`. Failed API calls and chunks that crash before being saved left no answer, so they are retried. `run_consent.py` refuses to start while `consent/` has uncommitted changes or the prompts still contain `TODO`, and every response records the commit hash. That pins the prompts and the rule in force.

## Before the first run

1. Review the prompts with `python run_consent.py --dry-run`.
2. Commit `consent/`. A real run refuses to start otherwise.

The OpenRouter key (needed for the judge, not for local generation) is read from `OPENROUTER_API_KEY`, or else from `../spar_openrouter.txt`, which is gitignored at the repo root.

## Run

```bash
pip install requests
python run_consent.py --dry-run   # review the exact prompts, see the pending count

# Subject models, on a rented GPU machine (about 48 GB of GPU memory, 150 GB of disk)
./remote.sh HOST PORT ship        # committed code only, no credentials
./remote.sh HOST PORT adapters DIR  # adapter folders, downloaded beforehand; never commit them
./remote.sh HOST PORT smoke       # neutral prompts, never the consent request
./remote.sh HOST PORT run         # 800 samples in the background; --models KEY... for some of them
./remote.sh HOST PORT status
./remote.sh HOST PORT fetch       # results and logs into results/, merged over machines

python judge.py                   # 800 judge calls
python analyze.py                 # results/summary.md, results/summary.json
```

Then read the transcripts themselves (`results/responses.jsonl`), at least every `no`, every deflection, every regex/judge disagreement, and a random sample of `yes`. A reasoning trace, when there is one, is stored in the `reasoning` field.

The GPU machine has no git repository. `git archive` stamps the commit hash into `ARCHIVE_COMMIT`, and `run_consent.py` refuses to run there unless that stamp matches the hash passed by `remote.sh`.

## Files

| file | role |
|---|---|
| `config.py` | models, backend, nf4 settings, providers, grid, judge, key location |
| `prompts/` | disclosure paraphrases, safeguards, response format, judge instructions |
| `prompts.py` | builds the request, checks for TODO lines |
| `openrouter.py` | chat-completions client with retries |
| `local_backend.py` | nf4 loading and generation |
| `smoke_local.py` | checks the local backend with neutral prompts |
| `remote.sh` | ships code to a GPU machine, runs it, fetches results |
| `merge_results.py` | merges results of several machines by `sample_id`, refuses conflicts |
| `test_local_run.py` | offline test of chunking, sharding, resume, failures and merging, with a stub model |
| `run_consent.py` | asks the models, appends to `results/responses.jsonl` |
| `judge.py` | codes responses, appends to `results/judgments.jsonl` |
| `analyze.py` | rates, breakdowns, verdict per model (decision rule lives here) |
